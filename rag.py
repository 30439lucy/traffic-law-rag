"""Step 3：問答 — 檢索相關條文 → 交給 LLM 回答，並附上條號

流程（Parent Document Retrieval，又叫 Small-to-Big）：
  1. 找：用切好的「小塊」去搜尋，小塊意思集中，比較容易找準
  2. 換：找到哪幾條的小塊，就把「那幾條的完整條文」拿出來
  3. 答：把完整條文交給 LLM 回答
  這樣小塊裡的「前項」「第一項第一款」等引用，LLM 都看得到原文。

LLM 用 Ollama 執行，要先安裝 Ollama 並下載模型，例如：
    ollama pull qwen2.5:7b

用法：
    python rag.py                                  # 互動模式，可以一直問
    python rag.py "開車闖紅燈罰多少？"                # 問一題
    python rag.py --mode article "……"              # 指定用哪一種切塊的索引（預設 hierarchical）
    python rag.py --no-parent "……"                 # 不換成完整條文，直接把小塊交給 LLM（用來比較）
    python rag.py --all                            # 把測試題全部問一次，存成 answers_<模式>.csv 方便人工打分
    python rag.py --rerank --all                   # 搜尋時加上 Reranker 重排，存成 answers_<模式>_rerank.csv
"""
import csv
import sys

from langchain_core.prompts import ChatPromptTemplate

from config import LLM_MODEL, TEST_SET, TOP_K
from indexing import open_index
from load_law import load_articles

# 最多把幾條「完整條文」交給 LLM。條文最長約 2,000 字，3 條約 6,000 字，LLM 讀得完。
MAX_PARENT_ARTICLES = 3
MAX_NEW_TOKENS = 512        # 回答最多多長
# Ollama 預設一次只讀幾千個 token，3 條完整條文可能超過，超過的部分會被默默截掉，所以要調大
OLLAMA_NUM_CTX = 8192

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是協助查詢《道路交通管理處罰條例》的助理。\n"
     "規則：\n"
     "1. 只能根據「參考資料」回答，不可以使用參考資料以外的知識，也不可以自行推論參考資料沒有寫的內容。\n"
     "2. 回答時註明依據的條號，條號要和參考資料原文一致，例如「依第53條第1項」。\n"
     "3. 問題問到罰則時，要寫出參考資料中的具體金額。\n"
     "4. 同一條文對不同情況有不同罰則時，要選出和問題相符的那一種。\n"
     "5. 如果參考資料裡沒有答案，直接回答「條例中查無相關規定」，不要猜測。\n"
     "6. 如果參考資料提到某些條文尚未施行，請一併說明施行日期；"
     "參考資料沒有提到施行日期時，不可以自行判斷條文是否已經生效。\n"
     "7. 回答要簡潔明確，一律使用繁體中文。"),
    ("human", "參考資料：\n{context}\n\n問題：{question}"),
])

# ── 找到小塊之後，換成完整條文 ─────────────────────────────
_ARTICLES = None


def _full_articles() -> dict[str, dict]:
    """條號 → 完整條文（只讀一次）。"""
    global _ARTICLES
    if _ARTICLES is None:
        _ARTICLES = {a["article"]: a for a in load_articles()}
    return _ARTICLES


def expand_to_articles(docs) -> list[str]:
    """依照小塊的排名，找出它們屬於哪些條文（去重、保留順序），最多 MAX_PARENT_ARTICLES 條。"""
    ids = []
    for d in docs:
        for art in d.metadata["articles"].split(","):
            if art not in ids:
                ids.append(art)
    known = _full_articles()
    return [a for a in ids if a in known][:MAX_PARENT_ARTICLES]


def format_articles(article_ids: list[str]) -> str:
    known = _full_articles()
    blocks = []
    for art in article_ids:
        a = known[art]
        title = art if not a["chapter"] else f"{art}（{a['chapter']}）"
        blocks.append(f"【{title}】\n{a['text']}")
    return "\n\n".join(blocks)


def format_chunks(docs) -> str:
    return "\n\n".join(f"【{d.metadata['articles']}】\n{d.page_content}" for d in docs)


# ── LLM：用 Ollama 執行 ─────────────────────────────────────
_LLM = {}


def generate(messages) -> str:
    """把 LangChain 組好的訊息交給 Ollama 上的 LLM，產生回答。"""
    if "llm" not in _LLM:
        from langchain_ollama import ChatOllama
        _LLM["llm"] = ChatOllama(
            model=LLM_MODEL,
            temperature=0,              # 照資料回答，不發揮創意
            num_ctx=OLLAMA_NUM_CTX,     # 一次能讀的長度（要放得下完整條文）
            num_predict=MAX_NEW_TOKENS, # 回答最多多長
        )
    return _LLM["llm"].invoke(messages).content.strip()


# ── 檢索 + 生成 ────────────────────────────────────────────
_RETRIEVERS = {}


def _retriever(mode: str):
    if mode not in _RETRIEVERS:
        db = open_index(mode)                       # 會檢查索引是不是用現在的設定建的
        _RETRIEVERS[mode] = db.as_retriever(search_kwargs={"k": TOP_K})
    return _RETRIEVERS[mode]


def answer(question: str, mode: str = "hierarchical", parent: bool = True,
           rerank: bool = False) -> dict:
    """回傳：回答、找到的小塊（條號）、實際交給 LLM 的條文。"""
    if rerank:                                                       # 1. 找小塊（加上重排）
        from rerank import rerank_search
        docs = rerank_search(_retriever(mode).vectorstore, question, k=TOP_K)
    else:
        docs = _retriever(mode).invoke(question)                     # 1. 找小塊
    if parent:
        given = expand_to_articles(docs)                             # 2. 換成完整條文
        context = format_articles(given)
    else:
        given = [d.metadata["articles"] for d in docs]
        context = format_chunks(docs)
    messages = PROMPT.format_messages(context=context, question=question)
    text = generate(messages)                                        # 3. LLM 回答
    return {
        "answer": text,
        "retrieved": [d.metadata["articles"] for d in docs],
        "given_to_llm": given,
    }


# ── 批次問答：把測試題全部問一次，方便人工打分 ─────────────────
def answer_all(mode: str, parent: bool, rerank: bool = False) -> None:
    with open(TEST_SET, encoding="utf-8-sig") as f:
        questions = list(csv.DictReader(f))      # 包含拒答題，全部都問

    suffix = ("_rerank" if rerank else "") + ("" if parent else "_no_parent")
    out = f"answers_{mode}{suffix}.csv"
    rows = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['問題']}")
        r = answer(q["問題"], mode, parent, rerank)
        rows.append({
            "編號": q["編號"], "題型": q["題型"], "問題": q["問題"],
            "標準答案": q["標準答案"], "LLM回答": r["answer"],
            "正確條文": q["正確條文"],
            "交給LLM的條文": "、".join(r["given_to_llm"]),
            "對錯（請填 對／錯）": "",
        })
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n全部完成，已存到 {out}。請打開表格，對照「標準答案」在最後一欄填「對」或「錯」。")


if __name__ == "__main__":
    args = sys.argv[1:]
    mode, parent, rerank = "hierarchical", True, False
    if "--no-parent" in args:
        parent = False
        args.remove("--no-parent")
    if "--rerank" in args:
        rerank = True
        args.remove("--rerank")
    if "--mode" in args:
        i = args.index("--mode")
        mode = args[i + 1]
        del args[i:i + 2]

    if "--all" in args:
        answer_all(mode, parent, rerank)
        sys.exit()

    single = " ".join(args).strip()
    while True:
        q = single or input("\n請輸入問題（直接按 Enter 離開）：").strip()
        if not q:
            break
        r = answer(q, mode, parent, rerank)
        print(f"\n回答：{r['answer']}")
        print(f"\n找到的小塊：{' | '.join(r['retrieved'])}")
        print(f"交給 LLM 的條文：{'、'.join(r['given_to_llm'])}")
        if single:
            break
