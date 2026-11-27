"""Step 2：評估檢索品質

對每一題，找出前 5 塊，用兩種標準檢查有沒有找對：

  條文 Recall@k：前 k 塊裡，有沒有「屬於正確條文」的塊
  答案 Hit@k   ：前 k 塊裡，有沒有「屬於正確條文，而且真的包含答案那一段」的塊
                 （答案關鍵字可以有好幾段，用「｜」隔開，全部都要在同一塊裡才算。
                   例如「款的內容｜罰則」，用來檢查清單被切開後，罰則有沒有跟著走）

為什麼要兩種？
  一塊可能屬於正確的條文，卻沒有包含答案那一段。例如第 35 條被切成好幾塊時，
  找到第 35 條的第一塊，不代表找到了「拒絕酒測」那一段。
  「答案 Hit@k」比較嚴格，更接近 LLM 實際能不能拿到答案。

拒答題（正確條文為「無」）不計分，它們要在 rag.py 用 LLM 測試。

用法：
    python evaluate.py recursive article article_split hierarchical
    python evaluate.py hierarchical --rerank     # 加上 Reranker 重排，結果另存成 results_<切法>_rerank.csv
"""
import csv
import re
import sys

from config import TEST_SET, TOP_K
from indexing import open_index

KS = [1, 3, 5]


def normalize(text: str) -> str:
    """去掉所有空白和換行，因為 PDF 常把一句話從中間斷開。"""
    return re.sub(r"\s+", "", text)


def load_test_set() -> list[dict]:
    with open(TEST_SET, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        gold = r["正確條文"].strip()
        r["gold"] = "施行說明" if "施行說明" in gold else gold
        # 答案關鍵字可以有好幾段，用「｜」隔開，每一段都要出現在同一塊裡才算
        r["keywords"] = [normalize(k) for k in r.get("答案關鍵字", "").split("｜") if k.strip()]
    return [r for r in rows if r["gold"] != "無"]


def first_rank(results, check) -> int | None:
    """回傳第一個符合條件的塊排在第幾名，都沒有就回傳 None。"""
    return next((i + 1 for i, d in enumerate(results) if check(d)), None)


def evaluate(mode: str, rerank: bool = False) -> dict:
    db = open_index(mode)          # 會檢查索引是不是用現在的設定建的
    questions = load_test_set()
    name = f"{mode}_rerank" if rerank else mode
    if rerank:
        from rerank import rerank_search   # 只有加 --rerank 才載入 Reranker

    hits = {"條文": {k: 0 for k in KS}, "答案": {k: 0 for k in KS}}
    records = []
    for q in questions:
        if rerank:
            results = rerank_search(db, q["問題"], k=max(KS + [TOP_K]))
        else:
            results = db.similarity_search(q["問題"], k=max(KS + [TOP_K]))

        def in_article(d):
            return q["gold"] in d.metadata["articles"].split(",")

        def has_answer(d):
            text = normalize(d.page_content)
            return in_article(d) and all(k in text for k in q["keywords"])

        rank_article = first_rank(results, in_article)
        rank_answer = first_rank(results, has_answer)
        for k in KS:
            hits["條文"][k] += rank_article is not None and rank_article <= k
            hits["答案"][k] += rank_answer is not None and rank_answer <= k

        records.append({
            "編號": q["編號"], "題型": q["題型"], "問題": q["問題"], "正確條文": q["gold"],
            "條文排名": rank_article or "未找到", "答案排名": rank_answer or "未找到",
            "前三名": " | ".join(d.metadata["articles"] for d in results[:3]),
        })

    n = len(questions)
    scores = {f"{kind}@{k}": hits[kind][k] / n for kind in hits for k in KS}

    print(f"\n===== [{name}] 共 {n} 題 =====")
    print("條文 Recall：" + "  ".join(f"@{k} {scores[f'條文@{k}']:.0%}" for k in KS))
    print("答案 Hit   ：" + "  ".join(f"@{k} {scores[f'答案@{k}']:.0%}" for k in KS))

    misses = [r for r in records if r["答案排名"] == "未找到" or r["答案排名"] > 3]
    if misses:
        print(f"\n前 3 名沒拿到答案的題目（{len(misses)} 題）：")
        for r in misses:
            print(f"  #{r['編號']} [{r['題型']}] {r['問題']}")
            print(f"     正確：{r['正確條文']}｜條文排名：{r['條文排名']}｜答案排名：{r['答案排名']}"
                  f"｜找到：{r['前三名']}")

    with open(f"results_{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\n逐題結果已存到 results_{name}.csv")
    return scores


if __name__ == "__main__":
    use_rerank = "--rerank" in sys.argv
    modes = [a for a in sys.argv[1:] if a != "--rerank"] or ["article"]
    all_scores = {(f"{m}_rerank" if use_rerank else m): evaluate(m, rerank=use_rerank) for m in modes}

    if len(all_scores) > 1:
        print("\n===== 比較（答案 Hit@k）=====")
        print("模式".ljust(14) + "".join(f"@{k}".rjust(8) for k in KS))
        for m, s in all_scores.items():
            print(m.ljust(14) + "".join(f"{s[f'答案@{k}']:.0%}".rjust(8) for k in KS))
