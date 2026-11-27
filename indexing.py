"""Step 1：Indexing — 切塊 → 轉向量 → 存進 Chroma

三種切塊方式，方便比較：

  recursive     ：LangChain 常見的預設做法（對照組）
                  一頁 PDF 一份文件 → RecursiveCharacterTextSplitter 遞迴切塊
  article       ：依法條切塊（自己寫的 loader）
                  一條法條一塊，並在 metadata 記下條號與章名
  article_split ：依法條切塊，但太長的條文再依「項」切開（結構切割 + 遞迴切割）
                  每一塊開頭都保留條號，避免超過 Embedding 模型的長度上限被截斷
  hierarchical  ：依「條 → 項 → 款 → 目」階層切塊，每一塊都帶著上層的資訊
                  ・清單被切開時，每一塊都重複放上清單的開頭句（罰則寫在這裡）
                  ・款底下還有（一）（二）的「目」、而且太長時，也會帶著款的開頭句
                  ・開頭施行說明裡跟某一條有關的句子，另外做成那一條的一塊

用法：
    python indexing.py recursive
    python indexing.py article
    python indexing.py article_split
    python indexing.py hierarchical
"""
import re
import sys

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (ARTICLE_MAX_CHARS, CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE,
                    EMBED_MODEL, get_embeddings)
from load_law import ARTICLE_RE, load_articles, read_pdf_pages


# ── 方法一：依法條切塊 ─────────────────────────────────────
def article_documents() -> list[Document]:
    docs = []
    for a in load_articles():
        title = a["article"] if not a["chapter"] else f"{a['article']}（{a['chapter']}）"
        docs.append(Document(
            page_content=f"{title}\n{a['text']}",
            metadata={"articles": a["article"], "chapter": a["chapter"]},
        ))
    return docs


# ── 方法三：依法條切塊，太長的條文再依「項」切開 ─────────────
def _split_long_text(text: str, max_chars: int) -> list[str]:
    """先依「項」（每一行）切，相鄰的項盡量合併在一起；
    單獨一項還是太長，就改在句號、分號、逗號的地方切。"""
    sentence_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars, chunk_overlap=0,
        separators=["。", "；", "，", ""], keep_separator="end",
    )
    pieces, buffer = [], ""
    for para in text.split("\n"):
        if len(para) > max_chars:                 # 單獨一項就太長
            if buffer:
                pieces.append(buffer)
                buffer = ""
            pieces.extend(sentence_splitter.split_text(para))
        elif not buffer:
            buffer = para
        elif len(buffer) + 1 + len(para) <= max_chars:
            buffer += "\n" + para                # 塞得下就跟前一項合併
        else:
            pieces.append(buffer)
            buffer = para
    if buffer:
        pieces.append(buffer)
    return pieces


def article_split_documents() -> list[Document]:
    docs = []
    for a in load_articles():
        title = a["article"] if not a["chapter"] else f"{a['article']}（{a['chapter']}）"
        pieces = [a["text"]] if len(a["text"]) <= ARTICLE_MAX_CHARS \
            else _split_long_text(a["text"], ARTICLE_MAX_CHARS)
        for i, piece in enumerate(pieces, 1):
            docs.append(Document(
                page_content=f"{title}\n{piece}",     # 每一塊都帶著條號，單獨拿出來也看得懂
                metadata={"articles": a["article"], "chapter": a["chapter"],
                          "part": f"{i}/{len(pieces)}"},
            ))
    return docs


# ── 方法四：依「條 → 項 → 款 → 目」階層切塊 ──────────────────────
# 「款」的開頭：一、二、……十一、，前面必須是「：」或「。」，避免誤判內文
ITEM_START = re.compile(r"(?<=[：。])(?=[一二三四五六七八九十]+、)")
# 清單的開頭句：到「：」為止，後面緊接著「一、」
LIST_LEAD = re.compile(r"^(.*?：)(?=[一二三四五六七八九十]+、)")


# 「目」的開頭：（一）（二）……，前面必須是「：」或「。」
SUBITEM_START = re.compile(r"(?<=[：。])(?=（[一二三四五六七八九十]+）)")
# 款的開頭句：例如「二、經歷：」，後面緊接著「（一）」
SUBLIST_LEAD = re.compile(r"^(.*?：)(?=（[一二三四五六七八九十]+）)")


def _group(parts: list[str], lead: str, max_chars: int) -> list[str]:
    """把一串小段落依序裝箱，每一箱都以 lead 開頭、總長不超過 max_chars。"""
    room = max_chars - len(lead)
    pieces, buffer = [], ""
    for part in parts:
        if buffer and len(buffer) + len(part) > room:
            pieces.append(lead + buffer)
            buffer = ""
        buffer += part
    if buffer:
        pieces.append(lead + buffer)
    return pieces


def _split_item(item: str, max_chars: int) -> list[str]:
    """一款太長時，再依「目」切開，每塊都帶著這一款的開頭句（例如「二、經歷：」）。"""
    if len(item) <= max_chars:
        return [item]
    m = SUBLIST_LEAD.match(item)
    if not m:                                   # 沒有目：退回在句號處切
        return _split_long_text(item, max_chars)
    sub_lead, rest = m.group(1), item[m.end():]
    subitems = [x for x in SUBITEM_START.split(rest) if x]
    return _group(subitems, sub_lead, max_chars)


def _split_paragraph(para: str, max_chars: int) -> list[str]:
    """把太長的一項切小：清單依「款」切，款還太長再依「目」切。
    每一塊都帶著上層的開頭句（項的開頭句寫著罰則，款的開頭句寫著主題）。"""
    if len(para) <= max_chars:
        return [para]
    m = LIST_LEAD.match(para)
    if not m:                                   # 不是清單：退回在句號處切
        return _split_long_text(para, max_chars)
    lead, rest = m.group(1), para[m.end():]
    items = [x for x in ITEM_START.split(rest) if x]
    room = max_chars - len(lead)
    parts = []
    for item in items:                          # 太長的款先切成好幾段
        parts += _split_item(item, room)
    return _group(parts, lead, max_chars)


def _effective_date_notes(header: str) -> dict[str, list[str]]:
    """從開頭的施行說明裡，找出每一條相關的句子。

    例如「第21、21-1、67條條文及第35條第1～5項定自……施行」
    → 第21條、第21-1條、第67條、第35條 都會拿到這一句。
    """
    notes: dict[str, list[str]] = {}
    header = header.split("尚未生效", 1)[-1]     # 去掉開頭的「法規名稱、修正日期、生效狀態」
    for clause in re.split(r"[；。]", header):
        refs = []
        for group in re.findall(r"第([\d\-、]+)條", clause):
            refs += [f"第{n}條" for n in group.split("、") if n]
        for ref in dict.fromkeys(refs):
            notes.setdefault(ref, []).append(clause.strip() + "。")
    return notes


def hierarchical_documents() -> list[Document]:
    articles = load_articles()
    header = next((a["text"] for a in articles if a["article"] == "施行說明"), "")
    date_notes = _effective_date_notes(header)

    docs = []
    for a in articles:
        title = a["article"] if not a["chapter"] else f"{a['article']}（{a['chapter']}）"
        if len(a["text"]) <= ARTICLE_MAX_CHARS:
            units = [a["text"]]                 # 不長：一條一塊
        else:
            units = []                          # 太長：依項切，項還太長再依款切
            for para in a["text"].split("\n"):
                units += _split_paragraph(para, ARTICLE_MAX_CHARS)
            merged, buffer = [], ""             # 相鄰的短段落盡量合併
            for u in units:
                if buffer and len(buffer) + 1 + len(u) > ARTICLE_MAX_CHARS:
                    merged.append(buffer)
                    buffer = u
                else:
                    buffer = f"{buffer}\n{u}" if buffer else u
            if buffer:
                merged.append(buffer)
            units = merged

        meta = {"articles": a["article"], "chapter": a["chapter"]}
        for i, u in enumerate(units, 1):
            docs.append(Document(page_content=f"{title}\n{u}",
                                 metadata={**meta, "part": f"{i}/{len(units)}"}))

        # 這一條有施行日期的說明，另外做成一塊，並標記也屬於「施行說明」
        if a["article"] in date_notes:
            note = "".join(date_notes[a["article"]])
            docs.append(Document(
                page_content=f"{title} 施行日期說明\n{note}",
                metadata={**meta, "articles": f"{a['article']},施行說明", "part": "施行日期"},
            ))
    return docs


# ── 方法二：LangChain 預設做法（依頁讀取 + 固定長度切塊）─────
def _article_positions(pages: list[str]) -> list[list[tuple[int, int, str]]]:
    """找出每一頁裡「第 X 條」的位置，回傳 (標題起點, 內文起點, 條號)。

    每頁開頭先放一筆「從上一頁延續過來的條文」，
    因為一條法條可能跨頁。第一條之前的內容算作「施行說明」。
    """
    result, current = [], "施行說明"
    for text in pages:
        positions, offset = [(0, 0, current)], 0
        for line in text.splitlines(keepends=True):
            if m := ARTICLE_RE.match(line):
                current = f"第{m.group(1)}條"
                positions.append((offset, offset + len(line), current))
            offset += len(line)
        result.append(positions)
    return result


def recursive_documents() -> list[Document]:
    pages = read_pdf_pages()
    page_docs = [Document(page_content=t, metadata={"page": i + 1}) for i, t in enumerate(pages)]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,   # 記下每塊在該頁的起始位置，用來判斷涵蓋哪些條文
    )
    chunks = splitter.split_documents(page_docs)

    # 標記每一塊涵蓋了哪些條文（評估時要用）
    positions = _article_positions(pages)
    for c in chunks:
        start = c.metadata["start_index"]
        end = start + len(c.page_content)
        page_pos = positions[c.metadata["page"] - 1]
        # 這塊開頭所在的條文（開頭若剛好落在「第 X 條」標題上，也算這一條）
        active = [art for head, _, art in page_pos if head <= start][-1]
        # 這塊中間新開始的條文：必須包含到內文，只有「第 X 條」標題不算
        inside = [art for head, body, art in page_pos if start < head and body < end]
        covered = list(dict.fromkeys([active] + inside))              # 去重、保留順序
        # Chroma 的 metadata 不能存 list，所以用逗號接成字串
        c.metadata["articles"] = ",".join(covered)
        # 去掉 PDF 多餘的空白，讓文字乾淨一點
        c.page_content = re.sub(r"[ 　]+", " ", c.page_content)
    return chunks


MODES = {
    "recursive": recursive_documents,
    "article": article_documents,
    "article_split": article_split_documents,
    "hierarchical": hierarchical_documents,
}


def get_documents(mode: str) -> list[Document]:
    if mode not in MODES:
        raise ValueError(f"mode 只能是 {' / '.join(MODES)}")
    return MODES[mode]()


def fingerprint(mode: str) -> str:
    """會影響索引內容的設定。改了其中任何一個，就要重建索引。"""
    if mode == "recursive":
        chunking = f"size={CHUNK_SIZE},overlap={CHUNK_OVERLAP}"
    elif mode in ("article_split", "hierarchical"):
        chunking = f"max={ARTICLE_MAX_CHARS}"
    else:
        chunking = "-"
    return f"{EMBED_MODEL}|{mode}|{chunking}"


def open_index(mode: str) -> Chroma:
    """載入已經建好的索引，並檢查它是不是用「現在的設定」建的。"""
    db = Chroma(collection_name=mode, persist_directory=CHROMA_DIR,
                embedding_function=get_embeddings())
    built_with = (db._collection.metadata or {}).get("fingerprint")
    if built_with != fingerprint(mode):
        raise ValueError(
            f"[{mode}] 索引不存在，或是用不同的設定建的，請先重跑：python indexing.py {mode}\n"
            f"  索引的設定：{built_with}\n  現在的設定：{fingerprint(mode)}"
        )
    return db


def build_index(mode: str) -> None:
    docs = get_documents(mode)

    embeddings = get_embeddings()   # 載入一次就好，模型很大

    # 同一個 mode 重建時，先刪掉舊的 collection，避免新舊資料混在一起
    Chroma(collection_name=mode, persist_directory=CHROMA_DIR,
           embedding_function=embeddings).delete_collection()

    Chroma.from_documents(
        docs,
        embedding=embeddings,
        collection_name=mode,
        persist_directory=CHROMA_DIR,
        collection_metadata={
            "hnsw:space": "cosine",          # 用 cosine similarity 比較
            "fingerprint": fingerprint(mode),  # 記下建索引時的設定，載入時用來檢查
        },
    )

    lengths = [len(d.page_content) for d in docs]
    print(f"[{mode}] 索引完成：共 {len(docs)} 塊，"
          f"平均 {sum(lengths) / len(lengths):.0f} 字，最長 {max(lengths)} 字")


if __name__ == "__main__":
    build_index(sys.argv[1] if len(sys.argv) > 1 else "article")
