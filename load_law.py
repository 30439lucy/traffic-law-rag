"""Step 0：讀取法規 PDF，整理成「一條一筆」的結構化資料。

輸出的每一筆長這樣：
    {"article": "第53條", "chapter": "第二章 汽車", "text": "1 汽車駕駛人，行經……"}

另外，檔案開頭的「施行說明」不屬於任何一條，單獨存成 article="施行說明"。
"""
import re

from pypdf import PdfReader

from config import PDF_PATH

# 整行只有「第 53 條」或「第 18-1 條」才算條號（避免誤抓內文裡的「第 35 條第 6 項」）
ARTICLE_RE = re.compile(r"^\s*第\s*(\d+(?:-\d+)?)\s*條\s*$")
# 章名，例如「   第 二 章 汽車」
CHAPTER_RE = re.compile(r"^\s*第\s*([一二三四五六七八九十]+)\s*章\s+([^\s，。、；]+)\s*$")
# 每一項開頭的數字，例如「1   汽車駕駛人……」
PARAGRAPH_RE = re.compile(r"^(\d{1,2})\s{2,}")


def read_pdf_pages(path: str = PDF_PATH) -> list[str]:
    return [page.extract_text() for page in PdfReader(path).pages]


def read_pdf_text(path: str = PDF_PATH) -> str:
    return "\n".join(read_pdf_pages(path))


def clean_lines(lines: list[str], mark_paragraphs: bool = True) -> str:
    """把 PDF 斷在句子中間的換行接回去，只在「項」的開頭保留換行。"""
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = PARAGRAPH_RE.match(line) if mark_paragraphs else None
        if m:  # 新的一項：換行，並標成「第1項」
            line = f"第{m.group(1)}項 " + line[m.end():]
            out.append("\n" + line)
        else:  # 同一段被 PDF 斷行：直接接在後面
            out.append(line)
    text = "".join(out).strip()
    text = re.sub(r"[ 　]+", "", text)              # 去掉多餘空白
    if mark_paragraphs:
        text = re.sub(r"^(第\d+項)", r"\1 ", text, flags=re.M)  # 項號後面留一個空格比較好讀
    return text


def load_articles(path: str = PDF_PATH) -> list[dict]:
    lines = read_pdf_text(path).splitlines()

    articles = []
    chapter = ""
    current_id, buffer = "施行說明", []   # 第一條之前的內容 = 施行說明

    def flush():
        # 施行說明開頭的數字是「1. 2. 3.」，不是「項」，所以不標項號
        text = clean_lines(buffer, mark_paragraphs=(current_id != "施行說明"))
        # 過濾掉「（刪除）」的空條文
        if text and text not in ("（刪除）", "(刪除)"):
            articles.append({"article": current_id, "chapter": chapter, "text": text})

    for line in lines:
        if m := CHAPTER_RE.match(line):
            flush()
            chapter = f"第{m.group(1)}章 {m.group(2)}"
            current_id, buffer = None, []
            continue
        if m := ARTICLE_RE.match(line):
            if current_id is not None:
                flush()
            current_id, buffer = f"第{m.group(1)}條", []
            continue
        buffer.append(line)

    flush()
    return articles


if __name__ == "__main__":
    articles = load_articles()
    print(f"共讀到 {len(articles)} 筆（含施行說明）")
    for a in articles[:3]:
        print(f"\n[{a['article']}]（{a['chapter'] or '無章節'}）\n{a['text'][:150]}")
