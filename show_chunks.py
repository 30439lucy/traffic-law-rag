"""檢查切塊結果（不需要 Embedding 模型，也不需要建索引）

做兩件事：
1. 把每種切法切出來的塊存成表格，方便用 Excel 打開檢查
2. 計算「切塊天花板」：每一題的完整答案，有沒有完整落在同一塊裡，
   而且在 Embedding 模型讀得到的長度內。
   做不到的題目，不管後面的模型多強都找不回來，所以這是檢索分數的上限。

用法：
    python show_chunks.py
輸出：
    每種切法各一個 chunks_<模式>.csv，以及畫面上的天花板比較
"""
import csv

from evaluate import load_test_set, normalize
from indexing import MODES, get_documents

# bge-small-zh 一次最多讀約 512 個 token（中文約一字一個 token），超過的部分會被截掉
EMBED_VISIBLE_CHARS = 500


def save(name: str, docs) -> None:
    with open(f"chunks_{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["塊編號", "涵蓋條文", "字數", "內容"])
        for i, d in enumerate(docs, 1):
            writer.writerow([i, d.metadata["articles"], len(d.page_content), d.page_content])
    lengths = [len(d.page_content) for d in docs]
    print(f"[{name}] 共 {len(docs)} 塊，平均 {sum(lengths) / len(lengths):.0f} 字，"
          f"最短 {min(lengths)} 字，最長 {max(lengths)} 字 → chunks_{name}.csv")


def ceiling(docs, questions) -> list[str]:
    """回傳「完整答案沒有落在同一塊、或超出模型讀得到的範圍」的題目編號。"""
    failed = []
    for q in questions:
        ok = False
        for d in docs:
            text = normalize(d.page_content)
            if q["gold"] not in d.metadata["articles"].split(","):
                continue
            if not all(k in text for k in q["keywords"]):
                continue
            # 每個關鍵字都要在前 EMBED_VISIBLE_CHARS 字以內，模型才讀得到
            if max(text.find(k) + len(k) for k in q["keywords"]) <= EMBED_VISIBLE_CHARS:
                ok = True
                break
        if not ok:
            failed.append(q["編號"])
    return failed


if __name__ == "__main__":
    questions = load_test_set()
    results = {}
    for mode in MODES:
        docs = get_documents(mode)
        save(mode, docs)
        results[mode] = ceiling(docs, questions)

    print(f"\n===== 切塊天花板（共 {len(questions)} 題）=====")
    print("完整答案落在同一塊、而且在模型讀得到的範圍內，才算拿得到\n")
    for mode, failed in results.items():
        n = len(questions) - len(failed)
        print(f"{mode:<14} {n}/{len(questions)}  拿不到的題目：{'、'.join(failed) or '無'}")
