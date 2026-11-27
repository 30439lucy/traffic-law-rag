"""重排（Reranker）：兩段式檢索的第二段

第一段：向量搜尋（Bi-Encoder）先撈出 RERANK_CANDIDATES 塊，速度快但比較粗略
第二段：Reranker（Cross-Encoder）把「問題＋每一塊」配成一對，逐一打相關分數，
        再依分數重新排名，取前 k 塊

為什麼第二段比較準？
  向量搜尋的法條向量是事先算好的，算的時候還不知道會被問什麼；
  Reranker 是同時看著問題和法條在打分數，可以針對問的那個細節判斷。
為什麼不全部都用 Reranker？
  它沒辦法事先算，有幾塊就要跑幾次模型，所以只在第一段撈出的候選裡重排。

LangChain 的 HuggingFaceCrossEncoder 底層也是呼叫 sentence-transformers 的 CrossEncoder，
這裡直接使用，好處是拿得到每一塊的分數，也少依賴兩個套件。
"""
from sentence_transformers import CrossEncoder

from config import RERANK_CANDIDATES, RERANK_MODEL

_RERANKER = {}   # 模型只載入一次


def _get_reranker() -> CrossEncoder:
    if "model" not in _RERANKER:
        _RERANKER["model"] = CrossEncoder(RERANK_MODEL, max_length=512)
    return _RERANKER["model"]


def rerank_search(db, query: str, k: int):
    """先用向量搜尋撈候選，再用 Reranker 重排，回傳前 k 塊（格式跟 similarity_search 一樣）。"""
    candidates = db.similarity_search(query, k=RERANK_CANDIDATES)
    if not candidates:
        return []
    pairs = [[query, d.page_content] for d in candidates]   # 問題和每一塊配成一對
    scores = _get_reranker().predict(pairs)                  # 每一對一個相關分數，越高越相關
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    for d, s in ranked:
        d.metadata["rerank_score"] = float(s)                # 留著分數，之後做錯誤分析或設門檻用
    return [d for d, _ in ranked[:k]]
