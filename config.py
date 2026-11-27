"""所有可以調整的設定都放在這裡。

做實驗時只改這個檔案，每改一次就重跑 indexing.py 和 evaluate.py，
並把「改了什麼、分數多少」記到 README 的實驗紀錄表。
"""
from langchain_huggingface import HuggingFaceEmbeddings

PDF_PATH = "data/traffic_law.pdf"
TEST_SET = "test_questions.csv"
CHROMA_DIR = "chroma_db"

# ── Embedding 模型 ──────────────────────────────────────
# 法規是中文，所以選支援中文的模型
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"

# bge 模型官方規定：「問題」前面要加這句話，「文件」不用加。
# 這是模型訓練時的格式，所以要照抄（簡體字，不要改成繁體）。
# 想比較「不加前綴」的效果，就改成 QUERY_PREFIX = ""，然後重跑 indexing 和 evaluate。
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

# ── 遞迴切塊（recursive 模式）的參數 ─────────────────────
CHUNK_SIZE = 300      # 每塊最多幾個字
CHUNK_OVERLAP = 50    # 相鄰兩塊重疊幾個字

# ── 依條文切塊、長條文再切開（article_split 模式）的參數 ───
# bge-small-zh 一次最多讀 512 個 token（中文約一字一個 token），超過會被截掉。
# 所以超過這個字數的條文，再依「項」切開；保留一些空間給條號標題。
ARTICLE_MAX_CHARS = 400

# ── 檢索 ────────────────────────────────────────────────
TOP_K = 5             # 每次找回幾塊

# ── 重排（Reranker，加上 --rerank 才會用到）─────────────────
# 兩段式：先用向量搜尋撈出 RERANK_CANDIDATES 塊，再用 Reranker 重新排名，取前 TOP_K 塊
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 20   # 第一段要撈幾塊（要撈得夠廣，正確答案沒撈到，重排也救不回來）

# ── 回答用的 LLM（透過 Ollama 在本機執行）────────────────
LLM_MODEL = "qwen2.5:7b"


class PrefixedEmbeddings(HuggingFaceEmbeddings):
    """只在「問題」前面加上 QUERY_PREFIX，文件不加。"""

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(QUERY_PREFIX + text)


def get_embeddings():
    # normalize_embeddings=True：向量長度統一為 1，比較相似度時只看方向
    return PrefixedEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
