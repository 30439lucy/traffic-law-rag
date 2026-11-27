"""Step 4：Tool Use — 讓模型自己決定要用哪個工具

跟 rag.py 的差別：
  rag.py   ：每個問題都一定先查法條（程式寫死）
  agent.py ：給模型 3 個工具，由模型看問題自己決定要不要用、用哪一個

3 個工具：
  search_traffic_law：查法條（沿用現有的 Reranker 搜尋 + 換成完整條文）
  calculate         ：計算加減乘除（模型算數不可靠，交給程式算）
  get_today         ：查今天日期（模型本身不知道今天幾號）

重點觀念：
  模型只會「說」要用哪個工具，真正執行的是這支程式（run_tool），
  所以執行前要先檢查工具存不存在、參數對不對，出錯就把錯誤訊息交回給模型，不讓程式當掉。

用法（要先啟動 Ollama）：
    python agent.py "拒絕酒測會被罰多少錢？"
    python agent.py --demo          # 跑幾題示範，看模型選了哪些工具
"""
import ast
import operator
import sys
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from config import LLM_MODEL, TOP_K

MAX_STEPS = 4          # 最多來回幾次，避免模型鬼打牆、無限呼叫工具
MODE = "hierarchical"  # 查法條用哪一種切塊的索引

SYSTEM_PROMPT = (
    "你是協助查詢《道路交通管理處罰條例》的助理，可以使用工具。\n"
    "規則：\n"
    "1. 問到罰則、定義、規定時，用 search_traffic_law 查法條，只能根據查到的內容回答，並註明條號。\n"
    "2. 需要計算時用 calculate，不要自己心算。\n"
    "3. 問到今天日期，或要判斷規定是否已經生效時，用 get_today。\n"
    "4. 不需要工具的問題（例如打招呼）直接回答。\n"
    "5. 查不到答案就回答「條例中查無相關規定」，不要猜測。\n"
    "6. 一律使用繁體中文回答。"
)


# ── 工具 1：查法條（沿用現有的搜尋）──────────────────────────
_DB = {}   # 索引只載入一次，之後重複使用（載入時要讀 Embedding 模型，很花時間）


def _get_db():
    if "db" not in _DB:
        from indexing import open_index
        _DB["db"] = open_index(MODE)
    return _DB["db"]


@tool
def search_traffic_law(query: str) -> str:
    """查詢《道路交通管理處罰條例》的條文，包含各種違規的罰則、名詞定義與施行日期。
    query：要查詢的問題，用完整的句子描述，例如「拒絕酒測的罰則」。"""
    from rag import expand_to_articles, format_articles
    from rerank import rerank_search

    docs = rerank_search(_get_db(), query, k=TOP_K)  # 先撈候選、再用 Reranker 重排
    articles = expand_to_articles(docs)             # 換成完整條文
    if not articles:
        return "查不到相關條文。"
    return format_articles(articles)


# ── 工具 2：計算機（只允許加減乘除，避免執行到危險的程式）──────
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv, ast.USub: operator.neg}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("只支援 + - * / 的算式")


@tool
def calculate(expression: str) -> str:
    """計算數學算式，只支援加減乘除。需要精確數字時使用，不要自己心算。
    expression：算式，例如「180000 * 2」或「14 - 5」。"""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"算不出來：{e}"


# ── 工具 3：查今天日期 ───────────────────────────────────────
@tool
def get_today() -> str:
    """取得今天的日期，格式為 YYYY-MM-DD。問到今天、現在，或要判斷規定是否已經生效時使用。"""
    return date.today().isoformat()


TOOLS = {t.name: t for t in [search_traffic_law, calculate, get_today]}


def run_tool(name: str, args: dict) -> str:
    """統一的執行入口：模型說要用的工具，一律先檢查再執行，出錯就回傳錯誤訊息。"""
    if name not in TOOLS:
        return f"錯誤：沒有叫做 {name} 的工具，可用的工具有 {list(TOOLS)}"
    try:
        return str(TOOLS[name].invoke(args))
    except Exception as e:
        return f"錯誤：工具執行失敗（{e}）"


# ── Agent：問模型 → 要用工具就幫它執行 → 結果交回去 → 再問一次 ─────
_LLM = {}


def _get_llm():
    if "llm" not in _LLM:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=8192)
        _LLM["llm"] = llm.bind_tools(list(TOOLS.values()))   # 把工具說明書交給模型（內建的 Function Calling）
    return _LLM["llm"]


def run_agent(question: str, verbose: bool = True) -> dict:
    """回傳：最終回答、用過哪些工具。"""
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
    used = []
    for step in range(MAX_STEPS):
        reply = _get_llm().invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:                         # 沒有要用工具 → 這就是最終答案
            return {"answer": reply.content.strip(), "tools": used}
        for call in reply.tool_calls:                    # 有要用工具 → 由我們的程式執行
            result = run_tool(call["name"], call["args"])
            used.append(f"{call['name']}({call['args']})")
            if verbose:
                print(f"  第 {step + 1} 步：呼叫 {call['name']}({call['args']})")
            # 把工具結果寫回對話，模型下一輪才看得到
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
    return {"answer": "（已達到最大步數，還是沒有得到答案）", "tools": used}


DEMO_QUESTIONS = [
    "拒絕酒測會被罰多少錢？",                                      # 應該查法條
    "今天是幾月幾號？",                                            # 應該查日期，不用查法條
    "你好",                                                      # 什麼工具都不用
    "如果拒絕酒測被罰兩次，總共要罰多少錢？",                          # 查法條 + 計算
    "酒駕抽血檢測的新規定（第35條第6項）現在已經生效了嗎？",              # 查法條 + 查日期
]


if __name__ == "__main__":
    args = sys.argv[1:]
    questions = DEMO_QUESTIONS if "--demo" in args else [" ".join(args).strip()]
    if not questions[0]:
        sys.exit('用法：python agent.py "問題"  或  python agent.py --demo')
    for q in questions:
        print(f"\n問題：{q}")
        r = run_agent(q)
        print(f"用到的工具：{'、'.join(r['tools']) or '沒有'}")
        print(f"回答：{r['answer']}")
