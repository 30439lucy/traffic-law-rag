# 道路交通法規問答系統（RAG ＋ Tool Use）

以 LangChain + Chroma + Ollama 建置的《道路交通管理處罰條例》問答系統。  
使用者用一般口語發問，系統先從法規中找出相關條文，再交給 LLM 根據條文回答，並附上條號。

## 主要結果

**檢索**（22 題，不含 2 題拒答題）

| 階段 | 做法 | 答案 Hit@1 | 答案 Hit@3 | 答案 Hit@5 |
|---|---|---|---|---|
| 基準 | 一般的遞迴切塊（recursive） | 14% | 32% | 41% |
| 改善 1 | 依法條「條 → 項 → 款」結構切塊（hierarchical） | 36% | 50% | 64% |
| 改善 2 | 再加上 Reranker 重排 | **59%** | **73%** | **82%** |

**生成**（24 題人工評分，檢索都用 hierarchical ＋ Reranker）

| LLM | 完全正確 | 部分正確 | 錯誤 |
|---|---|---|---|
| qwen3.5:9b | **17** | **1** | **6** |

- 錯的 6 題中有 **5 題是搜尋沒找到正確條文**，只有 1 題是 LLM 讀錯。
- 搜尋沒找到正確條文的 5 題中，4 題 LLM 回答找不到或無法判斷，沒有亂編。

**Tool Use**（5 題示範，給模型 3 個工具：查法條、計算機、查日期）

- 工具選對 **5/5**，需要兩個步驟的題目都完整執行
- 答案 2 題正確、1 題部分正確、2 題錯誤（錯誤都是讀錯第 35 條的金額）

詳細的逐題評分與錯誤分析見 `RAG錯誤分析.xlsx`，程式跑出來的逐題結果見 `results/` 資料夾。

## 使用的工具

- **語言**：Python
- **RAG 框架**：LangChain
- **向量資料庫**：Chroma
- **Embedding 模型**：BAAI/bge-small-zh-v1.5（Hugging Face）
- **Reranker**：BAAI/bge-reranker-base
- **LLM**：qwen3.5:9b，透過 Ollama 在本地端執行
- **Tool Use**：Function Calling
- **開發環境**：Google Colab（T4 GPU）

---

## 一、整體流程

```
             ┌──────────── 離線：只有法規更新時才需要重跑 ────────────┐
法規 PDF ──▶ load_law.py ──▶ indexing.py ──▶ Chroma 向量資料庫（chroma_db/）
            （讀取、清理）   （切塊、轉向量）
             └────────────────────────────────────────────────────────┘

             ┌─────────────────────── 即時：使用者每次發問 ───────────────────────┐
問題 ──▶ 向量搜尋撈 20 塊 ──▶ Reranker 重排取前 5 塊 ──▶ 換成完整條文 ──▶ LLM ──▶ 回答＋條號
        └──────────────── Retrieval ────────────────┘   └──────── Generation ────────┘
             （evaluate.py 評估這一段）                      （rag.py 執行完整流程）
             └──────────────────────────────────────────────────────────────────────┘

Tool Use（agent.py）：模型自己決定要不要用工具
問題 ──▶ 模型 ──▶ 要用工具？ ──是──▶ 程式執行工具（查法條／計算機／查日期）──▶ 結果交回模型 ──┐
                       │                                                                      │
                       └──否──▶ 最終回答          ◀──────────── 再問一次（最多 4 次）◀─────────┘
```

| RAG 階段 | 做什麼 | 對應檔案 |
|---|---|---|
| Indexing | 讀 PDF → 切塊 → 轉向量 → 存進 Chroma | `load_law.py`、`indexing.py` |
| Retrieval | 向量搜尋撈候選 → Reranker 重排 | `rerank.py`、`evaluate.py`（評估） |
| Generation | 完整條文＋問題組成 Prompt → LLM 回答 | `rag.py` |
| Tool Use | 模型自己選工具，程式負責執行 | `agent.py` |

## 二、檔案說明

| 檔案 | 功能 |
|---|---|
| `config.py` | 所有可以調整的設定（Embedding 模型、切塊大小、Reranker、LLM 等），做實驗時只改這個檔案 |
| `load_law.py` | 讀取法規 PDF，整理成一條一筆，記錄章節、標出項次、過濾已刪除條文、保留施行說明 |
| `indexing.py` | 依指定的切塊方式（recursive／article／hierarchical）切塊、轉向量，存進 Chroma |
| `show_chunks.py` | 輸出每種切法的切塊結果，並計算「切塊天花板」（答案有沒有完整落在同一塊裡） |
| `check_tokens.py` | 用 Embedding 模型的 Tokenizer 計算每塊的 token 數，找出超過模型上限（512 token）的塊 |
| `rerank.py` | 兩段式檢索：先用向量搜尋撈 20 塊，再用 Reranker 重新排名取前 5 塊 |
| `evaluate.py` | 評估檢索品質，計算條文 Recall@k 與答案 Hit@k，輸出逐題結果 |
| `rag.py` | 完整問答：搜尋 → 換成完整條文（Parent Document Retrieval，最多 3 條）→ 交給 LLM 回答 |
| `agent.py` | Tool Use：給模型查法條、計算機、查日期 3 個工具，由模型自己決定要用哪一個（最多 4 步） |
| `test_questions.csv` | 24 題測試題，包含單一條文、相似條文、口語改寫、長條文、跨條文、拒答題、施行日期等題型 |
| `RAG錯誤分析.xlsx` | qwen3.5:9b 的逐題評分（評分、錯誤原因、說明）與 Tool Use 測試結果 |
| `requirements.txt` | 需要安裝的套件 |
| `data/` | 法規 PDF（來源：全國法規資料庫） |
| `results/` | 程式跑出來的逐題結果（見下表） |

`results/` 資料夾：

| 檔案 | 內容 | 產生方式 |
|---|---|---|
| `results_hierarchical.csv` | hierarchical 的逐題檢索結果 | `evaluate.py hierarchical` |
| `results_hierarchical_rerank.csv` | 加上 Reranker 後的逐題檢索結果 | `evaluate.py hierarchical --rerank` |
| `answers_hierarchical_rerank.csv` | LLM（qwen3.5:9b）的逐題回答 | `rag.py --rerank --all` |

## 三、執行步驟（Google Colab）

上方選單「執行階段 → 變更執行階段類型」選 **T4 GPU**，然後依序執行：

```python
# 1. 掛載 Google Drive、進到專案資料夾、安裝套件
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/law-rag
!pip install -q -r requirements.txt
```

```python
# 2. 安裝並啟動 Ollama、下載 LLM（模型名稱要跟 config.py 的 LLM_MODEL 一樣）
!sudo apt-get update && sudo apt-get install -y zstd
!curl -fsSL https://ollama.com/install.sh | sh

import subprocess, time
with open("ollama_server.log", "w") as log_file:
    subprocess.Popen(['ollama', 'serve'], stdout=log_file, stderr=log_file)
time.sleep(10)
subprocess.run(['ollama', 'pull', 'qwen3.5:9b'], check=True)
```

```python
# 3. 建立索引（第一次才需要；改了 Embedding 或切塊設定也要重跑）
!python indexing.py hierarchical
!python indexing.py recursive      # 要比較切法時才需要
!python indexing.py article        # 要比較切法時才需要

# 4. 評估檢索
!python evaluate.py recursive article hierarchical
!python evaluate.py hierarchical --rerank

# 5. 完整問答，產生結果表格後人工評分
!python rag.py --rerank --all

# 6. Tool Use 示範
!python agent.py --demo
```

注意：請在 law-rag 資料夾裡執行指令，程式是用相對路徑找檔案的。

## 四、實驗紀錄

每次只改一個設定，用同一組 22 題（不含 2 題拒答題）評估檢索。

| # | 改了什麼 | 切塊方式 | 答案 Hit@1 | 答案 Hit@3 | 答案 Hit@5 | 切塊天花板 |
|---|---|---|---|---|---|---|
| 1 | 基準 | recursive（300 字／重疊 50） | 14% | 32% | 41% | 19/22 |
| 2 | 改成依條文切 | article | 27% | 45% | 73% | 20/22 |
| 3 | 條 → 項 → 款階層切，清單每塊帶開頭句 | hierarchical（400 字） | 36% | 50% | 64% | 21/22 |
| 4 | 加上 Reranker（撈 20 塊重排取 5 塊） | hierarchical | 59% | 73% | 82% | 21/22 |

切塊天花板：每一題的完整答案，有沒有完整落在同一塊裡。做不到的題目，後面的模型再強都找不回來，所以這是檢索分數的上限。

觀察：
- article 的 Hit@5 最高（73%），但長條文超過 Embedding 模型的長度上限，後半段會被截掉
- 測試題只有 22 題，1 題約 4.5%，差距在 2 題以內不能斷定好壞；Reranker 在 @1、@3 各多答對 5 題，是明確的進步

## 五、錯誤分析

### 檢索：hierarchical 前 3 名沒拿到答案的 11 題

| 原因 | 題目 | 例子 |
|---|---|---|
| 口語對不上法律用語 | #11、15、16、17 | 腳踏車／慢車、斑馬線／行人穿越道、開單／舉發 |
| 數字寫法不同 | #8 | 問「40 公里」，搜尋找到第 40 條 |
| 相似條文分不清 | #4、10、22 | 高速公路超速 → 找到一般道路超速 |
| 施行日期題 | #20 | 找到條文本身，不是施行說明 |
| 同一條的其他塊排在前面 | #12 | 第 35 條排第 3，有答案的塊排第 4 |
| 跨項引用 | #24 | 答案在第 1 項和第 5 項，切塊做不到 |

加上 Reranker 後，#4、#8、#10、#11、#17 進入前 3 名，但 **#12 反而變差**：正確的第 35 條重排後只排第 8，前面是第 34、52、39 條這種「汽車駕駛人…處新臺幣…罰鍰」的短句。法條寫的是「酒精濃度超過規定標準」，沒有「酒駕」這個詞，Reranker 比的比較像是句型。

另外，#15、#22 的正確條文在前 5 塊裡（第 4 名），但前 3 名的塊已經佔滿 3 條條文，受限於「最多交給 LLM 3 條」而被切掉。

### 生成：錯誤與部分正確的 7 題

判斷「搜尋錯」還是「生成錯」的方法：看正確條文有沒有交給 LLM。

**搜尋造成（5 題）**：正確條文沒有交給 LLM
- #12、15、16：回答找不到相關規定，沒有亂編
- #20：回答參考資料沒提到施行日期、無法判斷是否生效，沒有自行斷定
- #22：沒有回答找不到，而是套用第 53 條闖紅燈的罰則（幻覺）

**生成造成（2 題）**：正確條文有交給 LLM
- #13（錯誤）：第 35 條第 4 項同時寫了 18 萬（拒絕酒測）和 27 萬（拒絕毒品測試），LLM 選錯
- #24（部分正確）：條號正確，但漏掉第 5 項「應以最高額處罰」，沒有說出應罰 1,200 元

**其他觀察**
- 拿到正確條文的 17 題中，15 題完全正確
- LLM 常回答問題沒問到的內容（#1、2、8、13、18）。多數內容正確，但 #13 多講的部分有好幾處錯誤

**評分標準**
- **完全正確**：金額、條號（條、項）正確，沒有參考資料以外的內容；沒寫到款不扣分
- **部分正確**：主要內容或金額正確，但條號引用錯誤、夾雜不相關的內容，或漏掉影響答案的關鍵規定
- **錯誤**：答案錯誤、答反，或該回答卻回答查無相關規定

### Tool Use

- 工具都選對，兩個步驟的題目（先查法條再計算、先查日期再查法條）都有完整執行
- 錯的 2 題都是讀錯第 35 條第 4 項的金額，跟 RAG 的 #13 是同一個錯誤
- 「抽血新規定生效了嗎」這題，RAG 找不到施行說明，Agent 則自己把查詢改成「…施行日期」，找到施行說明，再比對今天的日期，判斷尚未生效。但回答中把施行日說成隔年 1 月 1 日（正確是 115 年 12 月 31 日），算部分正確

## 六、已知限制與下一步

**限制**
- 測試題只有 24 題，同時用來比較策略，可能有過度針對測試題調整的風險；拒答題也只有 2 題
- 錯誤主要來自檢索：口語與法律用語的落差、相似條文分不清
- LLM 會讀錯同一條文裡不同情況的金額（#13），也不容易把同一條的不同項連起來（#24）
- LLM 常回答問題沒問到的內容，回答越長，出錯的機會越多
- 生成評估是人工評分
- 目前以命令列執行，在 Colab 上開發

**下一步**
- **查詢改寫**：搜尋前先請 LLM 把口語改寫成法律用語（例如腳踏車 → 慢車）。Tool Use 的測試中，Agent 自己改寫查詢就找到了施行說明，可以驗證這個方向
- **交給 LLM 的條文數量**：#15、#22 因為最多只交 3 條而被切掉，可以比較交 3 條和 5 條的差別
- **Prompt**：更明確限制只回答問題問到的情況
- 擴充測試集，並用 RAGAS 等框架自動評估
- **部署**：包成 API（例如 FastAPI），並用 Docker 部署在公司內部的機器上，資料不離開公司
