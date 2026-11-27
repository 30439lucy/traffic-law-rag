# 道路交通法規問答系統（RAG ＋ Tool Use）

以 **LangChain + Chroma + Ollama** 建置的《道路交通管理處罰條例》問答系統。
使用者用一般口語發問，系統先從法規中找出相關條文，再交給 LLM 根據條文回答，並附上條號。

這個專案的重點不只是「做出能回答的系統」，而是**用自己建立的測試集評估每一個設計選擇**：
比較 3 種切塊策略、加入 Reranker、評估 LLM 的回答，並做錯誤分析，找出系統真正的瓶頸。

## 主要結果

| 階段 | 做法 | 答案 Hit@1 | 答案 Hit@3 | 答案 Hit@5 |
|---|---|---|---|---|
| 基準 | 一般的遞迴切塊（recursive） | 14% | 32% | 41% |
| 改善 1 | 依法條「條 → 項 → 款」結構切塊（hierarchical） | 36% | 50% | 64% |
| 改善 2 | 再加上 Reranker 重排 | **59%** | **73%** | **82%** |

- **生成評估**（24 題人工評分）：14 題完全正確、3 題部分正確、7 題錯誤。錯誤中有 5 題是**搜尋沒找到正確條文**，只有 2 題是 LLM 讀錯，**瓶頸在檢索，不在 LLM**。
- **Tool Use**：給模型 3 個工具（查法條、計算機、查日期），單一步驟的題目都能選對工具；需要兩個步驟的題目，7B 模型會跳過其中一步。

詳細數據與逐題分析見 `RAG錯誤分析.xlsx`，逐題結果見 `results/` 資料夾。

## 使用的工具

- **語言**：Python
- **RAG 框架**：LangChain
- **向量資料庫**：Chroma
- **Embedding 模型**：BAAI/bge-small-zh-v1.5（Hugging Face，透過 sentence-transformers 載入）
- **Reranker**：BAAI/bge-reranker-base
- **LLM**：qwen2.5:7b，透過 Ollama 執行（開源模型，不需呼叫外部付費 API）
- **Tool Use**：LangChain 的 `@tool` ＋ `bind_tools`（Function Calling）
- **PDF 讀取**：pypdf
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

---

## 二、每個檔案在做什麼

### `config.py`：所有設定
所有**可以調整的參數**都集中在這裡，做實驗時只改這個檔案。

| 設定 | 目前的值 | 意思 |
|---|---|---|
| `EMBED_MODEL` | `BAAI/bge-small-zh-v1.5` | 把文字轉成向量的模型，選支援中文的 |
| `QUERY_PREFIX` | `为这个句子生成表示以用于检索相关文章：` | bge 模型規定問題前面要加的前綴（只加在問題，不加在條文） |
| `CHUNK_SIZE` | 300 | recursive 模式每塊最多幾個字 |
| `CHUNK_OVERLAP` | 50 | recursive 模式相鄰兩塊重疊幾個字 |
| `ARTICLE_MAX_CHARS` | 400 | hierarchical 模式：超過這個字數的條文要再切開 |
| `TOP_K` | 5 | 最後交給下一步的塊數 |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | 重排用的模型（加 `--rerank` 才會用到） |
| `RERANK_CANDIDATES` | 20 | 重排前，第一段向量搜尋要撈幾塊 |
| `LLM_MODEL` | `qwen2.5:7b` | 回答用的模型（透過 Ollama 執行） |

`get_embeddings()` 負責載入 Embedding 模型，並設定 `normalize_embeddings=True`（向量長度統一為 1，比較相似度時只看方向，也就是 cosine similarity）。
搜尋時會自動在**問題**前面加上 `QUERY_PREFIX`，條文則不加，這是 bge 模型官方的用法。

### `load_law.py`：讀取並整理法規
**輸入**：`data/traffic_law.pdf`
**輸出**：一條一筆的清單，例如 `{"article": "第53條", "chapter": "第二章 汽車", "text": "第1項 汽車駕駛人……"}`

處理的細節：
- 用「整行只有 `第 X 條`」來判斷條號，避免誤抓內文裡的「第 35 條第 6 項」
- 記錄每一條屬於哪一章
- 把 PDF 斷在句子中間的換行接回去，並標出「第 1 項、第 2 項」
- **過濾已刪除的條文**（7 條只寫「（刪除）」）
- **保留檔案開頭的施行說明**（哪些條文何時生效），存成 `article="施行說明"`

可以單獨執行來檢查結果：`python load_law.py`

### `indexing.py`：切塊、轉向量、存進 Chroma
**用法**：`python indexing.py <模式>`，模式可以是 `recursive`、`article`、`hierarchical`
**輸出**：`chroma_db/` 資料夾（向量資料庫），每種切法各存一個 collection

三種切塊策略：

| 模式 | 做法 | 角色 |
|---|---|---|
| `recursive` | 一頁 PDF 一份文件，用 LangChain 的 `RecursiveCharacterTextSplitter` 切塊（優先在段落、換行處切，太長才往下切） | **對照組**：框架常見的預設做法 |
| `article` | 用 `load_law.py` 的結果，一條法條一塊，開頭加上「第53條（第二章 汽車）」 | 依文件結構切割 |
| `hierarchical` | 依「條 → 項 → 款」階層切：不長的條文一條一塊；太長的依項切；單項還太長的清單依款切，**每塊都重複放上清單的開頭句**（罰則寫在這裡）；施行說明中跟某條有關的句子，另外做成那一條的一塊 | **主要方法**：每一塊單獨拿出來都看得懂、知道罰多少 |

每一塊都會在 metadata 記下 `articles`（這塊涵蓋哪些條文），供評估和附出處使用。
recursive 模式的一塊可能橫跨好幾條，程式會依每一塊在頁面上的位置判斷它包含哪些條文；只包含「第 X 條」標題、沒有內文的不算。

**設定檢查（fingerprint）**：建索引時會記下當時的設定（Embedding 模型、切塊方式與參數）。之後評估或問答時，如果 `config.py` 的設定已經改了、索引卻沒重建，程式會直接報錯提醒你重跑 `indexing.py`。

### `show_chunks.py`：檢查切塊結果
**用法**：`python show_chunks.py`（不需要 Embedding 模型，幾秒就跑完）
**輸出**：每種切法各一個 `chunks_<模式>.csv`（可用 Excel 打開），以及「切塊天花板」比較

**切塊天花板**：每一題的完整答案，有沒有完整落在同一塊裡，而且在 Embedding 模型讀得到的長度（約 500 字）內。做不到的題目，後面的模型再強都找不回來，所以這是檢索分數的上限。

### `check_tokens.py`：驗算每一塊的 token 數
**用法**：`python check_tokens.py`（或指定切法，例如 `python check_tokens.py hierarchical`）

`config.py` 的長度設定是用「字數」估計的，但模型的上限是用「token」算的。這支程式用 Embedding 模型自己的 Tokenizer，算出每種切法最長、最短的字數與 token 數，並列出超過模型上限（bge-small-zh 為 512 token）的塊。超過的部分會被模型默默截掉。

### `rerank.py`：重排（兩段式檢索的第二段）
1. 第一段：向量搜尋先撈出 `RERANK_CANDIDATES`（20）塊，速度快但比較粗略
2. 第二段：Reranker 把「問題＋每一塊」配成一對，逐一打相關分數，重新排名後取前 5 塊

為什麼第二段比較準：向量搜尋的條文向量是事先算好的，算的時候還不知道會被問什麼；Reranker 是同時看著問題和條文打分數。為什麼不全部都用 Reranker：它沒辦法事先算，有幾塊就要跑幾次模型，所以只在候選裡重排。

LangChain 的 `HuggingFaceCrossEncoder` 底層也是呼叫 sentence-transformers 的 `CrossEncoder`，這裡直接使用，好處是拿得到每一塊的分數（做錯誤分析用），也少依賴兩個套件。

### `evaluate.py`：評估檢索品質
**用法**：
```
python evaluate.py recursive article hierarchical   # 一次比較多種切法
python evaluate.py hierarchical --rerank                         # 加上 Reranker
```
**輸出**：畫面上的分數，以及逐題結果 `results_<模式>.csv`（加 `--rerank` 時是 `results_<模式>_rerank.csv`）

對每一題找出前 5 塊，用兩種標準計分：

| 指標 | 意思 |
|---|---|
| **條文 Recall@k** | 前 k 塊裡，有沒有屬於**正確條文**的塊 |
| **答案 Hit@k** | 前 k 塊裡，有沒有屬於正確條文、**而且真的包含答案那一段**的塊（用測試題的「答案關鍵字」比對；關鍵字可以用「｜」隔開好幾段，全部都要在同一塊裡才算） |

為什麼要兩種：一條長條文被切成好幾塊時，找到同一條的另一塊，不代表拿到了答案。答案 Hit@k 比較嚴格，更接近 LLM 實際能不能回答。
為什麼用 Hit 而不是 Precision／Recall：每一題只有一個包含答案的正確塊，用「前 k 名裡有沒有找到」最直接。

另外會列出「前 3 名沒拿到答案」的題目，方便做錯誤分析。
**拒答題**（正確條文為「無」）不計分，要用 `rag.py` 測 LLM 會不會亂答。

### `rag.py`：完整問答
**用法**：
```
python rag.py                              # 互動模式，可以一直問
python rag.py "開車闖紅燈罰多少？"            # 只問一題
python rag.py --rerank --all               # 測試題全部問一次（加上重排），存成 answers_hierarchical_rerank.csv
python rag.py --mode recursive "……"        # 指定使用哪一種切塊的索引（預設 hierarchical）
python rag.py --no-parent "……"             # 不換成完整條文，直接把小塊交給 LLM（用來比較）
```

流程採用 **Parent Document Retrieval（Small-to-Big）**：
1. **找**：用切好的小塊搜尋，小塊意思集中，比較容易找準
2. **換**：找到哪幾條的小塊，就換成那幾條的**完整條文**（最多 3 條）
3. **答**：把完整條文交給 LLM 回答

為什麼要換成完整條文：被切開的小塊常有「前項」「第一項第一款」等引用（被切開的 31 條條文中，幾乎每一條都有這類引用），單獨看不懂；換成完整條文後，LLM 能看到被引用的內容。

Prompt 的規則（降低亂掰）：
1. 只能根據參考資料回答，不可以自行推論參考資料沒有寫的內容
2. 註明依據的條號，條號要和參考資料原文一致
3. 問到罰則時要寫出具體金額
4. 同一條文對不同情況有不同罰則時，要選出和問題相符的那一種
5. 查不到就回答「條例中查無相關規定」
6. 條文尚未施行時要說明施行日期；沒提到施行日期時不可以自行判斷已經生效
7. 回答簡潔明確，一律使用繁體中文

LLM 透過 Ollama 執行，設定 `temperature=0`：照資料回答、不發揮創意，同一題每次回答也一致。
另外設定 `num_ctx=8192`：Ollama 預設一次能讀的長度比較短，完整條文最多 3 條約 6,000 字，不調大的話超過的部分會被默默截掉。

回答會一併回傳「找到的小塊」和「交給 LLM 的條文」（條號），讓答案可以追溯回原文，也用來判斷答錯時是搜尋錯還是生成錯。

### `agent.py`：Tool Use
**用法**：
```
python agent.py "拒絕酒測會被罰多少錢？"
python agent.py --demo          # 跑 5 題示範，看模型選了哪些工具
```

跟 `rag.py` 的差別：`rag.py` 每個問題都一定先查法條（程式寫死）；`agent.py` 給模型 3 個工具，**由模型看問題自己決定要不要用、用哪一個**。

| 工具 | 做什麼 | 為什麼需要 |
|---|---|---|
| `search_traffic_law` | 查法條（沿用 Reranker 搜尋 + 換成完整條文） | 模型不知道法條內容 |
| `calculate` | 計算加減乘除 | 模型算數不保證正確 |
| `get_today` | 回傳今天日期 | 模型不知道今天幾號 |

設計重點：
- 使用 LangChain 的 `@tool` 與 `bind_tools`（模型內建的 Function Calling），不用自己從文字裡解析 JSON
- **模型只負責說要用哪個工具，真正執行的是程式**：`run_tool` 執行前先檢查工具存不存在，出錯就把錯誤訊息交回給模型，不讓程式當掉
- 計算機只允許加減乘除，不使用 `eval()`，避免執行到危險的程式
- `MAX_STEPS = 4`：最多來回 4 次，避免模型鬼打牆、無限呼叫工具
- 工具結果會寫回對話，模型下一輪才看得到（模型本身沒有記憶）

### `test_questions.csv`：測試題
24 題，每題有「題型、問題、正確條文、條文位置、標準答案、答案關鍵字」。題型包含：單一條文、相似條文（容易找錯）、口語改寫、長條文、跨條文、拒答題、施行日期題。第 21～24 題專門測試切塊：清單後段的款是否還帶著罰則、定義是否還帶著「定義如下」、跨項引用。答案關鍵字是從條文原文擷取的一小段，用來檢查找到的塊是否真的包含答案。

### `RAG錯誤分析.xlsx`：結果與錯誤分析
各切法分數、Reranker 前後逐題比較、#12 的重排分數、生成評估（舊 prompt vs 新 prompt）、Tool Use 測試、錯誤原因統計。

### `results/`：實驗結果
程式跑出來的逐題結果，整理放在這個資料夾：

| 檔案 | 內容 | 產生方式 |
|---|---|---|
| `results_recursive.csv`、`results_article.csv`、`results_hierarchical.csv` | 三種切法的逐題檢索結果 | `evaluate.py` |
| `results_hierarchical_rerank.csv` | 加上 Reranker 後的逐題檢索結果 | `evaluate.py --rerank` |
| `answers_hierarchical_rerank.csv` | LLM 的回答（目前的 7 條規則 prompt） | `rag.py --rerank --all` |
| `answers_hierarchical_rerank_old_prompt.csv` | LLM 的回答（舊的 4 條規則 prompt，用來比較） | `rag.py --rerank --all` |

### `requirements.txt`：需要安裝的套件
用 `python -m pip install -r requirements.txt` 一次裝好。

### `data/`：原始資料
放法規 PDF（來源：全國法規資料庫）。

---

## 三、執行步驟

### 在 Google Colab 執行（開發時使用，需要 GPU）

上方選單「執行階段 → 變更執行階段類型」選 **T4 GPU**，然後依序執行：

```python
# 1. 掛載 Google Drive、進到專案資料夾、安裝套件
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/law-rag
!pip install -q -r requirements.txt
```

```python
# 2. 安裝並啟動 Ollama、下載 LLM
!sudo apt-get update && sudo apt-get install -y zstd
!curl -fsSL https://ollama.com/install.sh | sh

import subprocess, time
with open("ollama_server.log", "w") as log_file:
    subprocess.Popen(['ollama', 'serve'], stdout=log_file, stderr=log_file)
time.sleep(10)
subprocess.run(['ollama', 'pull', 'qwen2.5:7b'], check=True)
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

### 在自己的電腦執行

```powershell
python -m venv .venv
.\.venv\Scripts\activate            # Mac：source .venv/bin/activate
python -m pip install -r requirements.txt
# 另外到 https://ollama.com 安裝 Ollama，並執行 ollama pull qwen2.5:7b
# 之後的指令同上（去掉開頭的 !）
```

注意：請在 `law-rag` 資料夾裡執行指令，程式是用相對路徑找檔案的。

---

## 四、實驗紀錄

每次只改一個設定，用同一組 22 題（不含 2 題拒答題）評估。

| # | 改了什麼 | 切塊方式 | 答案 Hit@1 | 答案 Hit@3 | 答案 Hit@5 | 切塊天花板 |
|---|---|---|---|---|---|---|
| 1 | 基準 | recursive（300 字／重疊 50） | 14% | 32% | 41% | 19/22 |
| 2 | 改成依條文切 | article | 27% | 45% | 73% | 20/22 |
| 3 | 條 → 項 → 款階層切，清單每塊帶開頭句 | hierarchical（400 字） | 36% | 50% | 64% | 21/22 |
| 4 | 加上 Reranker（撈 20 塊重排取 5 塊） | hierarchical | **59%** | **73%** | **82%** | 21/22 |

觀察：
- recursive 的條文 Recall@5 有 73%，答案 Hit@5 卻只有 41%：常常找對條文，但答案被切壞了
- article 的 Hit@5 最高（73%），但長條文超過模型長度上限，後半段被截掉
- 測試題只有 22 題，1 題約 4.5%，差距在 2 題以內不能斷定好壞；Reranker 在 @1、@3 各多答對 5 題，是明確的進步

生成評估（hierarchical ＋ Reranker，24 題）：

| Prompt | 完全正確 | 部分正確 | 錯誤 | 觀察 |
|---|---|---|---|---|
| 4 條規則 | 14 | 4 | 6 | 有簡體字、回答較冗長 |
| 7 條規則（目前使用） | 14 | 3 | 7 | 改為繁體、回答較簡潔；但幻覺（#16、#20）沒有消失，#6 反而答錯 |

---

## 五、錯誤分析

**檢索：hierarchical 沒找到答案的 11 題**

| 原因 | 題目 | 例子 |
|---|---|---|
| 口語對不上法律用語 | #11、15、16、17 | 腳踏車／慢車、斑馬線／行人穿越道、開單／舉發 |
| 數字寫法不同 | #8 | 問「40 公里」，搜尋找到第 40 條 |
| 相似條文分不清 | #4、10、22 | 高速公路超速 → 找到一般道路超速 |
| 施行日期題 | #20 | 找到條文本身，不是施行說明 |
| 同一條的其他塊排在前面 | #12 | 第 35 條排第 3，有答案的塊排第 4 |
| 跨項引用 | #24 | 答案在第 1 項和第 5 項，切塊做不到 |

加上 Reranker 後，#4、#8、#10、#11、#17 進入前 3 名，但 **#12 反而變差**：把重排分數印出來看，正確的第 35 條只拿 0.874 分排第 8，前面是第 34、52、39 條這種「汽車駕駛人…處新臺幣…罰鍰」的短句（0.97 分）。法條寫的是「酒精濃度超過規定標準」，沒有「酒駕」這個詞，Reranker 比的比較像是句型。

**生成：錯誤的 7 題**
- **5 題是搜尋沒找到正確條文**（#12、15、16、20、22），其中 3 題 LLM 老實回答查無相關規定
- **2 題是 LLM 讀錯**：#13 第 35 條第 4 項同時寫了 18 萬和 27 萬，LLM 選錯；#6 把「不受三分鐘之限制」答成「不可以」
- **拿到正確條文的 17 題中，12 題完全正確、3 題部分正確、2 題答錯**

**幻覺**：#16 自行推論「腳踏車屬於汽機車」、#20 自行斷定新規定「已經生效」。即使 prompt 明確禁止，7B 模型仍然會發生。

**Tool Use**：單一步驟的 3 題工具都選對；兩個步驟的 2 題都跳過其中一步（例如問「生效了嗎」只查日期、沒查法條，就自行斷定已經生效）。

---

## 六、設計決策

| 決策 | 我的選擇 | 理由 |
|---|---|---|
| 切塊方式 | hierarchical（條 → 項 → 款） | 法規有明確的層級結構；清單後段的罰則寫在開頭句，切開時要一起帶著 |
| Chunk 大小 | 400 字 | bge-small-zh 最多讀 512 token，中文約一字一 token，留空間給條號與開頭句 |
| Embedding 模型 | BAAI/bge-small-zh-v1.5 | 支援中文、可在本機執行、MIT 授權可商用；排行榜只當參考，用自己的測試題驗證 |
| 向量資料庫 | Chroma | 輕量、可存檔，適合小型專案 |
| Reranker | BAAI/bge-reranker-base | 支援中文、可在本機執行；官方 C-MTEB 重排分數 base 與 large 只差不到 1 分，模型卻小一半 |
| 第一段候選數 | 20 塊（約全部 181 塊的一成） | 重排只能在候選裡挑，第一段要撈得夠廣 |
| top-k | 5 | 交給 LLM 的塊數；再換成最多 3 條完整條文 |
| LLM | qwen2.5:7b（Ollama） | 中文能力好、可在本機執行，資料不外傳；參考的教學用 1.5B，但小模型拿到正確條文仍容易答錯 |
| 不微調 LLM | 用 RAG＋Prompt | 法規更新時只要更新資料；評估顯示瓶頸在檢索而不是 LLM |

---

## 七、已知限制與下一步

**限制**
- **測試題只有 24 題**，同時用來比較策略，可能有過度針對測試題調整的風險；一般建議 30～50 題以上，拒答題也只有 2 題
- **口語與法律用語的落差**是目前最主要的錯誤來源
- 7B 模型在**多步驟的 Tool Use** 會跳過步驟，也仍有少數幻覺
- 生成評估是**人工評分**
- 目前以命令列執行，在 Colab 上開發；法規是公開資料，所以沒有資料外流的問題

**下一步**
1. **查詢改寫**：搜尋前先請 LLM 把口語改寫成法律用語（例如腳踏車 → 慢車），預期可改善 #12、15、16、22
2. **施行日期**：找到某條法條時，一併附上該條的施行說明，改善 #20
3. **擴充測試集**，並用 RAGAS 等框架自動評估 faithfulness
4. **部署**：包成 API（例如 FastAPI），並部署在公司內部的機器上，資料不離開公司
5. 多步驟任務：換用更大或針對工具呼叫微調過的模型，或把規劃與執行拆給不同角色
