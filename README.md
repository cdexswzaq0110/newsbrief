# newsbrief：突發線索的背景資料助手

突發新聞剛發生時，記者手上往往只有一句線索。輸入這句話，newsbrief 會在約 0.1 秒內（模型載入後）整理出：

1. 過去的相關報導，每一句都附日期與出處
2. 這類新聞發稿前要查證的項目
3. 找不到夠相關的報導時，直接說找不到

第一次使用請看[教學](教學.md)。

## 架構

```mermaid
flowchart LR
    A[一句線索] --> B[判斷新聞類別]
    A --> C[混合檢索<br/>BM25 + 向量 + 時間]
    KB[(8,700 篇舊報導)] --> C
    C --> D[挑出證據句]
    D -->|預設| E[直接引用原文]
    D -->|選用| F[LLM 改寫] --> G[系統回填出處<br/>逐句查核]
    B --> H[查證清單]
    E --> I[編輯判斷]
    G --> I
    H --> I
    I --> J[(使用紀錄<br/>DuckDB / SQL)]
```

| 檔案 | 做什麼 |
|---|---|
| `newsbrief/prepare.py` | 清理原始資料，產生文章表與「相關新聞」表 |
| `newsbrief/retrieve.py` | BM25、向量、時間三種訊號的混合檢索 |
| `newsbrief/classify.py` | 8 類新聞分類與查證清單 |
| `newsbrief/generate.py` | 挑證據句；選用的 LLM 改寫 |
| `newsbrief/verify.py` | 逐句查核 |
| `newsbrief/pipeline.py` | 串起流程、命令列介面、使用紀錄 |
| `newsbrief/sql.py` | 用 SQL 查文章庫與使用紀錄 |
| `evaluation/` | 四個評估程式，結果存到 `results/` |

## 執行

在 `newsbrief` 資料夾開 PowerShell。先設定編碼，中文才不會亂碼：

```powershell
$env:PYTHONUTF8=1
```

```powershell
.\.venv\Scripts\python.exe -W ignore -m newsbrief.pipeline "花蓮外海發生規模6.5地震，台北明顯搖晃"
```

## 成績

參數只用 2021 年以前的資料選，以下都是 2021 年以後的資料。

**檢索**（235 題；答案是編輯附在該篇的「相關新聞」）

| 方法 | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 | 0.421 | 0.442 | 0.376 |
| 向量 | 0.431 | 0.464 | 0.384 |
| 混合 | 0.476 | 0.503 | 0.421 |
| **混合＋時間** | **0.539** | **0.606** | **0.500** |

混合比 BM25 多 0.056（95% 信賴區間 0.030 到 0.085）；加上時間再多 0.062（0.040 到 0.088）。

**分類**（997 則，只看標題）：第一名命中率 72.0%，前兩名 86.4%。永遠猜最多的類別是 50.4%。

**查核器**（對真實標題動手腳，看抓到多少）

| 類型 | 被刪除比例 |
|---|---|
| 正確句（越低越好） | 12.5% |
| 改數字 | 95.9% |
| 配上另一篇相似報導 | 81.1% |
| 換地名 | 22.7% |
| 語意相反 | 7.7% |

**LLM 改寫**：抽查 40 句通過查核的句子，初步判斷仍有 9 句有錯（22.5%，95% 信賴區間約 12% 到 38%）。所以預設不用 LLM 改寫。這是開發途中的版本由 AI 初標的結果，需要人工複核，見 `results/ai_spotcheck_40.csv`。

## 從零重建

`data/`、`models/` 和 `.venv/` 不進版本控制。換一台電腦時：

1. 建立 Python 3.12 虛擬環境，依顯示卡安裝 torch，再安裝 `requirements.txt`。
2. 下載 [zhwikinews-20261201-pages-articles.xml.bz2](https://dumps.wikimedia.org/zhwikinews/20261201/zhwikinews-20261201-pages-articles.xml.bz2)，放到 `data/raw/`。維基媒體只保留近期版本，建議自己留一份。
3. 下載 [bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) 和 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)，放到 `models/`。只用預設模式的話，不需要後者。
4. 執行 `python -m newsbrief.prepare`，再執行 `evaluation/` 裡的四個評估。

## 已知限制

- 題目是完整標題，真實線索通常更粗略，實際效果可能較差。
- 編輯沒有附上的相關報導會被當成錯，所以 Recall 只是近似值。時間加權也可能部分受益於「編輯習慣附近期新聞」。
- 前 5 名的顯示門檻不夠精準：在新資料上保留 78% 的正確答案，但也留下 62% 的其他文章。
- 查證清單是初版，沒有經過資深編輯審訂。
- 文章庫是維基新聞，題材和台灣日報不同，部分內容也不是專業記者所寫。

## 資料與模型授權

- 文章：[中文維基新聞](https://zh.wikinews.org/)，2026-12-01 版，CC BY 4.0。內文經過清理並轉為繁體。
- 向量模型：BAAI/bge-small-zh-v1.5，MIT
- LLM：Qwen/Qwen2.5-1.5B-Instruct，Apache 2.0
