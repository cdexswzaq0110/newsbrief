# NewsBrief｜模型退役，為什麼搜到球員？

一位記者朋友經常得追上其他媒體的快訊。假設今天看到「Anthropic 封鎖訓練模型」，編輯問「連我們的新聞推薦也受影響嗎？把原始公告給我。」這時最值錢的工作，是找對事件、圈出適用範圍，知道哪一句還不能寫。

[12 月 18 日的公告](https://www.anthropic.com/news/expanding-safeguards-ai-research)談的是從下一代 Opus 開始，限制使用 Claude 協助大型語言模型預訓練研究。非大語言模型的推薦系統不在目標內，但可能誤攔。[另一份 14 天等待期報告](https://www.anthropic.com/news/piloting-a-speed-limit)討論的是內部實驗。這個判讀來自人工核對。

**NewsBrief 現在能做什麼？** 追蹤公視與 BBC 中文的訂閱標題，根據線索找有日期的歷史報導，附原句、採訪清單並回收編輯決定。新標題不會自動進入舊聞庫。目前沒有直接監看 AI 公司公告、核准發稿或證實能縮短工時。

## 先做一次實驗

[**從零到面試｜實作、知識點與口試手冊**](docs/從零到面試.md) 是唯一學習入口。先用 Python 3.12 在 README.md 旁新增空白 `my_news.py`，照第一關輸入兩行。八關都不必下載模型。

```powershell
# Windows / PowerShell，專案根目錄
python -m lab.check
```

```bash
# Linux / WSL，專案根目錄
python3 -m lab.check
```

從挑出正確標題開始，接著排除未來文章、重算 235 題、融合名次、選擇新聞類別。測試會停在下一個未完成的任務。第六關讀的是[實際排名編號](results/rankings-v1.jsonl)，不含原始新聞或使用紀錄。

## 2026 年 12 月的失敗案例

v1 有 8,700 篇文章，清理後最新一篇是 2026-05-06。固定模型，把六張人工撰寫的官方公告摘要暫時放進記憶體，重建搜尋索引，再問相同問題。

| 記者線索 | 原庫的第一篇 | 加入摘要後的第一篇 |
|---|---|---|
| Anthropic 封鎖訓練模型 | 沒有結果 | 下一代 Opus 研究限制 |
| OpenAI 退役 GPT-5.6 Sol 和 Terra，API 也停用了嗎？ | 2008 年「老貓莫布里宣佈退役」 | 12 月 23 日的方案變更公告 |
| 台南沙崙 AI 智慧創新算力中心是動土還是啟用？ | 交通大學致遠樓落成 | 12 月 11 日的動土消息 |

補資料後，單用 BM25 和融合排序都在六題的第一名找到指定摘要。題目與摘要出自同一次人工整理，僅驗證能否找到已知來源。**優先補來源，再用獨立問題檢驗模型增益。** [完整結果與原始來源](docs/從零到面試.md#experiment) · [實驗腳本](lab/replay.py)

## 專案地圖

| 位置 | 用途 |
|---|---|
| [newsbrief](newsbrief) | 正式程式，從 pipeline.py 的 run 讀起 |
| [lab](lab) | 學習檢查器、十二月案例與重播，與服務隔離 |
| [evaluation](evaluation) · [results](results) | 產生測試題、比較方法、驗收版本與保存指標 |
| [tests](tests) · [deploy](deploy) · [維運手冊](docs/維運.md) | 測試、Kubernetes 部署、版本回復 |
| [queries](queries) | 命令列紀錄的 SQL 查詢範例 |
| [舊版教學存檔](docs/archive) · [地震圖](output/flow.png) | 保留舊版教材供查閱，不必依序讀完 |

## 一次值班怎麼用

1. 看[公視 Atom](https://news.pts.org.tw/xml/newsfeed.xml)和 [BBC 中文 RSS](https://feeds.bbci.co.uk/zhongwen/trad/rss.xml) 的標題、來源及時間。點來源核對原文，點標題帶入搜尋。只讀訂閱資料，不抓全文。依來源網址去重，跨媒體同事件仍可出現多次。
2. 用文字或標題查中文維基新聞。畫面顯示資料庫涵蓋到哪天。新標題不會自動成為可信史料。背景以舊文日期、原句與來源呈現，無合適內容就請人查找。
3. 勾選查證事項。用「採用／修改後採用／不採用」留下回饋。網頁服務只存結構化統計，不保存查詢原文。舊版命令列仍會在本機記錄輸入，請只用公開範例。

## 增加一個模型，換到了什麼？

以較早 491 題選參數，再對 2021-01-01 起的 235 個標題做比較。每題的已知答案是文末編輯附的相關新聞中符合日期的報導。先排除查詢文章本身。這是**離線排序**實驗。

| 方法 | 平均 Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| BM25，按用字 | 0.4208 | 0.4421 | 0.3761 |
| BGE，按語意 | 0.4314 | 0.4635 | 0.3840 |
| 加權倒數排名融合 | 0.4764 | 0.5028 | 0.4205 |
| 融合再加時間 | **0.5388** | **0.6060** | **0.4997** |

- 與 BM25 相比，平均召回率多 **11.80 個百分點**。逐題配對重抽 5,000 次，95% 區間約為 8.57～15.39 個百分點。[回測程式](evaluation/gate.py)
- **更嚴格的日期實驗**。原流程有同日先後不明、BM25 使用全庫統計兩個限制。只用前一天或更早的文章重新計算詞頻統計，剩 223 題有答案。BM25 為 39.73%，融合加時間為 51.62%。兩組題目不同，差值不能單獨歸因給某一項改動。
- **畫面會看到什麼**。現行前五名再篩選後，146/235 題至少命中一篇已標註文章，4 題沒有顯示文章。這與平均 Recall@10 是不同問題。
- **分類**。4,050 篇訓練、997 篇測試，第一名命中率 72.02%，固定看前兩名 86.36%，Macro-F1 0.5932。[各類別成績](results/classify.json)
- **為何預設引用**。刻意改錯的數字有 95.91% 被攔下，但反義句只攔下 7.69%。開發版抽取 40 句通過檢查的改寫，AI 初判 9 句有誤，尚未人工確認。改寫僅供命令列實驗。[查核結果](results/verify.json)

## 驗收證據

| 面試時可以驗證的問題 | 本次結果 |
|---|---|
| 只拿到程式、沒有模型，能驗證什麼？ | [GitHub Actions](https://github.com/cdexswzaq0110/newsbrief/actions/workflows/tests.yml) 跑離線測試和五種部署資源的結構檢查 |
| 換作業系統與裝置還能重現嗎？ | 同一份已訓練的 v1，[Windows GPU](results/gate-v1.json) 與 [Kubernetes Linux CPU](results/gate-k8s-v1.json) 的模型包摘要及全部輸出指標相同。可在 GitHub 比對兩份 JSON |
| 實際排程能抓資料嗎？ | 在 kind 單節點從 CronJob 手動啟動一次，讀到公視 25 則、BBC 中文 38 則。數量隨時間變動 |
| 更換服務進程後會丟紀錄嗎？ | 透過 Service 查兩次，重啟 Deployment 後仍讀到兩筆。這是測試查詢，沒有採用回饋 |

上述結果證明這一份模型包在兩個環境能重播，未涵蓋從零重新訓練的跨硬體一致性、長時間穩定性與多人壓測。詳細驗收步驟見[維運紀錄](docs/維運.md)。

## 先在本機跑

已準備好 Python 3.12、依賴、文章庫與 BGE 時使用以下指令。首次使用看[環境與版本說明](docs/維運.md)。若已建立 v1，跳過建立與寫入相同報告的兩行。

```powershell
# Windows / PowerShell，在專案根目錄
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m newsbrief.release v1
.\.venv\Scripts\python.exe -m evaluation.gate .runtime/releases/v1 --out .runtime/gates/v1.json
if ($LASTEXITCODE -ne 0) { throw "品質檢查未通過" }
$env:NEWS_AUTO_FEEDS='1'
.\.venv\Scripts\python.exe -m uvicorn newsbrief.api:app --host 127.0.0.1 --port 18764 --no-access-log
```

打開 [編輯台](http://127.0.0.1:18764)、[API 說明](http://127.0.0.1:18764/docs) 或 [統計](http://127.0.0.1:18764/metrics)。上方環境變數讓單機啟動後立即抓取、每十五分鐘更新。網頁每五分鐘重讀快取，首次可點「重讀清單」。Kubernetes 版改用 CronJob。保留原本的命令列入口。

```powershell
# Windows / PowerShell，在專案根目錄
.\.venv\Scripts\python.exe -m newsbrief.pipeline "花蓮外海發生規模6.5地震，台北明顯搖晃" --today 2026-12-26 --bundle .runtime/releases/v1
```

## 系統架構

```mermaid
flowchart TD
    D["中文維基新聞快照"] --> P["清理、授予類別標籤、抽取相關連結"]
    P --> T["離線建立版本：文章、BGE、向量、分類權重、參數"]
    T --> G{"版本校驗與回測 Job"}
    G -->|未過| X["停止更新，保留舊服務"]
    G -->|通過| A["Deployment：本機編輯台與 API"]
    G -.本機另行登記.-> M["MLflow 實驗與候選版"]
    F["媒體訂閱源"] --> C["CronJob 定時抓標題"]
    C --> S["線索快取"]
    S --> A
    A --> H["記者查證與回饋"]
    H --> Q["DuckDB 與 SQL 監測"]
```

範圍是單機示範與單節點部署設計。沒有自動發稿、商業新聞全文抓取、Threads 串接或正式環境成效聲明。操作限制與驗證層級詳見[維運手冊](docs/維運.md)。

## 從零重建

`data/`、`models/` 和 `.venv/` 不進版本控制。換一台電腦時：

1. 建立 Python 3.12 虛擬環境，依顯示卡安裝 torch，再安裝 `requirements.txt`。
2. 下載 [zhwikinews-20261201-pages-articles.xml.bz2](https://dumps.wikimedia.org/zhwikinews/20261201/zhwikinews-20261201-pages-articles.xml.bz2)，放到 `data/raw/`。維基媒體只保留近期版本，建議自己留一份。
3. 下載 [bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) 和 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)，放到 `models/`。只用預設模式的話，不需要後者。
4. 執行 `python -m newsbrief.prepare`，接著照上方流程打包。四項研究評估可獨立執行，改寫評估另需 Qwen。

## 已知限制

- 題目是完整標題，真實線索通常更粗略，實際效果可能較差。
- 編輯沒有附上的相關報導會被當成錯，所以 Recall 只是近似值。時間加權也可能部分受益於「編輯習慣附近期新聞」。
- 前 5 名的顯示門檻不夠精準：本次重播保留 211/265 筆前五名中的已知答案，也留下 574/910 筆未標註文章。缺少標註不能直接視為無關。
- 查證清單是初版，沒有經過資深編輯審訂。
- 文章庫是維基新聞，題材和台灣日報不同，部分內容也不是專業記者所寫。

## 資料與模型授權

- 文章：[中文維基新聞](https://zh.wikinews.org/)，2026-12-01 版，CC BY 4.0。內文經過清理並轉為繁體。
- 向量模型：BAAI/bge-small-zh-v1.5，MIT
- LLM：Qwen/Qwen2.5-1.5B-Instruct，Apache 2.0
