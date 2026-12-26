# NewsBrief｜同業發快訊了，記者要先查什麼？

一位記者朋友經常得跟上其他媒體的報導。想像他剛看到「花蓮外海規模 6.5」，編輯就問：「上次呢？」搜尋第一篇寫著 7.2。這是另一場地震。若把舊數字接到新標題後面，稿子會更快，也會錯得很具體。

NewsBrief 把三件事分開。**看看別人在報什麼，查以前發生過什麼，列出這次還要向誰確認什麼。** 前兩項提供來源，第三項留給記者。地震情境是教學示例，尚無新聞室實測省時數據。

[第一次值班 · 互動教學](output/first-shift.html)　·　[逐支程式導覽](docs/記者的一班.md)　·　[重建、部署與回復](docs/維運.md)　·　[實驗報告](results/gate-v1.json)

> **不需要先裝模型。** 下載或複製專案後，直接雙擊 `output/first-shift.html`。在第 3 頁試著把容許差距從 0.10 改成 0.05。這份離線教具會重播已記錄的案例。要用自己的線索查詢，請啟動下方本機服務。

![地震案例中，線索分成歷史報導與採訪清單兩條路](output/flow.png)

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
| 只拿到程式、沒有模型，能驗證什麼？ | [GitHub Actions](https://github.com/cdexswzaq0110/newsbrief/actions/workflows/tests.yml) 跑 30 個測試和五種部署資源的結構檢查 |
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
