"""在記憶體比較同一個排序器有無六張人工公告摘要。執行時不抓網站、不寫入 v1。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPENAI = "https://help.openai.com/en/articles/9624314-model-release-notes"

# 公告頁可能更新。日期採來源標示的公告日，文字是人工中文摘要。
CARDS = [
    ("2026-12-18", "Anthropic 說明下一代 Opus 的研究限制",
     "將攔截使用 Claude 協助大型語言模型預訓練研究的要求。非語言模型的推薦系統不在目標內，可能誤攔。",
     "https://www.anthropic.com/news/expanding-safeguards-ai-research"),
    ("2026-12-21", "Anthropic 公布內部兩週等待期的試行結果",
     "在一款新模型上暫緩用它做能力研究，期間可做安全工作。",
     "https://www.anthropic.com/news/piloting-a-speed-limit"),
    ("2026-12-23", "OpenAI 調整 ChatGPT 和 Codex 的可用模型",
     "GPT-5.6 Sol、Terra 在部分方案下架，保留部分例外，這次變更不影響 API。", OPENAI),
    ("2026-12-02", "Google 發表 Gemini 4 Live 及 Live Translate",
     "主打即時音訊對話和翻譯，公告稱涵蓋超過七十種語言。",
     "https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/"),
    ("2026-12-11", "總統出席臺南沙崙智慧創新算力中心動土典禮",
     "去年啟用的是國網雲端算力中心。這次另宣布臺灣智慧國家行動方案。",
     "https://www.president.gov.tw/News/40523"),
    ("2026-12-11", "OpenAI 開放 GPT-6.3 Astra 給 API 開發者",
     "針對程式設計、分析與研究等高難度工作。", OPENAI),
]
# 查詢日、記者的問法、預期可核對的卡片序號（從 0 開始）。末兩題只觀察邊界。
CASES = [
    ("2026-12-18", "Anthropic 封鎖訓練模型", 0),
    ("2026-12-21", "Anthropic 讓內部 AI 模型等待 14 天，以減緩 AI 自我改進", 1),
    ("2026-12-23", "OpenAI 退役 GPT-5.6 Sol 和 Terra，API 也停用了嗎？", 2),
    ("2026-12-02", "Google Gemini 4 Live 即時語音翻譯支援哪些語言？", 3),
    ("2026-12-11", "台南沙崙 AI 智慧創新算力中心是動土還是啟用？", 4),
    ("2026-12-11", "OpenAI 推出 GPT-6.3 Astra API", 5),
    ("2026-12-18", "Anthropic 禁止用 Claude 做推薦系統研究嗎？", 0),
    ("2026-12-17", "下一代 Opus 封鎖大語言模型預訓練研究", None),
]


def replay(bundle):
    import numpy as np
    import pandas as pd
    from newsbrief.pipeline import NewsBrief
    from newsbrief.retrieve import Retriever, top_k

    app = NewsBrief(bundle=bundle)
    old = app.retriever
    size = len(old.articles)
    cards = pd.DataFrame([
        dict(id=size+i, title=title, date=pd.Timestamp(day), body=body)
        for i, (day, title, body, _) in enumerate(CARDS)
    ])
    more = old.embedder.encode((cards.title + "\n" + cards.body).tolist())
    new = Retriever(pd.concat([old.articles, cards], ignore_index=True), np.vstack([old.vectors, more]))
    new.embedder = old.embedder
    print("原庫", size, "篇，最後日期", old.articles.date.max().date())
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf8"))
    for key in manifest["search"]:
        setattr(new, key, getattr(old, key))
    lexical_hits = fused_hits = 0
    for i, (day, query, expected) in enumerate(CASES):
        before = app.run(query, today=day)["articles"]
        available, lex, _ = new.signals(query, day)
        first = new.articles.iloc[available[top_k(lex, 1)]]
        after = new.search(query, day)
        ids = after.id.tolist()
        target = None if expected is None else size + expected
        pos = ids.index(target) + 1 if target in ids else "無"
        if i < len(CARDS):
            lexical_hits += int(first.id.tolist() == [target])
            fused_hits += int(pos == 1)
        print(day, query, "｜原庫", len(before), before[0]["title"] if before else "無",
              "｜補資料後 BM25", first.title.iloc[0] if len(first) else "無",
              "｜融合首篇", after.title.iloc[0] if ids else "無", "｜指定來源名次", pos if target else "公告前")
        if any(j >= size and CARDS[j-size][0] > day for j in ids):
            raise ValueError("公告前出現了卡片，請檢查日期")
    print(f"補卡後首篇命中指定來源　BM25 {lexical_hits}/{len(CARDS)}，融合 {fused_hits}/{len(CARDS)}。末兩題另看，不計分。")


def rankings(bundle):
    """僅輸出文章索引，讓沒有模型的人也能自己重算兩組成績。"""
    from evaluation.eval_retrieve import load_questions, rank, top_k
    from newsbrief.config import TEST_FROM
    from newsbrief.release import load_bundle

    r, _ = load_bundle(bundle)
    questions = [q for q in load_questions(r.articles, bundle / "news.duckdb") if q[2] >= TEST_FROM]
    vectors = r.embedder.encode_query([q[1] for q in questions])
    timed_scores = []
    for (src, title, day, gold), vector in zip(questions, vectors):
        idx, lex, dense = r.signals(title, day, vector, exclude=src)
        final = r.fuse(idx, rank(lex), rank(dense), day)
        timed = r.fuse(idx, rank(lex), rank(dense), day, wd=0)
        timed_scores.append(len(set(idx[top_k(timed, 10)]) & gold) / len(gold))
        row = [int(src), sorted(map(int, gold)), idx[top_k(lex, 10)].tolist(), idx[top_k(final, 10)].tolist()]
        print(json.dumps(row, separators=(",", ":")))
    print(f"字詞名次加時間，語意權重歸零　Recall@10 {sum(timed_scores)/len(timed_scores):.6f}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / ".runtime/releases/v1")
    parser.add_argument("--rankings", action="store_true", help="逐行輸出歷史測試題與排名")
    args = parser.parse_args()
    if not (args.bundle / "manifest.json").is_file():
        parser.error("這項實驗需要專案的 v1 模型包。前八關請執行 python -m lab.check。")
    if args.rankings:
        rankings(args.bundle)
    else:
        replay(args.bundle)
