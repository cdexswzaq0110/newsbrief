"""檢索評估。題目＝新聞標題；標準答案＝編輯在該篇附上的「相關新聞」中較早發布的文章。

執行：python -m evaluation.eval_retrieve
2021 年以前的題目用來選參數，2021 年以後的題目只用來報告成績。
"""
import json

import duckdb
import numpy as np

from newsbrief.config import DB, RESULTS, SEED, TEST_FROM
from newsbrief.retrieve import Embedder, Retriever, load_articles, rank, top_k

K = 10


def load_questions(articles, path=DB):
    with duckdb.connect(str(path), read_only=True) as con:
        rows = con.execute("""
            SELECT r.src, list(r.dst) FROM related r
            JOIN articles a ON a.id = r.src JOIN articles b ON b.id = r.dst
            WHERE b.date <= a.date GROUP BY r.src ORDER BY r.src""").fetchall()
    return [(src, articles.at[src, "title"], str(articles.at[src, "date"])[:10], set(dst)) for src, dst in rows]


def metrics(order, idx, gold):
    hit = np.isin(idx[order], list(gold))
    dcg = (hit / np.log2(np.arange(2, len(hit) + 2))).sum()
    ideal = (1 / np.log2(np.arange(2, min(len(gold), K) + 2))).sum()
    first = np.flatnonzero(hit)
    return hit.sum() / len(gold), 1 / (first[0] + 1) if len(first) else 0.0, dcg / ideal


def bootstrap_diff(a, b, n=5000):
    """同一批題目成對重抽，回傳 a-b 平均差的 95% 信賴區間。"""
    d = np.asarray(a) - np.asarray(b)
    means = d[np.random.default_rng(SEED).integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(x), 4) for x in (d.mean(), *np.percentile(means, [2.5, 97.5]))]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("輸出目錄", RESULTS)
    articles = load_articles()
    questions = load_questions(articles)
    docs = (articles["title"] + "\n" + articles["body"]).tolist()
    titles = [q[1] for q in questions]

    r = Retriever(articles)
    query_simp = r.embedder.encode_query(titles)
    trad = Embedder(to_simplified=False)
    doc_trad, query_trad = trad.encode(docs), trad.encode_query(titles)
    is_test = np.array([q[2] >= TEST_FROM for q in questions])
    cached = [r.signals(q[1], q[2], query_simp[i], exclude=q[0]) for i, q in enumerate(questions)]

    ranks = [(rank(lex), rank(den)) for _, lex, den in cached]

    def run(score_of):
        return np.array([metrics(top_k(score_of(i, *cached[i]), K), cached[i][0], q[3])
                         for i, q in enumerate(questions)])

    def fused(**kw):
        return lambda i, idx, lex, den: r.fuse(idx, *ranks[i], questions[i][2], **kw)

    # 只看舊題目（dev）的 nDCG 來選參數
    def tune(grid):
        return max(grid, key=lambda kw: run(fused(**kw))[~is_test, 2].mean())

    best_mix = tune([dict(wd=w, wr=0) for w in (0.3, 0.4, 0.5, 0.6, 0.7)])
    best_time = tune([dict(wd=best_mix["wd"], wr=w, days=d) for w in (0, 0.25, 0.5, 1, 2) for d in (7, 30, 90, 365, 1000)])

    systems = {
        "BM25": run(lambda i, idx, lex, den: lex),
        "向量（繁體輸入）": run(lambda i, idx, lex, den: doc_trad[idx] @ query_trad[i]),
        "向量（轉簡體輸入）": run(lambda i, idx, lex, den: den),
        "混合": run(fused(**best_mix)),
        "混合＋時間": run(fused(**best_time)),
    }
    report = {"題數": {"dev": int((~is_test).sum()), "test": int(is_test.sum())},
              "選出的參數": {"混合": best_mix, "混合＋時間": best_time}}
    for split, mask in [("dev", ~is_test), ("test", is_test)]:
        report[split] = {name: dict(zip([f"Recall@{K}", f"MRR@{K}", f"nDCG@{K}"], m[mask].mean(0).round(4).tolist()))
                         for name, m in systems.items()}
    t = {name: m[is_test, 0] for name, m in systems.items()}
    report["test Recall@10 差異 [平均, 95% 信賴區間]"] = {
        "混合 − BM25": bootstrap_diff(t["混合"], t["BM25"]),
        "混合＋時間 − 混合": bootstrap_diff(t["混合＋時間"], t["混合"]),
        "轉簡體 − 繁體": bootstrap_diff(t["向量（轉簡體輸入）"], t["向量（繁體輸入）"]),
    }
    # 顯示門檻：只用舊題目前 5 名裡的正確答案決定，再看新題目上擋掉多少
    def top5(mask, params=best_time):
        sim, gap, good = [], [], []
        for i in np.flatnonzero(mask):
            idx, _, den = cached[i]
            t = top_k(r.fuse(idx, *ranks[i], questions[i][2], **params), 5)
            sim += list(den[t]); gap += list(den[t].max() - den[t]); good += list(np.isin(idx[t], list(questions[i][3])))
        return np.array(sim), np.array(gap), np.array(good)

    sim, gap, good = top5(~is_test)
    low, far = float(np.percentile(sim[good], 5)), float(np.percentile(gap[good], 90))
    sim, gap, good = top5(is_test)
    keep = (sim >= low) & (gap <= far)
    report["顯示門檻"] = {"MIN_SIMILARITY": round(low, 3), "MAX_GAP": round(far, 3),
                      "test 前 5 名中，正確答案保留比例": round(float(keep[good].mean()), 4),
                      "test 前 5 名中，其他文章保留比例": round(float(keep[~good].mean()), 4)}
    sim, gap, good = top5(is_test, {})
    deployed = (sim >= r.MIN_SIMILARITY) & (gap <= r.MAX_GAP)
    report["現行門檻"] = {"min": r.MIN_SIMILARITY, "gap": r.MAX_GAP,
                       "已標註保留": int(deployed[good].sum()), "未標註保留": int(deployed[~good].sum())}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (RESULTS / "retrieve.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
