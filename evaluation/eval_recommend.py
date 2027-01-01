"""回放編輯的相關新聞連結。只用開發集挑參數，比較內容排序與多樣性。"""
import json
import os
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from newsbrief.config import RUNTIME, RESULTS, TEST_FROM
from newsbrief.recommend import candidates, normalized, rerank, signals, recommend
from newsbrief.release import load_bundle
from .eval_retrieve import load_questions, metrics


def quality(r, ids, gold, k):
    ids = np.asarray(ids[:k], dtype=int)
    recall, mrr, ndcg = metrics(np.arange(len(ids)), ids, gold)
    if k < 10:
        # 原 metrics() 的理想清單固定為 10，@5 的分母需重新計算。
        discount = 1 / np.log2(np.arange(2, min(10, len(gold)) + 2))
        ndcg *= discount.sum() / discount[:k].sum()
    result = dict(recall=recall, mrr=mrr, ndcg=ndcg, size=len(ids), empty=float(not len(ids)))
    if len(ids) >= 2:
        vectors = r.vectors[ids]
        pairs = np.triu_indices(len(ids), 1)
        cos = (vectors @ vectors.T)[pairs]
        names = np.array([normalized(r.articles.at[i, "title"]) for i in ids])
        result.update(ild=np.mean(1 - cos), duplicates=np.mean((cos >= .95) | (names[pairs[0]] == names[pairs[1]])))
    return result


def average(rows):
    keys = sorted(set().union(*rows))
    return {k: round(float(np.mean([x[k] for x in rows if k in x])), 6) for k in keys} | {
        "n": len(rows), "pairs_available": sum("ild" in row for row in rows)}


def examples(r, questions):
    vectors = r.embedder.encode_query([q[1] for q in questions])
    for (_, title, day, gold), vector in zip(questions, vectors):
        yield day, gold, signals(r, title, day, vector=vector)


def tune(r, dev):
    # 先選時間尺度，再於相同召回池中選去重和 MMR。以 nDCG@10 優先。
    data = list(examples(r, dev))
    time_scores = {}
    for days in (365, 90, 30):
        rows = [quality(r, candidates(r, day, *raw, days=days)[0], gold, 10) for day, gold, raw in data]
        time_scores[days] = average(rows)
        # 時間穩健性檢查，只報告，不用保留組決定產品參數。
        time_scores[days]["last_quarter_ndcg"] = average(rows[3*len(rows)//4:])["ndcg"]
    days = max(time_scores, key=lambda key: time_scores[key]["ndcg"])
    pools = [(candidates(r, day, *raw, days=days), gold) for day, gold, raw in data]
    trials = []
    for duplicate, weight in product((.95, .98), (.6, .8, .9, 1.0)):
        rows = [quality(r, rerank(r, *pool, 10, weight, duplicate), gold, 10) for pool, gold in pools]
        trials.append(dict(duplicate=duplicate, weight=weight, **average(rows)))
    best = max(trials, key=lambda x: (x["ndcg"], x.get("ild", 0)))
    mmr = max((x for x in trials if x["weight"] < 1 and x["duplicate"] == best["duplicate"]),
              key=lambda x: (x["ndcg"], x.get("ild", 0)))
    return dict(days=days, duplicate=best["duplicate"], weight=best["weight"],
                experimental_weight=mmr["weight"]), time_scores, trials


def compare(r, test, params):
    rows = {}
    for day, gold, raw in examples(r, test):
        rankings = {}
        for days in (30, 365):
            rankings[f"no_gate_{days}"] = candidates(r, day, *raw, days=days, thresholded=False)[0]
        rankings["gate_365"] = candidates(r, day, *raw, days=365)[0]
        for method in ("bm25", "dense", "hybrid", "time"):
            pool, scores = candidates(r, day, *raw, method=method, days=params["days"])
            rankings[method] = pool
        rankings["dedup"] = rerank(r, pool, scores, 10, 1, params["duplicate"])
        rankings["mmr"] = rerank(r, pool, scores, 10, params["experimental_weight"], params["duplicate"])
        for method, ids in rankings.items():
            for k in (5, 10):
                rows.setdefault(f"{method}@{k}", []).append(quality(r, ids, gold, k))
    return {name: average(values) for name, values in rows.items()}


def distribution(r, rows):
    gaps = [(np.datetime64(day) - r.dates[i]).astype(int) for _, _, day, links in rows for i in links]
    return dict(questions=len(rows), answers_per_question=len(gaps)/len(rows),
                median_days=float(np.median(gaps)), within_30=float(np.mean(np.array(gaps) <= 30)))


def main():
    path = Path(os.getenv("NEWS_BUNDLE", RUNTIME / "releases/v1"))
    r, _ = load_bundle(path)
    dev, test = [], []
    for src, title, day, links in load_questions(r.articles, path / "news.duckdb"):
        gold = {i for i in links if r.dates[i] < np.datetime64(day)}
        if gold:
            (test if day >= TEST_FROM else dev).append((src, title, day, gold))
    dev.sort(key=lambda row: row[2])
    params, times, trials = tune(r, dev)
    print("開發集", len(dev), params, flush=True)
    results = compare(r, test, params)
    latency = []
    for src, *_ in test[:50]:
        start = perf_counter()
        recommend(r, article_id=src)
        latency.append((perf_counter() - start) * 1000)
    report = dict(version=path.name, split=TEST_FROM, dev_time=times, dev=trials, selected=params,
                  distribution=dict(dev=distribution(r, dev), test=distribution(r, test)),
                  test=results, warm_ms_p50_p95=np.percentile(latency, [50, 95]).tolist())
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "recommend.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(output, results["mmr@10"])


if __name__ == "__main__":
    main()
