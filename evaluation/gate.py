"""在候選版本上重播固定測試。只有通過檢查的版本可進入部署。"""
import argparse
from pathlib import Path
import json
import platform
from importlib.metadata import version
import numpy as np

from newsbrief.release import load_bundle, file_hash
from newsbrief.config import TEST_FROM, SEED
from newsbrief.retrieve import rank, top_k
from .eval_retrieve import load_questions, metrics, bootstrap_diff


def past_bm25(query_counts, lengths):
    """只用當時可見的文章算詞頻、文件頻率和平均長度。"""
    n = len(lengths)
    df = (query_counts > 0).sum(axis=0)
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
    return (idf * query_counts * 2.2 / (query_counts + norm[:, None])).sum(axis=1)


def check(path):
    r, _ = load_bundle(path)
    questions = [q for q in load_questions(r.articles, path / "news.duckdb") if q[2] >= TEST_FROM]
    if not questions:
        raise ValueError("沒有測試題")
    vecs = r.embedder.encode_query([q[1] for q in questions])
    tf = r.bm25.cv.transform(r._docs).tocsc()
    lengths = np.asarray(tf.sum(axis=1)).ravel()
    strict = []
    scores = {name: [] for name in ("bm25", "dense", "hybrid", "recency")}
    kept_hit = kept_total = empty = any_hit = 0
    for (source, title, day, gold), vector in zip(questions, vecs):
        idx, lex, dense = r.signals(title, day, vector, exclude=source)
        ranks = rank(lex), rank(dense)
        final = r.fuse(idx, *ranks, day)
        for name, signal in zip(scores, [lex, dense, r.fuse(idx, *ranks, day, wr=0), final]):
            scores[name].append(metrics(top_k(signal, 10), idx, gold))
        top = top_k(final, 5)
        selected = top[dense[top] >= max(r.MIN_SIMILARITY, dense[top].max() - r.MAX_GAP)]
        found = set(idx[selected]) & gold
        kept_hit += len(found)
        kept_total += len(selected)
        any_hit += bool(found)
        empty += not len(selected)
        # 日期沒有時分秒，另跑一組只看前一天以前的保守回測。
        earlier = r.dates[idx] < np.datetime64(day)
        prior = idx[earlier]
        known = gold.intersection(prior)
        if known:
            columns = r.bm25.cv.transform([title]).indices
            words = past_bm25(tf[:, columns][prior].toarray(), lengths[prior])
            fused = r.fuse(prior, rank(words), rank(dense[earlier]), day)
            strict.append([metrics(top_k(s, 10), prior, known)[0] for s in (words, fused)])
    values = {f"{name}_{key}": round(float(value), 6)
              for name, rows in scores.items()
              for key, value in zip(("recall10", "mrr10", "ndcg10"), np.mean(rows, axis=0))}
    values.update(queries=len(questions), returned=kept_total, matches=kept_hit,
                  queries_with_match=any_hit, empty=empty)
    delta, low, high = bootstrap_diff(np.array(scores["recency"])[:, 0], np.array(scores["bm25"])[:, 0])
    values.update(recall_delta=delta, ci_low=low, ci_high=high)
    if strict:
        base, mixed = np.mean(strict, axis=0)
        values.update(prior_day_queries=len(strict), prior_day_bm25=round(float(base), 6),
                      prior_day_recency=round(float(mixed), 6))
    passed = len(questions) == 235 and low > 0 and values["recency_recall10"] >= 0.53 and values["recency_ndcg10"] >= 0.49
    return dict(version=path.name, snapshot=file_hash(path / "manifest.json"), passed=passed,
                environment={p: version(p) for p in ["torch", "numpy", "scikit-learn", "transformers", "duckdb"]},
                python=platform.python_version(), seed=SEED, split=TEST_FROM, metrics=values)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = check(args.bundle)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as output:
            output.write(text)
    print(text)
    if not report["passed"]:
        raise SystemExit(1)
