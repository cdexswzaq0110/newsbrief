"""本機訓練、留出測試、增量入庫與壓測。模擬和本機事件不混用。"""
import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from newsbrief.config import RUNTIME, SEED
from newsbrief.discovery import ReadingRoom, connect, histories, Event, record, summary, model_path
from newsbrief.personal import TowerIndex, factorize, hybrid_scores, interactions, profile, train, unit
from newsbrief.recommend import TAIPEI
from newsbrief.release import load_bundle


def simulated(articles, rng):
    # 用類別模擬共同興趣。不能拿這個分數推估讀者 CTR。
    groups = defaultdict(list)
    for row in articles.itertuples():
        for desk in row.desks:
            groups[desk].append(row.id)
    groups = [ids for ids in groups.values() if len(ids) >= 10]
    if not groups:
        raise ValueError("沒有足夠的類別標註")
    # 均勻抽類別，再在該類別中不放回抽六篇。就算知道抽中哪一類，也猜不到下一篇。
    expectation = float(np.mean([min(1, 10 / (len(group) - 5)) for group in groups]))
    baselines = dict(random_hit10=10 / (len(articles) - 5), known_category_expected_hit10=expectation,
                     category_sizes=[len(group) for group in groups])
    sessions = [rng.choice(groups[i], 6, replace=False).tolist() for i in rng.integers(len(groups), size=400)]
    return sessions, baselines


def fit(room, articles, demo, rng):
    if demo:
        sessions, baselines = simulated(articles, rng)
    else:
        with closing(connect(room.folder)) as db:
            rows = histories(db)
            sessions = [rows[key] for key, in db.execute(
                "SELECT session FROM slots WHERE clicked IS NOT NULL GROUP BY session HAVING count(*)>=2 ORDER BY max(clicked),session")]
    if len(sessions) < 5:
        raise ValueError("本機紀錄至少需要五組各有兩次以上點擊的工作階段，或用 demo 產生獨立模擬資料")
    cut = int(.8 * len(sessions))
    training, held = sessions[:cut], sessions[cut:]
    # 模擬序列與隨機基準只從原始新聞庫抽樣，候選池也要排除本機新稿。
    v = room.vectors[:room.original] if demo else room.vectors
    u, i = train(v, training)
    tower = TowerIndex(v, u, i)
    clicks = interactions(training, len(v))
    factors = factorize(clicks)
    hits = defaultdict(int)
    cold = defaultdict(int)
    unseen = 0
    tested = 0
    for seq in held:
        history, target = seq[:-1], seq[-1]
        if target in history:
            continue
        tested += 1
        query = profile(v, history)
        scores = hybrid_scores(v, query, history, clicks, factors, tower)
        scores["two_tower"] = tower.embeddings @ unit(query @ u)
        is_new = not clicks[:, target].nnz
        unseen += is_new
        for name, score in scores.items():
            score[history] = -np.inf
            ranking = np.argsort(-score, kind="stable")
            if name in ("item_cf", "user_cf", "svd"):
                ranking = ranking[score[ranking] > 0]
            hit = int(target in ranking[:10])
            hits[name] += hit
            if is_new:
                cold[name] += hit
    if not tested:
        raise ValueError("留出組的目標都是已讀文章")
    source = "模擬序列" if demo else "本機點擊"
    stamp = datetime.now(TAIPEI).strftime("%Y%m%d-%H%M%S-%f")
    stem = "demo" if demo else "tower"
    output = room.folder / f"{stem}-{stamp}.npz"
    np.savez(output, user=u, item=i, source=source, digest=sha256(v[:room.original].tobytes()).hexdigest())
    report = dict(source=source, train=len(training), test=tested, cold=unseen,
                          index="FAISS" if tower.index else "NumPy",
                          hit10={k: n/tested for k,n in hits.items()},
                          cold_hit10={k: n/unseen for k,n in cold.items()} if unseen else {})
    if demo:
        report.update(expected=baselines, warning="同類別內隨機抽樣，沒有時間順序。僅驗證管線，請勿用來選模型。")
    else:
        report["warning"] = "本機會話依最後點擊排序，全庫離線診斷，未重建歷史曝光池，無法推論線上效果。"
    data = json.dumps(report, ensure_ascii=False, indent=2)
    output.with_suffix(".json").write_text(data, encoding="utf8")
    print(output, data)


def append(r, folder, path):
    doc = json.loads(path.read_text("utf8"))
    title, body = doc["title"].strip(), doc["body"].strip()
    if not title or not body or len(title) > 300 or len(body) > 20000:
        raise ValueError("請提供 1–300 字標題與 1–20000 字內文")
    vector = r.embedder.encode([title+"\n"+body])[0].astype("float32")
    with closing(connect(folder)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        i = len(r.articles) + db.execute("SELECT count(*) FROM additions").fetchone()[0]
        db.execute("INSERT INTO additions VALUES(?,?,?,?,?)",
                   (i,title,body,datetime.now(TAIPEI).date().isoformat(),vector.tobytes()))
        print("本機閱讀實驗文章", i)


def benchmark(r, folder, rng):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        model = model_path(folder)
        if model.exists():
            (path / model.name).write_bytes(model.read_bytes())
        room = ReadingRoom(r, path)
        elapsed = []
        with closing(connect(path)) as db:
            for j in range(100):
                session = f"{j%20:032x}"
                t = perf_counter()
                response = room.feed(session, rng)
                elapsed.append(1000*(perf_counter()-t))
                with db:
                    for pos, article in enumerate(response["items"]):
                        data = dict(session=session, ticket=article["ticket"])
                        record(db, Event(**data,kind="impression"))
                        if pos == 0:
                            record(db, Event(**data,kind="click"))
            print("模擬 100 次，模型",room.mode,"p50/p95/p99 ms",np.percentile(elapsed,[50,95,99]),summary(db))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["demo","train","append","benchmark"])
    parser.add_argument("--file", type=Path)
    args = parser.parse_args()
    bundle = Path(os.getenv("NEWS_BUNDLE", RUNTIME/"releases/v1"))
    folder = RUNTIME/"discovery"/bundle.name
    room_data, _ = load_bundle(bundle)
    rng = np.random.default_rng(SEED)
    if args.action == "append":
        if not args.file:
            parser.error("請指定 --file")
        append(room_data, folder, args.file)
    elif args.action == "benchmark":
        benchmark(room_data, folder, rng)
    else:
        fit(ReadingRoom(room_data,folder),room_data.articles,args.action=="demo",rng)
