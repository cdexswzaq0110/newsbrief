"""離線建立不可覆寫的版本包：新聞庫、向量、分類器，以及查證用的兩個模型。"""
import argparse
import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
from .classify import DeskClassifier
from .config import CLAIM_MODEL, DB, EMBED_MODEL, MULTILINGUAL_MODEL, RUNTIME, SEARCH, CLASSIFIER_C, SECOND_AT
from .retrieve import Embedder, Retriever, file_hash, load_articles, vector_key


def validate(articles, vectors):
    if not len(articles) or not np.array_equal(articles.id, np.arange(len(articles))):
        raise ValueError("文章編號須從 0 連續排列")
    if articles.date.isna().any() or any(articles[k].fillna("").str.strip().eq("").any() for k in ("title", "body")):
        raise ValueError("缺少日期、標題或內文")
    if vectors.shape != (len(articles), 512) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("向量筆數、維度或長度錯誤")


def build(target):
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(DB, target / "news.duckdb")
    shutil.copytree(EMBED_MODEL, target / "bge", ignore=shutil.ignore_patterns(".cache", "*.md"))
    if (CLAIM_MODEL / "exam.json").exists():             # 判斷關係的模型和找原文的模型要一起換，不能只換一個
        shutil.copytree(CLAIM_MODEL, target / "claim")
        shutil.copytree(MULTILINGUAL_MODEL, target / "e5", ignore=shutil.ignore_patterns(".cache", "*.md"))
    with duckdb.connect(str(target / "news.duckdb"), read_only=True) as con:
        if con.execute("""SELECT count(*) FROM related r
            LEFT JOIN articles a ON a.id=r.src LEFT JOIN articles b ON b.id=r.dst
            WHERE a.id IS NULL OR b.id IS NULL OR r.src=r.dst""").fetchone()[0]:
            raise ValueError("新聞關聯失效")
    articles = load_articles(target / "news.duckdb")
    r = Retriever(articles)
    validate(articles, r.vectors)
    np.save(target / "vectors.npy", r.vectors)
    labelled = articles[articles.desks.map(len) > 0]
    clf = DeskClassifier(r.embedder).fit(labelled.title, labelled.desks)
    estimators = clf.model.estimators_
    clf.weights = np.vstack([e.coef_ for e in estimators])
    clf.bias = np.concatenate([e.intercept_ for e in estimators])
    np.savez(target / "classifier.npz", weights=clf.weights, bias=clf.bias)
    probe = labelled.title.iloc[:12].tolist()
    np.testing.assert_allclose(clf.model.predict_proba(r.embedder.encode(probe)), clf.predict_proba(probe), atol=1e-5)
    manifest = dict(version=target.name, articles=len(articles), labelled=len(labelled),
                    last_date=str(articles.date.max())[:10], labels=list(clf.labels.classes_),
                    index=vector_key(r._docs, EMBED_MODEL), search=SEARCH, C=CLASSIFIER_C, second=SECOND_AT,
                    files={p.relative_to(target).as_posix(): file_hash(p) for p in target.rglob("*") if p.is_file()})
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8")
    print(target, len(articles), len(labelled))


def inspect_bundle(path):
    path = Path(path)
    info = json.loads((path / "manifest.json").read_text(encoding="utf8"))
    expected = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() and p.name != "manifest.json"}
    if set(info["files"]) != expected or not {"news.duckdb", "classifier.npz", "vectors.npy"} <= expected:
        raise ValueError("版本檔案不完整")
    for name, digest in info["files"].items():
        if file_hash(path / name) != digest:
            raise ValueError(f"版本校驗失敗：{name}")
    if set(info["search"]) != set(SEARCH) or info["second"] != SECOND_AT:
        raise ValueError("參數版本不相容")
    return info


def load_bundle(path):
    path = Path(path)
    info = inspect_bundle(path)
    articles = load_articles(path / "news.duckdb")
    vectors = np.load(path / "vectors.npy", allow_pickle=False)
    validate(articles, vectors)
    r = Retriever(articles, vectors)
    if vector_key(r._docs, path / "bge") != info["index"]:
        raise ValueError("向量與文章或 BGE 版本不一致")
    for key, value in info["search"].items():
        setattr(r, key, value)
    r.embedder = Embedder(model_dir=path / "bge")
    clf = DeskClassifier(r.embedder)
    clf.labels.fit([[]])
    with np.load(path / "classifier.npz", allow_pickle=False) as data:
        clf.weights, clf.bias = data["weights"], data["bias"]
    if list(clf.labels.classes_) != info["labels"] or clf.weights.shape != (8, 512) or clf.bias.shape != (8,):
        raise ValueError("分類模型不相容")
    return r, clf


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", help="本機版本名稱，例 v1")
    args = parser.parse_args()
    if not args.version.replace("-", "").replace("_", "").isalnum():
        parser.error("版本名稱僅接受字母、數字、底線與連字號")
    build(RUNTIME / "releases" / args.version)
