"""分類評估：用 2021 年以前的標題訓練，預測 2021 年以後的標題。

執行：python -m evaluation.eval_classify
"""
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

from newsbrief.classify import DeskClassifier
from newsbrief.config import RESULTS, TEST_FROM
from newsbrief.retrieve import Embedder, load_articles, tokenize


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("輸出目錄", RESULTS)
    a = load_articles()
    a = a[a["desks"].map(len) > 0]
    is_test = (a["date"] >= TEST_FROM).to_numpy()
    train, test = a[~is_test], a[is_test]

    clf = DeskClassifier(Embedder()).fit(train["title"], train["desks"])
    y = clf.labels.transform(test["desks"])
    y_train = clf.labels.transform(train["desks"])

    tfidf = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
    base = OneVsRestClassifier(LogisticRegression(C=10, class_weight="balanced", max_iter=2000))
    p_tfidf = base.fit(tfidf.fit_transform(train["title"]), y_train).predict_proba(tfidf.transform(test["title"]))
    p_vector = clf.predict_proba(test["title"])
    p_major = np.tile(y_train.mean(0), (len(test), 1))

    def score(p):
        order = np.argsort(-p, axis=1)
        hit = np.take_along_axis(y, order, axis=1)
        return {"第一名命中率": round(float(hit[:, 0].mean()), 4),
                "前兩名命中率": round(float(hit[:, :2].max(1).mean()), 4),
                "macro-F1": round(float(f1_score(y, p >= 0.5, average="macro", zero_division=0)), 4)}

    report = {"題數": {"train": len(train), "test": len(test)},
              "永遠猜最多的類別": score(p_major), "TF-IDF + 邏輯迴歸": score(p_tfidf), "句向量 + 邏輯迴歸": score(p_vector),
              "句向量各類 F1": dict(zip(clf.labels.classes_, f1_score(y, p_vector >= 0.5, average=None, zero_division=0).round(3).tolist())),
              "test 各類篇數": dict(zip(clf.labels.classes_, y.sum(0).tolist()))}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (RESULTS / "classify.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
