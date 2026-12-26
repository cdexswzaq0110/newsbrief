"""逐關檢查自己寫的 my_news.py。只需要 Python 3.12，不下載模型。"""
import json
import math
import runpy
import sys
import traceback
from pathlib import Path
from random import Random

from lab.replay import CARDS, ROOT

WORK = ROOT / "my_news.py"
DATA = ROOT / "results" / "rankings-v1.jsonl"


def missions():
    # 固定亂數種子，換掉題目裡的詞，仍能重現同一個失敗案例。
    token = str(Random(42).randrange(1000, 9999))
    yield "title", '把 "Anthropic 封鎖訓練模型" 存到 title，再試著 print(title)', [
        (None, "Anthropic 封鎖訓練模型")]
    yield "contains", "contains(title, word) 回傳有無這段字，忽略英文大小寫，空關鍵字回傳 False", [
        (("GPT-5.6 退役", "gpt"), True), (("球員退役", "GPT"), False),
        (("沙崙動土", "動土"), True), ((token, token), True), (("模型", ""), False)]
    yield "find", "find(titles, word) 保留所有符合的標題，照原順序", [
        ((["球員退役", "GPT 退役", "gpt 新版"], "GPT"), ["GPT 退役", "gpt 新版"]),
        (([], "GPT"), []), ((["球員退役"], "GPT"), []), ((["A", token], token), [token])]
    rows = [{"day": d, "title": title, "url": link} for d, title, _, link in CARDS]
    yield "sources", "sources(rows, word, day) 回傳當時可看的網址，去重、保留原順序", [
        ((rows, "anthropic", "2026-12-17"), []),
        ((rows, "anthropic", "2026-12-18"), [rows[0]["url"]]),
        ((rows, "Anthropic", "2026-12-21"), [rows[0]["url"], rows[1]["url"]]),
        ((rows, "OpenAI", "2026-12-23"), [rows[2]["url"]]),
        (([{"title": token, "day": "2027-01-01", "url": "a"}], token, "2027-01-02"), ["a"])]
    yield "recall", "recall(ranked, gold, k) 前 k 筆找回多少正解？沒有正解時回傳 None", [
        (([3, 3, 7], [3, 7], 2), 0.5), (([9, 2], [2], 1), 0.0),
        (([2, 1], [2, 1, 3], 10), 2/3), (([], [3], 10), 0.0), (([1], [], 1), None)]
    yield "mean_recall", "mean_recall(rows, column) 平均每題的 Recall@10，column 為 2 或 3", [
        (([[7, [1, 2], [1], [1, 2]], [8, [3], [4], [3]]], 2), 0.25),
        (([[7, [1, 2], [1], [1, 2]], [8, [3], [4], [3]]], 3), 1.0)]
    yield "mix", "mix(lex, dense, age) 把兩個名次和相隔天數換成 v1 的分數", [
        ((1, 1, 0), 1.5 / 61), ((1, 3, 365), (0.6/61 + 0.4/63)*(1+0.5/math.e)),
        ((8, 1, 730), (0.6/68 + 0.4/61)*(1+0.5/math.e**2))]
    yield "choose", "choose(scores) 給類別與機率字典，回傳第一名，第二名達 0.30 才一併回傳", [
        (({"甲": 0.3, "乙": 0.9, "丙": 0.2},), ["乙", "甲"]),
        (({"甲": 0.29, "乙": 0.4},), ["乙"]), (({"甲": 0.2},), ["甲"]),
        (({"丙": 0.7, "甲": 0.8, "乙": 0.9},), ["乙", "甲"])]


def check(work):
    for n, (name, tip, cases) in enumerate(missions(), 1):
        print(f"第 {n} 關　{tip}")
        if name not in work:
            print(f"在 my_news.py 加上 {name}，存檔後再跑 python -m lab.check")
            return False
        for args, expected in cases:
            value = work[name] if args is None else work[name](*args)
            if type(expected) is float:
                ok = type(value) in (int, float) and math.isclose(value, expected)
            else:
                ok = type(value) is type(expected) and value == expected
            if not ok:
                print(f"輸入 {args!r}　預期 {expected!r}　收到 {value!r}")
                if value is None:
                    print("檢查 return 和縮排。print 只把字送到螢幕。")
                return False
        if name == "mean_recall":
            rows = [json.loads(line) for line in DATA.read_text(encoding="utf8").splitlines()]
            report = json.loads((DATA.parent / "gate-v1.json").read_text(encoding="utf8"))["metrics"]
            for column, key in [(2, "bm25_recall10"), (3, "recency_recall10")]:
                score = work[name](rows, column)
                print(f"{len(rows)} 題 {key} 你的答案 {score}，報告 {report[key]}")
                if len(rows) != report["queries"] or round(score, 6) != report[key]:
                    print("別先四捨五入。確認每一題都取前十名。")
                    return False
        print("通過")
    print("下一步　把日期改到公告前一天，解釋為何清單變空，再挑戰手冊的實作面試。")
    return True


def main():
    if not WORK.exists():
        print("請在 lab 資料夾旁新增空白 my_news.py，先做第 1 關。")
        return False
    try:
        return check(runpy.run_path(str(WORK)))
    except SyntaxError as exc:
        print(f"第 {exc.lineno} 行　{exc.text or ''}", f"請檢查半形符號、引號和縮排。原訊息 {exc.msg}")
    except Exception as exc:
        frames = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename) == WORK]
        if frames:
            print(f"第 {frames[-1].lineno} 行　{frames[-1].line}")
        tips = {NameError: "名稱拼對了嗎？使用前有先定義嗎？", TypeError: "檢查傳入的值和回傳型別。",
                KeyError: "檢查字典的欄位名稱。", IndexError: "清單第一個位置是 0，空清單沒有第一筆。"}
        print(type(exc).__name__, exc, tips.get(type(exc), "先看上面的錯誤訊息。"))
    return False


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
