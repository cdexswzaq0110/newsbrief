"""用規則檢查主張裡的數字和主角，原文裡到底有沒有。

語言模型對這兩件事常常看走眼：30 天和 14 天在它眼中很像，GPT-5.5 和 GPT-5.6 也很像。
比對之前，先把中英文的寫法統一：「十二月二十三日」「December 23」是同一天；「五十萬」「500,000」是同一個數。
"""
import re
from datetime import date, timedelta

from .verify import numbers

MONTH = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
MONTH |= {m[:3]: i for m, i in MONTH.items()} | {"sept": 9}
WORD = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())} | {"twenty": 20, "thirty": 30, "half": 0.5}
SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}

_month = re.compile(rf"\b({'|'.join(sorted(MONTH, key=len, reverse=True))})\.?\s+(\d{{1,2}})\b(?!\d)", re.I)
_alone = re.compile(r"\b(January|February|April|June|July|August|September|October|November|December)\b|(?<=\b[Ii]n )(March|May)\b")
_scale = re.compile(rf"(\d[\d,]*(?:\.\d+)?|\b(?:{'|'.join(WORD)}))[\s-]*({'|'.join(SCALE)})\b", re.I)
_word = re.compile(rf"\b({'|'.join(WORD)})(?=[\s-](?:day|week|month|year|hour|minute|second|time|core|key|new|model|stage|of the)s?\b)", re.I)


def digits(text):
    """只改寫數字與日期的寫法，其他字不動。"""
    text = _month.sub(lambda m: f"{MONTH[m[1].lower()]}月{m[2]}日", text)
    text = _alone.sub(lambda m: f"{MONTH[(m[1] or m[2]).lower()]}月", text)      # In June → In 6月
    value = lambda s: WORD[s.lower()] if s.lower() in WORD else float(s.replace(",", ""))
    text = _scale.sub(lambda m: f"{value(m[1]) * SCALE[m[2].lower()]:.0f}", text)
    text = _word.sub(lambda m: f"{WORD[m[1].lower()]:g}", text)
    text = re.sub(r"([一二三四五六七八九])成(?=[的以多左]|$|[，。])", lambda m: f"{'一二三四五六七八九'.index(m[1]) + 1}0%", text)
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


NAME = re.compile(r"[A-Za-z]+(?:-?\d+(?:\.\d+)?)?")
PLAIN = {"ai", "api", "app", "token", "tokens", "web", "deepmind"}      # 太常見，或是同一家公司的另一個名字
BOTH = re.compile(r"(?:^|(?<=[，。；\s]))這?兩(?=[家者方國校])")      # 句首的「兩家公司」是在指誰，不是要查的數字
SAID_ON = re.compile(r"(\d{1,2})月(\d{1,2})日(?=[^，。]{0,4}(?:宣布|公布|發布|發表|公告|表示|指出|推出|說明|公開))")


def missing_numbers(claim, source, published=None):
    """主張裡有、原文裡沒有的數字。型號（GPT-5.6）也算，寫錯型號就是寫錯對象。

    「12 月 10 日宣布」說的是發布日，內文通常不會再寫一次，所以拿公告的發布日來對。
    """
    claim = re.sub(r"\s+(?=[月日年])|(?<=[月年])\s+", "", BOTH.sub("", digits(claim)))
    if published:
        claim = SAID_ON.sub(lambda m: "" if (int(m[1]), int(m[2])) == (published.month, published.day) else m[0], claim)
    return sorted(numbers(claim) - numbers(digits(source), loose=True))


DATE = re.compile(r"(?:(20\d\d)年)?(\d{1,2})月(\d{1,2})日")


def mentioned_date(claim, newest):
    """這句話說的是哪一天？沒寫日期，就當成在說最新的狀況；沒寫年份，就用最近的那一年。"""
    found = DATE.search(re.sub(r"\s+(?=[年月日])|(?<=[年月])\s+", "", digits(claim)))
    if not found:
        return newest
    year, month, day = int(found[1] or newest.year), int(found[2]), int(found[3])
    try:
        said = date(year, month, day)
        return said if found[1] or said <= newest + timedelta(31) else date(year - 1, month, day)
    except ValueError:                                                    # 2 月 30 日這種不存在的日期
        return newest


def names(text):
    """英文的名稱與型號。GPT-5.6 和 GPT5.6 算同一個。"""
    return {w.replace("-", "").lower() for w in NAME.findall(re.sub("[‑–]", "-", text)) if len(w) > 1}


def missing_names(claim, source):
    """主張的主角，原文有沒有提到？沒提到 GPT-7 的公告，不能拿來支持或反對 GPT-7 的消息。"""
    there = names(source)
    there |= {re.sub(r"\d.*", "", w) for w in there}                      # 原文寫 GPT-5.6，主張只寫 GPT 也算有提到
    return sorted(names(claim) - PLAIN - there)
