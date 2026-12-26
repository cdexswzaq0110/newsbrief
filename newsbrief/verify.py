"""步驟 5：逐句查核。每一句都要能在舊報導裡找到根據，否則刪掉。

出處由系統回填，不採用 LLM 自己標的編號：小模型常常漏標或標錯。

三道關卡，由便宜到貴：
1. 規則：句子裡的每個數字都要出現在出處（broken_rule，新規則加在這裡）。
2. 字面涵蓋率：句子的用字有多少比例出現在出處。
3. 語意相似度：句子和出處的向量相似度。
"""
import re
from dataclasses import dataclass

from .retrieve import tokenize
from .config import VERIFY_COVERAGE, VERIFY_SIMILARITY

DIGIT = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"〇": 0, "兩": 2}
UNIT = {"十": 10, "百": 100, "千": 1000}
BIG = {"萬": 10**4, "億": 10**8, "兆": 10**12}
MEASURE = "人名死傷歲年月日時點分秒天週個次架艘輛元度級成倍屆米公國家票席宗例起枚間所座位噸"

ARABIC = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([萬億兆]*)")
NUMERAL = "〇零一二兩三四五六七八九十百千萬億"
CHINESE = re.compile(rf"(?<![第數幾{NUMERAL}])([{NUMERAL}]+)(?=[{MEASURE}])")
CHINESE_ANY = re.compile(rf"[{NUMERAL}]+")
RELATIVE_TIME = re.compile("今天|今日|今晨|今早|今晚|昨天|昨日|昨晚|明天|上週|本週|下週|上月|本月|今年|去年|日前|目前|週[一二三四五六日]")


def chinese_to_int(s):
    total = section = digit = last = 0
    if not set(s) & (UNIT.keys() | BIG.keys()):      # 二〇二一 → 2021
        return int("".join(str(DIGIT[c]) for c in s))
    for c in s:
        if c in DIGIT:
            digit = DIGIT[c]
        elif c in UNIT:
            section += (digit or 1) * UNIT[c]
            digit = 0
        else:
            part = section + digit
            if BIG[c] > last:                        # 三萬億：前面全部一起放大
                total = (total + part or 1) * BIG[c]
            else:                                    # 一億二千萬：只放大「二千」這段
                total += part * BIG[c]
            last, section, digit = BIG[c], 0, 0
    return total + section + digit


def numbers(text, loose=False):
    """抽出所有數字並統一寫法：八人 = 8 人、1.2萬 = 12000。

    查句子時只看後面有單位的國字數字；查出處時放寬（loose），任何國字數字都算，避免誤刪。
    """
    found = set()
    for value, big in ARABIC.findall(text):
        x = float(value.replace(",", ""))
        for b in big:
            x *= BIG[b]
        found.add(round(x, 4))
    for s in (CHINESE_ANY if loose else CHINESE).findall(text):
        if not loose and s in ("一", "萬", "億", "千", "百"):  # 「一名男子」的一不是需要查核的數字
            continue
        found.add(float(chinese_to_int(s)))
    return found


def coverage(claim, source):
    c = set(tokenize(claim))
    return len(c & set(tokenize(source))) / len(c) if c else 0.0


def broken_rule(claim, source):
    """違反哪一條硬規則？沒有就回傳空字串。查核器和評估程式共用這個函式。"""
    missing = numbers(claim) - numbers(source, loose=True)
    if missing:
        return "出處沒有這個數字：" + "、".join(f"{x:g}" for x in sorted(missing))
    return ""


@dataclass
class Verdict:
    ok: bool
    reason: str
    coverage: float
    similarity: float


class Verifier:
    # 由 evaluation/eval_verify.py 在 2021 年以前的資料上選出
    MIN_COVERAGE = VERIFY_COVERAGE
    MIN_SIMILARITY = VERIFY_SIMILARITY

    def __init__(self, embedder):
        self.embedder = embedder

    def check_many(self, pairs):
        """pairs = [(句子, 出處), ...]"""
        if not pairs:
            return []
        claims, sources = zip(*pairs)
        v = self.embedder.encode(list(claims) + list(sources))
        similarity = (v[:len(pairs)] * v[len(pairs):]).sum(1)
        return [self._decide(c, s, float(x)) for (c, s), x in zip(pairs, similarity)]

    def attribute(self, claims, sources):
        """替每一句找最相符的出處，再對它查核。回傳 [(出處位置, Verdict)]。"""
        if not claims or not sources:
            return []
        v = self.embedder.encode(list(claims) + list(sources))
        similarity = v[:len(claims)] @ v[len(claims):].T
        out = []
        for claim, row in zip(claims, similarity):
            best = max(range(len(sources)), key=lambda j: row[j] + coverage(claim, sources[j]))
            out.append((best, self._decide(claim, sources[best], float(row[best]))))
        return out

    def _decide(self, claim, source, similarity):
        cov = coverage(claim, source)
        reason = broken_rule(claim, source)
        if reason:
            pass
        elif cov < self.MIN_COVERAGE:
            reason = "用字和出處差太多"
        elif similarity < self.MIN_SIMILARITY:
            reason = "語意和出處不符"
        else:
            return Verdict(True, "", cov, similarity)
        return Verdict(False, reason, cov, similarity)
