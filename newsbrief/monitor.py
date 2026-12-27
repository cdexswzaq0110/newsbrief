"""值班監控：替系統做健康檢查。出事通知一次，恢復再通知一次，中間不重複吵人。

檢查分四層，越前面越早發現問題：
  資料  公告有沒有進來、進來的內容對不對
  使用  記者貼的稿子、系統給的答案，和前幾週比有沒有變
  品質  記者覆核後，出錯的比例有沒有超過考試時的水準
  服務  查一次要等多久
每一項都要說得出「為什麼重要、先看哪裡」，說不出來的就不設警報。資料太少時亮灰燈，不硬猜。

執行：python -m newsbrief.monitor             印出現況。有紅燈時結束碼是 1，排程會顯示失敗
     python -m newsbrief.monitor --notify    狀態改變時，另外送訊息到 NEWS_ALERT_WEBHOOK
"""
import argparse
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Callable

import httpx
import numpy as np
from scipy.stats import binom, chi2

from .config import EXAM_ERROR, EXAM_FALSE_SUPPORT
from .judge import SUPPORTED, VERDICTS
from .ledger import Ledger
from .sources import SITES

GREEN, YELLOW, RED, GREY = "綠", "黃", "紅", "灰"          # 灰：資料還不夠，不判斷
RECENT, BASE = timedelta(days=7), timedelta(days=28)        # 最近 7 天，和再往前的 28 天比
QUIET_HOURS = (3, 24)                                       # 每小時收一次，連續三次讀不到亮黃燈，一整天亮紅燈
SLOW_SECONDS = (10, 20)                                     # 95% 的查證要在幾秒內完成
ENOUGH = 50                                                 # 少於 50 句不比較，幾句話的差別多半是運氣
SURE, UNSURE = 0.001, 0.01                                  # 純屬巧合的機率低於這兩條線，才亮紅燈、黃燈
GARBLED = re.compile("[\ufffd\x80-\x9f]")                   # 編碼弄錯時才會出現的字元


# ── 兩個統計工具 ─────────────────────────────────────────

def drift(before, after):
    """兩批資料的分布差多少，以及純屬巧合的機率。

    PSI 是 0 代表一模一樣，習慣上超過 0.1 要留意。但樣本少的時候，光靠運氣也會差很多，
    所以再用卡方分布算一次機率。差得夠多、又不像巧合，兩個條件都成立才算變了。
    """
    kinds = sorted({*before, *after})
    old, new = (np.array([rows.count(k) for k in kinds]) + 0.5 for rows in (before, after))    # 加 0.5，避免除以 0
    p, q = old / old.sum(), new / new.sum()
    psi = float(((q - p) * np.log(q / p)).sum())
    return psi, float(chi2.sf(psi / (1 / old.sum() + 1 / new.sum()), max(len(kinds) - 1, 1)))


def luck(bad, total, usual):
    """如果模型還是考試時的水準，會剛好錯這麼多、甚至更多的機率。機率很小，就不能再說是運氣不好。"""
    return float(binom.sf(bad - 1, total, usual))


# ── 九項檢查。每一項都回傳（燈號, 一句話）──────────────────

def spaced(name):
    """英文名稱後面接中文時空一格。"""
    return name + " " if name.isascii() else name


def silent_source(s):
    good = {}
    for r in s.runs:
        if r["site"].split()[0] in SITES:                   # 已經不收的網站不算
            good.setdefault(r["site"], None)
            if r["failed"] < r["pages"]:                    # 至少讀到一頁就算有通
                good[r["site"]] = r["created"]
    if not good:
        return GREY, "還沒有收過公告"
    hours = {site: (s.now - (at or s.runs[0]["created"])).total_seconds() / 3600 for site, at in good.items()}
    quiet = [site for site, h in hours.items() if h > QUIET_HOURS[0]]
    if not quiet:
        return GREEN, f"{len(good)} 個來源都讀得到"
    who = dict.fromkeys(spaced(SITES[x.split()[0]].publisher) + ("的新公告清單" if " " in x else "的公告") for x in quiet)
    worst = max(hours[x] for x in quiet)
    return RED if worst > QUIET_HOURS[1] else YELLOW, f"{'、'.join(who)}已經 {worst:.0f} 小時讀不到"


def shrunk_page(s):
    hit = [p for p in s.pages if p["before"] and len(p["body"]) < p["before"] / 2]
    if not hit:
        return GREEN, "改版後的公告篇幅正常"
    return RED, f"{spaced(hit[0]['publisher'])}有 {len(hit)} 份公告的新版少了一半以上"


def odd_date(s):
    hit = [p for p in s.pages if p["published"] > (p["first_seen"] + timedelta(days=1)).date()]
    if not hit:
        return GREEN, "發布日都合理"
    return RED, f"{spaced(hit[0]['publisher'])}有 {len(hit)} 份公告的發布日在未來"


def broken_text(s):
    if not s.pages:
        return GREY, "最近沒有新公告"
    found = []
    garbled = [p for p in s.pages if GARBLED.search(p["body"])]
    if garbled:
        found.append((RED, f"{spaced(garbled[0]['publisher'])}有 {len(garbled)} 份公告出現亂碼"))
    short = [p for p in s.pages if len(p["body"]) < 100]
    if short:
        found.append((YELLOW, f"{spaced(short[0]['publisher'])}有 {len(short)} 份公告只抓到不到 100 個字"))
    lines, total = defaultdict(set), Counter(p["publisher"] for p in s.pages)
    for p in s.pages:                                        # 同一句話出現在很多份公告，多半是廣告或選單
        for line in p["body"].split("\n"):
            if len(line) > 20 and not line.startswith("# "):
                lines[p["publisher"], line].add(p["url"])
    (publisher, line), urls = max(lines.items(), key=lambda x: len(x[1]), default=(("", ""), ()))
    if len(urls) >= 5 and len(urls) > total[publisher] / 10:
        found.append((YELLOW, f"{spaced(publisher)}有 {len(urls)} 份公告混進同一句「{line[:16]}…」"))
    if not found:
        return GREEN, f"最近 {len(s.pages)} 份公告的內文都正常"
    return RED if garbled else YELLOW, "；".join(text for _, text in found)


def split_by_time(s, value):
    """最近 7 天，和再往前 28 天。"""
    edge = s.now - RECENT
    return ([value(r) for r in s.answers if r["created"] < edge], [value(r) for r in s.answers if r["created"] >= edge])


def new_kind_of_claim(s):
    before, after = split_by_time(s, lambda r: len(r["claim"]))
    if min(len(before), len(after)) < ENOUGH:
        return GREY, f"查證句數還不到 {ENOUGH} 句，先不比較"
    edges = np.quantile(before, [.25, .5, .75])              # 用以前的稿子切成四等份，看最近的落在哪幾份
    psi, chance = drift(np.digitize(before, edges).tolist(), np.digitize(after, edges).tolist())
    text = f"每句長度中位數 {np.median(after):.0f} 字，前幾週 {np.median(before):.0f} 字"
    return (YELLOW if psi > .1 and chance < UNSURE else GREEN), text


def new_mix_of_answers(s):
    before, after = split_by_time(s, lambda r: r["verdict"])
    if min(len(before), len(after)) < ENOUGH:
        return GREY, f"查證句數還不到 {ENOUGH} 句，先不比較"
    psi, chance = drift(before, after)
    share = {v: (before.count(v) / len(before), after.count(v) / len(after)) for v in VERDICTS}
    kind, (old, new) = max(share.items(), key=lambda x: abs(x[1][1] - x[1][0]))
    return (YELLOW if psi > .1 and chance < UNSURE else GREEN), f"「{kind}」占 {new:.0%}，前幾週 {old:.0%}"


def error_light(bad, total, usual, name):
    if total < 20:
        return GREY, "記者覆核的還不到 20 句，先不判斷"
    chance = luck(bad, total, usual)
    return (RED if chance < SURE else YELLOW if chance < UNSURE else GREEN), f"{total} 句裡{name} {bad} 句（{bad / total:.0%}），考試時是 {usual:.0%}"


def false_support(s):
    rows = [r for r in s.answers if r["created"] >= s.now - RECENT and r["decision"] and r["decision"] != SUPPORTED]
    return error_light(sum(r["verdict"] == SUPPORTED for r in rows), len(rows), EXAM_FALSE_SUPPORT, "說錯「有根據」")


def disagreement(s):
    rows = [r for r in s.answers if r["created"] >= s.now - RECENT and r["decision"]]
    return error_light(sum(r["verdict"] != r["decision"] for r in rows), len(rows), EXAM_ERROR, "記者不同意")


def slow(s):
    """看最近 50 次，不看最近一天：人少的日子一天查不到 20 次，會一直無法判斷。"""
    took = {r["check_id"]: r["seconds"] for r in s.answers if r["created"] >= s.now - RECENT}
    latest = list(took.values())[-50:]
    if len(latest) < 20:
        return GREY, "最近 7 天查證不到 20 次，先不判斷"
    p95 = float(np.percentile(latest, 95))
    return (RED if p95 > SLOW_SECONDS[1] else YELLOW if p95 > SLOW_SECONDS[0] else GREEN), f"95% 的查證在 {p95:.1f} 秒內完成"


@dataclass(frozen=True)
class Check:
    name: str
    test: Callable
    harm: str        # 不處理會怎樣，給主管看
    look: str        # 先看哪裡，給工程師看


CHECKS = (
    Check("來源斷線", silent_source, "剛發布的公告進不來，系統會把真消息說成證據不足", "手動跑 python -m newsbrief.sources 看錯誤訊息，確認對方有沒有換網址或擋程式"),
    Check("網站改版", shrunk_page, "只抓到半篇公告，該有的證據不見了", "打開原文對照，修正 sources.SITES 的內文選擇器，再重新收一次"),
    Check("日期不合理", odd_date, "查證只看指定日期以前的公告，日期錯了就會漏掉整份證據", "檢查 sources.published_on 讀的是哪個欄位"),
    Check("內文異常", broken_text, "雜訊會被當成證據，或是該找到的段落找不到", "打開原文對照，補 sources.NOISE 或內文選擇器"),
    Check("稿件變了", new_kind_of_claim, "記者開始查和以前不同的東西，考試成績不一定還準", "抽 20 句最近的稿子看看，必要時補進考卷"),
    Check("答案比例變了", new_mix_of_answers, "可能是新聞題材變了，也可能是資料或模型出問題", "先看前四項資料檢查，都正常再抽錯題"),
    Check("錯誤支持變多", false_support, "系統替錯的說法背書，這是最不能發生的錯", "列出這幾題的原文，找共同原因；必要時切回上一版"),
    Check("記者常不同意", disagreement, "記者不再信任結果，之後就不會用了", "看是哪一種判定錯最多，把這些題目加進教材"),
    Check("查證變慢", slow, "趕稿時等不及，記者會直接放棄", "看是同時使用的人變多，還是單次就變慢"),
)


# ── 檢查、記錄、通知 ─────────────────────────────────────

def load(ledger, now=None):
    """一次讀完檢查要用的紀錄。後面都是純計算，所以也能餵模擬資料，替監控器考試。"""
    now = now or datetime.now(timezone.utc)
    return SimpleNamespace(now=now, **ledger.history(now, RECENT, BASE))


def inspect(s):
    out = []
    for check in CHECKS:
        level, message = check.test(s)
        out.append(dict(name=check.name, level=level, message=message, harm=check.harm, look=check.look))
    return out


def notify(text):
    """送到 Slack 或 Google Chat 的 webhook。沒有設定就只印在畫面上。

    訊息只有數字和網站名稱，不含記者查的句子，因為稿件還沒刊登。
    """
    print(text)
    if url := os.getenv("NEWS_ALERT_WEBHOOK"):
        httpx.post(url, json={"text": text}, timeout=10).raise_for_status()


def settle(ledger, results, now=None, send=notify):
    """亮燈、燈色改變、恢復正常，各通知一次。先送出再記錄，所以送失敗時下一輪會重送。"""
    now, burning = now or datetime.now(timezone.utc), {a["name"]: a for a in ledger.alerts()}
    for r in results:
        old, bad = burning.get(r["name"]), r["level"] in (YELLOW, RED)
        if bad and (not old or old["level"] != r["level"]):
            send(f"【{r['level']}燈】{r['name']}：{r['message']}。\n影響：{r['harm']}。\n先看：{r['look']}。")
            ledger.open_alert(r["name"], r["level"], r["message"], now)
        elif r["level"] == GREEN and old:
            send(f"【恢復】{r['name']}：{r['message']}。前後 {(now - old['opened']).total_seconds() / 3600:.0f} 小時。")
        else:
            continue
        if old:
            ledger.close_alert(old["id"], now)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notify", action="store_true", help="狀態改變時送出通知，並記進紀錄本")
    args = p.parse_args()
    book = Ledger()
    rows = inspect(load(book))
    for row in rows:
        print(f"{row['level']}　{row['name']}　{row['message']}")
        if row["level"] in (YELLOW, RED):
            print(f"　　影響：{row['harm']}\n　　先看：{row['look']}")
    if args.notify:
        settle(book, rows)
    raise SystemExit(any(r["level"] == RED for r in rows))
