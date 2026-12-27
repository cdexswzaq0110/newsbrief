"""給總經理看的一頁：系統還好嗎、有沒有人用、有沒有幫上忙、要不要處理什麼。

設計原則：
1. 最上面一句話講完結論，不用懂技術名詞。
2. 只放四個數字，每一個都回答一個會影響決定的問題。
3. 出事時先寫影響，技術細節收在最下面給工程師看。
4. 沒量到的就寫還沒量到，不拿別的數字代替。
"""
from collections import Counter
from datetime import timedelta, timezone

from .facts import NAME, PLAIN, names
from .judge import UNKNOWN
from .monitor import BASE, GREEN, GREY, RED, YELLOW, inspect, load

TAIPEI = timezone(timedelta(hours=8))
SIMULATED = "（模擬）"       # 模擬資料的模型名稱都帶這三個字，畫面就一定會標示，不會被當成真實成果
FIELDS = ("claims", "reviewed", "agreed", "caught", "false_support")


# 「亂背書」這個數字單獨看，不知道算多還是少，所以旁邊直接寫出和上線前考試比起來怎樣
ENDORSED = {GREEN: "比例和上線前考試差不多", YELLOW: "比例比上線前考試高，要留意", RED: "比例比上線前考試高很多，要處理", GREY: "看過的還太少，先不比較"}


def never_covered(rows, documents, top=3, often=5):
    """記者一直在問、收錄的公告卻從來沒提過的名稱。這份清單就是下一個該增加的來源。"""
    known = PLAIN | names("\n".join(d["title"] + "\n" + d["body"] for d in documents))
    asked = Counter()
    for r in rows:
        if r["verdict"] == UNKNOWN:
            asked.update({w for w in NAME.findall(r["claim"]) if len(w) > 1 and w.replace("-", "").lower() not in known})
    return [dict(name=name, claims=n) for name, n in asked.most_common(top) if n >= often]


def total(rows):
    return {k: int(sum(r[k] for r in rows)) for k in FIELDS}


def by_week(rows):
    """把每天加總成每週，從週一算起。"""
    weeks = {}
    for r in rows:
        weeks.setdefault(r["day"] - timedelta(days=r["day"].weekday()), []).append(r)
    return [dict(week=str(monday)) | total(days) for monday, days in weeks.items()]


def summary(ledger, now=None):
    s = load(ledger, now)
    checks, today = inspect(s), s.now.astimezone(TAIPEI).date()
    days = ledger.daily(today - timedelta(days=today.weekday() + 49))                # 本週，加上往前七週
    this = total([r for r in days if r["day"] > today - timedelta(days=7)])
    last = total([r for r in days if today - timedelta(days=14) < r["day"] <= today - timedelta(days=7)])

    trouble = sorted((c for c in checks if c["level"] in (RED, YELLOW)), key=lambda c: c["level"] != RED)
    since = {a["name"]: a["opened"] for a in ledger.alerts()}
    if trouble and trouble[0]["level"] == RED:
        headline = f"有 {len(trouble)} 件事要處理。最急的是：{trouble[0]['message']}。"
    elif trouble:
        headline = f"可以正常使用，有 {len(trouble)} 件事要留意。"
    elif this["claims"]:
        headline = f"一切正常。最近 7 天查了 {this['claims']} 句，刊登前找出 {this['caught']} 個錯。"
    else:
        headline = "系統正常，最近 7 天還沒有人使用。"
    change = this["claims"] / last["claims"] - 1 if last["claims"] >= 20 else None
    compare = "前 7 天的資料還不夠比較" if change is None else f"比前 7 天{'多' if change >= 0 else '少'} {abs(change):.0%}"
    seen, level = this["reviewed"], {c["name"]: c["level"] for c in checks}
    return dict(
        updated=s.now.isoformat(timespec="minutes"), light=trouble[0]["level"] if trouble else GREEN, headline=headline,
        simulated=any(SIMULATED in r["model"] for r in s.answers),
        numbers=[
            dict(ask="有人用嗎？", value=this["claims"], unit="句", note=f"最近 7 天查證的句子，{compare}"),
            dict(ask="有幫上忙嗎？", value=this["caught"], unit="個錯", note="刊登前找到和官方原文相反的說法，記者也確認了"),
            dict(ask="記者信得過嗎？", value=round(this["agreed"] / seen * 100) if seen else None, unit="% 同意", note=f"記者親自看過 {seen} 句，{this['agreed']} 句同意系統"),
            dict(ask="有沒有亂背書？", value=this["false_support"] if seen else None, unit="句", note="系統說有根據，記者看過卻不是。" + ENDORSED[level["錯誤支持變多"]]),
        ],
        weeks=by_week(days),
        todo=[dict(level=c["level"], what=c["message"], harm=c["harm"], since=since[c["name"]].isoformat() if c["name"] in since else None) for c in trouble[:3]],
        wanted=never_covered([r for r in s.answers if r["created"] > s.now - BASE], ledger.documents()), checks=checks)
