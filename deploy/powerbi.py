"""產生 Power BI 專案（PBIP）：總經理看的一頁，數字和網頁版總覽來自同一個 SQL view。

PBIP 是純文字格式，能放進 Git，每次改了哪個數字、哪張圖都看得到，也能請同事審查。
預設內嵌一份模擬資料，打開後按「重新整理」就看得到。把參數「資料庫主機」填好，就改讀真的 PostgreSQL。

執行：python -m evaluation.simulate_desk demo     先產生模擬資料
     python -m deploy.powerbi                     產生 deploy/powerbi/NewsBrief.pbip
"""
import argparse
import json
from datetime import date
from pathlib import Path

from newsbrief.config import RUNTIME
from newsbrief.dashboard import FIELDS
from newsbrief.ledger import Ledger

HERE = Path(__file__).with_name("powerbi")
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/"
INK, SOFT, MAIN = "#192F39", "#516674", "#075F54"


# ── 語意模型：資料從哪來、指標怎麼算 ───────────────────────

WEEK = "CALCULATE(SUM('每日'[{0}]), '每日'[day] > __end - 7, '每日'[day] <= __end)"
LAST_DAY = "VAR __end = CALCULATE(MAX('每日'[day]), ALL('每日'))\nRETURN "
MEASURES = {                                    # 名稱: (算法, 顯示格式)
    "查證句數": ("SUM('每日'[claims])", "#,0"),
    "最近7天句數": (LAST_DAY + WEEK.format("claims"), "#,0"),
    "前7天句數": (LAST_DAY + "CALCULATE(SUM('每日'[claims]), '每日'[day] > __end - 14, '每日'[day] <= __end - 7)", "#,0"),
    "擋下的錯": (LAST_DAY + WEEK.format("caught") + " + 0", "#,0"),
    "看過的句數": (LAST_DAY + WEEK.format("reviewed"), "#,0"),
    "記者同意率": (LAST_DAY + f"DIVIDE({WEEK.format('agreed')}, [看過的句數])", "0%"),
    "亂背書": (LAST_DAY + WEEK.format("false_support") + " + 0", "#,0"),
    "使用說明": ("""VAR __change = DIVIDE([最近7天句數] - [前7天句數], [前7天句數])
RETURN "到 " & FORMAT(MAX('每日'[day]), "m/d") & " 為止的 7 天，比再前 7 天" & IF(__change >= 0, "多 ", "少 ") & FORMAT(ABS(__change), "0%")""", None),
    "擋錯說明": ('"和官方原文相反，記者也確認的說法"', None),
    "信任說明": ('"記者親自看過 " & [看過的句數] & " 句，這是同意系統的比例"', None),
    "背書說明": ('"系統說有根據，記者看過卻不是。越少越好"', None),
    "結論": ("""VAR __trouble = COUNTROWS('警報')
VAR __worst = MAXX(TOPN(1, '警報', IF('警報'[level] = "紅", 1, 2), ASC), '警報'[message])
RETURN SWITCH(TRUE(),
    __trouble > 0, "！有 " & __trouble & " 件事要處理。最急的是：" & __worst & "。",
    ISEMPTY('每日'), "目前沒有資料。剛打開報表的話，請按「重新整理」。",
    [最近7天句數] = 0, "系統正常，最近 7 天還沒有人使用。",
    "✓ 一切正常。最近 7 天查了 " & [最近7天句數] & " 句，刊登前找出 " & [擋下的錯] & " 個錯。")""", None),   # 沒有資料不等於正常，要先擋掉
    "燈號顏色": ("""SWITCH(TRUE(),
    COUNTROWS(FILTER('警報', '警報'[level] = "紅")) > 0, "#A3261D",
    COUNTROWS('警報') > 0, "#8A5200",
    ISEMPTY('每日'), "#516674",
    "#0B6B45")""", None),
}
COLUMNS = {                                     # 表: {欄位: (型別, 顯示格式)}
    "每日": {"day": ("dateTime", "yyyy/m/d")} | {f: ("int64", "0") for f in FIELDS} | {"week": ("dateTime", "m/d")},
    "警報": {"level": ("string", None), "message": ("string", None), "opened": ("dateTime", "m/d hh:nn")},
}


def m_text(value):
    """Power Query（M 語言）的字串：雙引號要寫兩次。"""
    return '"' + value.replace('"', '""') + '"'


def query(view, rows, columns, types, extra=""):
    """一張表的來源：沒填主機就用內嵌的模擬資料，有填就讀資料庫的 view 或資料表。"""
    names = "{" + ", ".join(m_text(c) for c in columns) + "}"
    return f"""let
    來源 = if 資料庫主機 = "" then
        Table.FromRows(Json.Document({m_text(json.dumps(rows, ensure_ascii=False))}), {names})
    else
        Table.SelectColumns(PostgreSQL.Database(資料庫主機, "newsbrief"){{[Schema = "public", Item = {m_text(view)}]}}[Data], {names}),
    型別 = Table.TransformColumnTypes(來源, {{{", ".join(f'{{{m_text(c)}, {t}}}' for c, t in types)}}}){extra}"""


def indent(text, tabs):
    return "\n".join("\t" * tabs + line for line in text.split("\n"))


def table(name, source, measures=()):
    """一張表的 TMDL（微軟描述語意模型的純文字格式）。"""
    out = [f"table '{name}'"]
    for title, (formula, shape) in measures:
        out.append(f"\n\tmeasure '{title}' =\n{indent(formula, 3)}")
        if shape:
            out.append(f"\t\tformatString: {shape}")
    for column, (kind, shape) in COLUMNS[name].items():
        out.append(f"\n\tcolumn {column}\n\t\tdataType: {kind}")
        if shape:
            out.append(f"\t\tformatString: {shape}")
        out.append(f"\t\tsummarizeBy: none\n\t\tsourceColumn: {column}")
    out.append(f"\n\tpartition '{name}' = m\n\t\tmode: import\n\t\tsource =\n{indent(source, 4)}\n")
    return "\n".join(out)


def model(days, alerts):
    whole = [("day", "type date"), *((f, "Int64.Type") for f in FIELDS)]
    daily = query("daily", days, ["day", *FIELDS], whole, """,
    週 = Table.AddColumn(型別, "week", each Date.StartOfWeek([day], Day.Monday), type date),
    最後一週 = List.Max(週[week]),
    最近八週 = Table.SelectRows(週, each [week] >= Date.AddDays(最後一週, -49))
in
    最近八週""")                                  # 和網頁版一樣只畫八週；不留開頭不完整的那一週，免得看起來像暴增
    trouble = query("open_alerts", alerts, ["level", "message", "opened"],
                    [("level", "type text"), ("message", "type text"), ("opened", "type datetime")], "\nin\n    型別")
    return {
        "database.tmdl": "database\n\tcompatibilityLevel: 1601\n",
        "model.tmdl": "model Model\n\tculture: zh-TW\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\tsourceQueryCulture: zh-TW\n"
                      "\tdataAccessOptions\n\t\tlegacyRedirects\n\t\treturnErrorValuesAsNull\n\n"
                      "annotation __PBI_TimeIntelligenceEnabled = 0\n\nref table '每日'\nref table '警報'\n",
        "expressions.tmdl": "/// 留空就用內嵌的模擬資料；填入主機（例 127.0.0.1:5432）就讀真的 PostgreSQL\n"
                            "expression 資料庫主機 = \"\" meta [IsParameterQuery=true, Type=\"Text\", IsParameterQueryRequired=false]\n",
        "tables/每日.tmdl": table("每日", daily, MEASURES.items()),
        "tables/警報.tmdl": table("警報", trouble),
    }


# ── 報表：一頁，由上往下是結論、四個數字、走勢與待辦 ───────

def value(text):
    return {"expr": {"Literal": {"Value": text}}}


def field(name, table_name="每日"):
    kind = "Column" if name in COLUMNS[table_name] else "Measure"
    return {kind: {"Expression": {"SourceRef": {"Entity": table_name}}, "Property": name}}


def color(code):
    return {"solid": {"color": value(f"'{code}'") if code.startswith("#") else {"expr": field(code)}}}


def shown(name, table_name="每日", title=None):
    out = {"field": field(name, table_name), "queryRef": f"{table_name}.{name}", "nativeQueryRef": name}
    return out | ({"displayName": title} if title else {})


def visual(name, kind, box, roles=None, objects=None, title=None, frame=True, sort=None):
    x, y, width, height = box
    body = {"visualType": kind}
    if roles:
        body["query"] = {"queryState": {role: {"projections": items} for role, items in roles.items()}}
        if sort:
            body["query"]["sortDefinition"] = {"sort": [{"field": field(sort), "direction": "Ascending"}]}
    if objects:
        body["objects"] = {k: [{"properties": v}] for k, v in objects.items()}
    outside = {"background": {"show": value("true" if frame else "false"), "color": color("#FFFFFF"), "transparency": value("0D")},
               "border": {"show": value("true" if frame else "false"), "color": color("#D4DEDB"), "radius": value("8D")},
               "title": {"show": value("true" if title else "false")} | ({"text": value(f"'{title}'"), "fontSize": value("13D"), "fontColor": color(SOFT)} if title else {})}
    body["visualContainerObjects"] = {k: [{"properties": v}] for k, v in outside.items()}
    body["drillFilterOtherVisuals"] = True
    return {"$schema": SCHEMA + "item/report/definition/visualContainer/2.0.0/schema.json", "name": name,
            "position": {"x": x, "y": y, "z": 0, "width": width, "height": height}, "visual": body}


def card(name, measure, box, size, ink=INK, title=None, frame=True):
    objects = {"labels": {"fontSize": value(f"{size}D"), "color": color(ink), "labelDisplayUnits": value("1D")}, "categoryLabels": {"show": value("false")},
               "wordWrap": {"show": value("true")}}
    return visual(name, "card", box, {"Values": [shown(measure)]}, objects, title, frame)


def report():
    notice = {"general": {"paragraphs": [{"textRuns": [{"value": "示範畫面：下面的使用紀錄是模擬出來的，不是真實成果。接上正式資料庫後，請刪掉這一行。",
                                                        "textStyle": {"fontSize": "11pt", "color": "#8A5200"}}]}]}}
    page = [visual("notice", "textbox", (40, 14, 1200, 40), objects=notice, frame=False),
            card("headline", "結論", (40, 58, 1200, 88), 22, "燈號顏色")]
    tiles = (("used", "有人用嗎？", "最近7天句數", "使用說明"), ("helped", "有幫上忙嗎？", "擋下的錯", "擋錯說明"),
             ("trusted", "記者信得過嗎？", "記者同意率", "信任說明"), ("endorsed", "有沒有亂背書？", "亂背書", "背書說明"))
    for i, (name, title, measure, note) in enumerate(tiles):
        x = 40 + i * 304
        page += [card(name, measure, (x, 162, 288, 122), 40, title=title), card(name + "-note", note, (x, 286, 288, 46), 10, SOFT, frame=False)]
    page.append(visual("weeks", "columnChart", (40, 346, 744, 350), {"Category": [shown("week") | {"active": True}], "Y": [shown("查證句數")]},
                       {"labels": {"show": value("true"), "fontSize": value("11D"), "color": color(INK)}, "valueAxis": {"show": value("false"), "gridlineShow": value("false")},
                        "categoryAxis": {"axisType": value("'Categorical'"), "showAxisTitle": value("false")}, "dataPoint": {"defaultColor": color(MAIN)}},
                       "每週查了幾句（日期是那一週的星期一，最後一週可能還沒過完）", sort="week"))
    page.append(visual("todo", "tableEx", (800, 346, 440, 350), {"Values": [shown("level", "警報", "燈號"), shown("message", "警報", "發生什麼事"), shown("opened", "警報", "從何時開始")]},
                       {part: {"fontSize": value("13D")} for part in ("columnHeaders", "values")}, "要處理的事（空白代表沒有）"))
    base = SCHEMA + "item/report/definition/"
    files = {
        "definition.pbir": {"$schema": SCHEMA + "item/report/definitionProperties/2.0.0/schema.json", "version": "4.0",
                            "datasetReference": {"byPath": {"path": "../NewsBrief.SemanticModel"}}},
        "definition/version.json": {"$schema": base + "versionMetadata/1.0.0/schema.json", "version": "2.0.0"},
        "definition/report.json": {"$schema": base + "report/3.0.0/schema.json", "themeCollection": {}},
        "definition/pages/pages.json": {"$schema": base + "pagesMetadata/1.0.0/schema.json", "pageOrder": ["overview"], "activePageName": "overview"},
        "definition/pages/overview/page.json": {"$schema": base + "page/2.0.0/schema.json", "name": "overview", "displayName": "總覽", "displayOption": "FitToPage",
                                                "width": 1280, "height": 720,
                                                "objects": {"background": [{"properties": {"color": color("#FAF9F5"), "transparency": value("0D")}}]}},
    }
    for order, item in enumerate(page):
        item["position"] |= {"z": order * 1000, "tabOrder": order * 1000}
        files[f"definition/pages/overview/visuals/{item['name']}/visual.json"] = item
    return files


def build(book, folder=HERE):
    days = [[str(r["day"]), *(int(r[f]) for f in FIELDS)] for r in book.daily(date.min)]
    alerts = [[a["level"], a["message"], a["opened"].strftime("%Y-%m-%dT%H:%M:%S")] for a in book.alerts()]
    files = {f"NewsBrief.SemanticModel/definition/{name}": text for name, text in model(days, alerts).items()}
    files |= {f"NewsBrief.Report/{name}": data for name, data in report().items()}
    files["NewsBrief.SemanticModel/definition.pbism"] = {"$schema": SCHEMA + "item/semanticModel/definitionProperties/1.0.0/schema.json", "version": "4.0", "settings": {}}
    files["NewsBrief.pbip"] = {"$schema": SCHEMA + "pbip/pbipProperties/1.0.0/schema.json", "version": "1.0", "artifacts": [{"report": {"path": "NewsBrief.Report"}}], "settings": {"enableAutoRecovery": True}}
    for name, data in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8", newline="\r\n")
    return len(days), len(alerts), len(files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ledger", default=RUNTIME / "demo/ledger.duckdb", help="要內嵌的資料來源，預設是模擬紀錄")
    print("寫入 %d 天、%d 個警報、%d 個檔案" % build(Ledger(p.parse_args().ledger)))
