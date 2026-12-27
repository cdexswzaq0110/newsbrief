"""Power BI 專案是程式產生的純文字檔。確認內嵌的數字正確，而且圖上用到的欄位在模型裡都找得到。"""
import json
import re
from datetime import date

from deploy import powerbi
from newsbrief.ledger import Ledger


def test_report_matches_the_model_and_the_ledger(tmp_path):
    book = Ledger(tmp_path / "ledger.duckdb")
    rows = [dict(claim="GPT-5.6 已經退役。", verdict=v, support=0, refute=0, reason="") for v in ("矛盾", "支持")]
    book.record(date(2026, 12, 21), "test", 1.0, rows)
    for row in rows:
        book.review(row["id"], "矛盾")
    powerbi.build(book, tmp_path / "bi")

    model = (tmp_path / "bi/NewsBrief.SemanticModel/definition/tables/每日.tmdl").read_text(encoding="utf8")
    embedded = json.loads(re.search(r'Json\.Document\("(.*?)"\), \{', model)[1].replace('""', '"'))
    assert [row[1:] for row in embedded] == [[2, 2, 1, 1, 1]]                       # 查 2 句、看過 2、同意 1、擋下 1、亂背書 1

    known = {*powerbi.MEASURES, *(c for columns in powerbi.COLUMNS.values() for c in columns)}
    pages = (tmp_path / "bi/NewsBrief.Report/definition").rglob("*.json")
    used = {name for path in pages for name in re.findall(r'"Property": "(.*?)"', path.read_text(encoding="utf8"))}
    assert len(used) > 10 and used <= known


def test_empty_report_never_says_everything_is_fine():
    """第一次在 Power BI Desktop 打開時發現：資料還沒載入，標題就寫「一切正常」。"""
    formula, _ = powerbi.MEASURES["結論"]
    assert formula.index("ISEMPTY('每日')") < formula.index("一切正常")
