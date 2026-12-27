"""以手冊中的答案檢查教學、歷史分數與常見失誤，無需模型或網路。"""
import json
import re

import duckdb

from lab import check
from lab.replay import CARDS, CASES, ROOT

GUIDE = (ROOT / "docs/從零到面試.md").read_text(encoding="utf8")
LESSONS = re.findall(r"```python\n(.*?)\n```", GUIDE.split('<a id="map">')[0], re.S)


def test_lessons(tmp_path, monkeypatch, capsys):
    path = tmp_path / "my_news.py"
    monkeypatch.setattr(check, "WORK", path)
    assert not check.main()
    path.write_text("", encoding="utf8")
    assert not check.main()
    for i in range(1, len(LESSONS) + 1):
        path.write_text("\n".join(LESSONS[:i]), encoding="utf8")
        assert check.main() == (i == len(LESSONS))
    output = capsys.readouterr().out
    assert "0.538779" in output and "0.420782" in output


def test_mistakes(tmp_path, monkeypatch, capsys):
    path = tmp_path / "my_news.py"
    monkeypatch.setattr(check, "WORK", path)
    solution = "\n".join(LESSONS)
    for text, expected in [
        ('title = "', "第 1 行"),
        ('title = missing', "NameError"),
        (solution.replace("    return found", "        return found"), "收到 []"),
        (solution.replace(">= 0.30", "> 0.30"), "收到 ['乙']"),
        (solution.replace("return word.lower()", "print(word.lower()) #"), "檢查 return"),
    ]:
        path.write_text(text, encoding="utf8")
        assert not check.main()
        assert expected in capsys.readouterr().out


def test_anonymous_rankings():
    rows = [json.loads(line) for line in check.DATA.read_text(encoding="utf8").splitlines()]
    assert len({row[0] for row in rows}) == len(rows) == 235
    for source, gold, lex, mixed in rows:
        assert gold and len(set(lex)) == len(set(mixed)) == 10
        assert source not in gold + lex + mixed
        assert all(isinstance(x, int) and 0 <= x < 8700 for x in gold + lex + mixed)


def test_case_cutoffs():
    assert [i for _, _, i in CASES[:len(CARDS)]] == list(range(len(CARDS)))
    for day, _, i in CASES:
        if i is not None:
            assert CARDS[i][0] <= day
    assert CASES[-1][0] < CARDS[0][0]


def test_interview_sql():
    sql = re.search(r"```sql\n(.*?)\n```", GUIDE, re.S)[1]
    with duckdb.connect() as db:
        db.execute("CREATE TABLE queries(version VARCHAR, action VARCHAR)")
        db.executemany("INSERT INTO queries VALUES (?, ?)", [
            ("v1", "採用"), ("v1", "修改後採用"), *[("v1", None)] * 8, ("v2", None)])
        a, b = sorted(db.execute(sql).fetchall())
        assert a == ("v1", 10, 2, 0.2, 0.5)
        assert b == ("v2", 1, 0, 0.0, None)
