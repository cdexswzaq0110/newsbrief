"""好幾個測試檔共用的東西。"""
import os

import pytest

from newsbrief.ledger import Ledger


@pytest.fixture(autouse=True)
def never_touch_real_records(tmp_path, monkeypatch):
    """測試一律用暫時的資料庫。曾經有測試啟動網站時，打開了記者真正的紀錄本。"""
    monkeypatch.setenv("NEWS_DATABASE_URL", str(tmp_path / "records.duckdb"))


@pytest.fixture(params=["duckdb", "postgres"])
def book(request, tmp_path):
    """一本空的紀錄本。同一個測試會在兩種資料庫各跑一次，才知道換資料庫不會壞。"""
    if request.param == "duckdb":
        return Ledger(tmp_path / "ledger.duckdb")
    if not (target := os.getenv("NEWS_TEST_POSTGRES")):
        pytest.skip("沒有設定 NEWS_TEST_POSTGRES")
    ledger = Ledger(target)
    with ledger.connect() as db:
        db.execute("TRUNCATE reviews, verdicts, checks, documents, runs, alerts, vectors")
    return ledger
