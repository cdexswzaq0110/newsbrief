"""用 SQL 查文章庫與使用紀錄。語法和 BigQuery 接近，也支援 QUALIFY。

執行：python -m newsbrief.sql queries/usage.sql
資料表：news.articles、news.related、tracking.runs
"""
import sys
from pathlib import Path

import duckdb

from .config import DB, TRACK_DB


def main():
    con = duckdb.connect()
    con.execute(f"ATTACH '{DB}' AS news (READ_ONLY)")
    if TRACK_DB.exists():
        con.execute(f"ATTACH '{TRACK_DB}' AS tracking (READ_ONLY)")
    print(con.execute(Path(sys.argv[1]).read_text(encoding="utf-8")).df().to_string(index=False))


if __name__ == "__main__":
    main()
