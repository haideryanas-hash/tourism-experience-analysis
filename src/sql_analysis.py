"""
SQL layer: load the cleaned data into SQLite (schema in sql/schema.sql) and run the analytical
queries in sql/analysis_queries.sql. Results -> reports/metrics/sql_results/<query_id>.csv

Run:  python -m src.sql_analysis
"""
from __future__ import annotations

import re
import sqlite3

import pandas as pd

from . import config as cfg


def build_database() -> sqlite3.Connection:
    cfg.SQLITE_DB.unlink(missing_ok=True)
    con = sqlite3.connect(cfg.SQLITE_DB)
    con.executescript((cfg.SQL_DIR / "schema.sql").read_text())

    master = pd.read_csv(cfg.MASTER_CSV)
    users = pd.read_csv(cfg.USER_CSV).drop(columns="CityRelinked")
    attrs = pd.read_csv(cfg.ATTRACTION_CSV)
    segs = pd.read_csv(cfg.PROC_DIR / "user_segments.csv")
    fact = master[["TransactionId", "UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitDate", "VisitQuarter",
                   "VisitModeId", "VisitMode", "Rating"]]
    attrs["IsRated"] = attrs["IsRated"].astype(int)
    for name, df in [("dim_user", users), ("dim_attraction", attrs), ("fact_transaction", fact), ("dim_user_segment", segs)]:
        df.to_sql(name, con, if_exists="append", index=False)
    con.commit()
    return con


def run_queries(con: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    out_dir = cfg.METRICS_DIR / "sql_results"
    out_dir.mkdir(exist_ok=True)
    text = (cfg.SQL_DIR / "analysis_queries.sql").read_text()
    blocks = re.split(r"^-- name:\s*", text, flags=re.M)[1:]
    results = {}
    for b in blocks:
        qid, _, sql = b.partition("\n")
        df = pd.read_sql_query(sql.strip().rstrip(";"), con)
        df.to_csv(out_dir / f"{qid.strip()}.csv", index=False)
        results[qid.strip()] = df
        print(f"  {qid.strip():28s} -> {len(df):>3} rows")
    return results


def main() -> dict[str, pd.DataFrame]:
    print("Building SQLite warehouse ...")
    con = build_database()
    n = con.execute("SELECT COUNT(*) FROM fact_transaction").fetchone()[0]
    print(f"  fact_transaction rows: {n:,}")
    print("Running analytical queries ...")
    res = run_queries(con)
    con.close()
    return res


if __name__ == "__main__":
    main()
