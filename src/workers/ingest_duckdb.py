from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import pandera.pandas as pa
import polars as pl

from workers.contracts import CalendarSchema, SalesEventSchema, SellPricesSchema


def init_warehouse(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("CREATE SCHEMA IF NOT EXISTS raw;")
    con.execute(
        "CREATE TABLE IF NOT EXISTS raw.ingestion_watermarks ("
        "batch_name VARCHAR PRIMARY KEY, min_day INTEGER, max_day INTEGER, "
        "rows_inserted BIGINT, rows_quarantined BIGINT, ingested_at TIMESTAMP);"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS raw.fact_sales_stream ("
        "item_id VARCHAR, dept_id VARCHAR, cat_id VARCHAR, store_id VARCHAR, "
        "state_id VARCHAR, day_num SMALLINT, units_sold SMALLINT);"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS raw.quarantine_sales ("
        "batch_name VARCHAR, failure_case VARCHAR, failure_count BIGINT, logged_at TIMESTAMP);"
    )


def load_dimensions(con: duckdb.DuckDBPyConnection, raw_dir: Path = Path("data/raw")) -> None:
    cal_df = pd.read_csv(raw_dir / "calendar.csv")
    CalendarSchema.validate(cal_df)
    cal_df["day_num"] = cal_df["d"].str.slice(2).astype(int)
    con.execute("CREATE OR REPLACE TABLE raw.dim_calendar AS SELECT * FROM cal_df")
    prices_path = raw_dir / "sell_prices.csv"
    sample_df = pl.scan_csv(prices_path).head(50000).collect().to_pandas()
    SellPricesSchema.validate(sample_df)
    sql = (
        f"CREATE OR REPLACE TABLE raw.dim_prices AS "
        f"SELECT * FROM read_csv('{prices_path.as_posix()}');"
    )
    con.execute(sql)
    print("[DIMS] Loaded raw.dim_calendar and raw.dim_prices")


def ingest_landing_zone(
    db_path: Path = Path("warehouse/decision_engine.duckdb"),
    raw_dir: Path = Path("data/raw"),
    landing_dir: Path = Path("data/landing_zone"),
    max_batches: int | None = None,
) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        init_warehouse(con)
        load_dimensions(con, raw_dir)
        sql_wm = "SELECT batch_name FROM raw.ingestion_watermarks"
        existing = {r[0] for r in con.execute(sql_wm).fetchall()}
        ingested = 0
        for bp in sorted(landing_dir.glob("*.parquet")):
            if max_batches is not None and ingested >= max_batches:
                break
            if bp.name in existing:
                print(f"[SKIP] {bp.name} already ingested")
                continue
            df = pl.read_parquet(bp).to_pandas()
            q_cnt = 0
            try:
                valid_df = SalesEventSchema.validate(df, lazy=True)
            except pa.errors.SchemaErrors as err:
                bad_idx = err.failure_cases["index"].dropna().unique()
                q_cnt = len(bad_idx)
                valid_df = df.drop(index=bad_idx, errors="ignore")
                now = datetime.now(timezone.utc).replace(tzinfo=None)
                con.execute(
                    "INSERT INTO raw.quarantine_sales VALUES (?, ?, ?, ?)",
                    [bp.name, "schema_violation", q_cnt, now],
                )
            if len(valid_df) > 0:
                con.execute(
                    "INSERT INTO raw.fact_sales_stream "
                    "SELECT item_id, dept_id, cat_id, store_id, state_id, "
                    "day_num, units_sold FROM valid_df"
                )
                min_d = int(valid_df["day_num"].min())
                max_d = int(valid_df["day_num"].max())
            else:
                min_d, max_d = 0, 0
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            con.execute(
                "INSERT INTO raw.ingestion_watermarks VALUES (?, ?, ?, ?, ?, ?)",
                [bp.name, min_d, max_d, len(valid_df), q_cnt, now],
            )
            ingested += 1
            print(f"[INGEST] {bp.name} -> {len(valid_df):,} rows - quarantined: {q_cnt}")
        return ingested
    finally:
        con.close()


if __name__ == "__main__":
    ingest_landing_zone()
