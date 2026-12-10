from pathlib import Path

import duckdb
import pandas as pd

from workers.ingest_duckdb import ingest_landing_zone


def _setup_micro_m5(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "raw"
    landing_dir = tmp_path / "landing"
    db_path = tmp_path / "test.duckdb"
    raw_dir.mkdir()
    landing_dir.mkdir()

    cal = pd.DataFrame(
        {
            "date": ["2011-01-29", "2011-01-30"],
            "wm_yr_wk": [11101, 11101],
            "weekday": ["Saturday", "Sunday"],
            "wday": [1, 2],
            "month": [1, 1],
            "year": [2011, 2011],
            "d": ["d_1", "d_2"],
            "event_name_1": [None, None],
            "event_type_1": [None, None],
            "event_name_2": [None, None],
            "event_type_2": [None, None],
            "snap_CA": [0, 1],
            "snap_TX": [0, 0],
            "snap_WI": [0, 0],
        }
    )
    cal.to_csv(raw_dir / "calendar.csv", index=False)

    prices = pd.DataFrame(
        {
            "store_id": ["CA_1"],
            "item_id": ["FOODS_3_001"],
            "wm_yr_wk": [11101],
            "sell_price": [2.50],
        }
    )
    prices.to_csv(raw_dir / "sell_prices.csv", index=False)
    return raw_dir, landing_dir, db_path


def test_ingestion_idempotency_and_quarantine(tmp_path: Path) -> None:
    raw_dir, landing_dir, db_path = _setup_micro_m5(tmp_path)
    batch = pd.DataFrame(
        {
            "item_id": ["FOODS_3_001", "FOODS_3_001"],
            "dept_id": ["FOODS_3", "FOODS_3"],
            "cat_id": ["FOODS", "FOODS"],
            "store_id": ["CA_1", "CA_1"],
            "state_id": ["CA", "CA"],
            "day_num": [1, 2],
            "units_sold": [5, -99],
        }
    )
    batch.to_parquet(landing_dir / "drop_w01.parquet", index=False)

    first_run = ingest_landing_zone(db_path=db_path, raw_dir=raw_dir, landing_dir=landing_dir)
    assert first_run == 1

    second_run = ingest_landing_zone(db_path=db_path, raw_dir=raw_dir, landing_dir=landing_dir)
    assert second_run == 0

    con = duckdb.connect(str(db_path))
    valid_rows = con.execute("SELECT COUNT(*) FROM raw.fact_sales_stream").fetchone()[0]
    quarantined = con.execute(
        "SELECT SUM(rows_quarantined) FROM raw.ingestion_watermarks"
    ).fetchone()[0]
    con.close()
    assert valid_rows == 1
    assert quarantined == 1
