from pathlib import Path

import polars as pl

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def unpivot_sales_to_bronze(
    raw_dir: Path = Path("data/raw"),
    bronze_dir: Path = Path("data/lakehouse/bronze"),
    chunk_days: int = 300,
    max_day: int = 1941,
) -> list[Path]:
    bronze_dir.mkdir(parents=True, exist_ok=True)
    sales_csv = raw_dir / "sales_train_evaluation.csv"
    written: list[Path] = []

    for start in range(1, max_day + 1, chunk_days):
        end = min(start + chunk_days - 1, max_day)
        out_file = bronze_dir / f"sales_d{start:04d}_d{end:04d}.parquet"
        if out_file.exists():
            written.append(out_file)
            continue
        day_cols = [f"d_{d}" for d in range(start, end + 1)]
        lf = (
            pl.scan_csv(sales_csv)
            .select(ID_COLS + day_cols)
            .unpivot(
                index=ID_COLS,
                on=day_cols,
                variable_name="d",
                value_name="units_sold",
            )
            .with_columns(
                [
                    pl.col("d").str.slice(2).cast(pl.Int16).alias("day_num"),
                    pl.col("units_sold").cast(pl.Int16),
                ]
            )
            .drop(["d", "id"])
        )
        lf.sink_parquet(out_file, compression="snappy")
        written.append(out_file)
        print(f"[BRONZE] Wrote {out_file.name} (days {start}..{end})")

    return written


def stage_streaming_drops(
    bronze_dir: Path = Path("data/lakehouse/bronze"),
    landing_dir: Path = Path("data/landing_zone"),
    seed_cutoff_day: int = 1885,
    max_day: int = 1941,
) -> list[Path]:
    landing_dir.mkdir(parents=True, exist_ok=True)
    bronze_glob = str(bronze_dir / "sales_d*.parquet")
    staged: list[Path] = []

    seed_path = landing_dir / f"00_seed_d0001_d{seed_cutoff_day:04d}.parquet"
    if not seed_path.exists():
        (
            pl.scan_parquet(bronze_glob)
            .filter(pl.col("day_num") <= seed_cutoff_day)
            .sink_parquet(seed_path, compression="snappy")
        )
        print(f"[LANDING] Staged historical seed -> {seed_path.name}")
    staged.append(seed_path)

    week_idx = 1
    for w_start in range(seed_cutoff_day + 1, max_day + 1, 7):
        w_end = min(w_start + 6, max_day)
        drop_path = landing_dir / f"drop_w{week_idx:02d}_d{w_start:04d}_d{w_end:04d}.parquet"
        if not drop_path.exists():
            (
                pl.scan_parquet(bronze_glob)
                .filter((pl.col("day_num") >= w_start) & (pl.col("day_num") <= w_end))
                .sink_parquet(drop_path, compression="snappy")
            )
            print(f"[LANDING] Staged weekly drop -> {drop_path.name}")
        staged.append(drop_path)
        week_idx += 1

    return staged


if __name__ == "__main__":
    unpivot_sales_to_bronze()
    stage_streaming_drops()
