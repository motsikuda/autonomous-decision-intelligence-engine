from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

MONITORED_COLS = ("sell_price", "rmean_7", "units_sold")


def compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref_clean = ref[np.isfinite(ref)]
    cur_clean = cur[np.isfinite(cur)]
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.clip(np.histogram(ref_clean, bins=edges)[0] / len(ref_clean), 1e-6, 1.0)
    cur_pct = np.clip(np.histogram(cur_clean, bins=edges)[0] / len(cur_clean), 1e-6, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def run_drift_audit(
    db_path: Path = Path("warehouse/decision_engine.duckdb"),
    sample_rows: int = 100000,
    coverage_sla: float = 0.78,
) -> pd.DataFrame:
    con = duckdb.connect(str(db_path))
    try:
        cols = ", ".join(MONITORED_COLS)
        q_ref = (
            f"SELECT {cols} FROM main_gold.mart_demand_features "
            "WHERE day_num BETWEEN 1500 AND 1885 AND rmean_7 IS NOT NULL "
            f"USING SAMPLE {sample_rows} ROWS (reservoir, 42)"
        )
        q_cur = (
            f"SELECT {cols} FROM main_gold.mart_demand_features "
            "WHERE day_num BETWEEN 1914 AND 1941 AND rmean_7 IS NOT NULL "
            f"USING SAMPLE {sample_rows} ROWS (reservoir, 42)"
        )
        ref_df = con.execute(q_ref).df()
        cur_df = con.execute(q_cur).df()
        min_cov = float(
            con.execute("SELECT MIN(coverage_80) FROM main_gold.mart_model_metrics").fetchone()[0]
        )

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        records = []
        for col in MONITORED_COLS:
            r_arr = ref_df[col].to_numpy(dtype=float)
            c_arr = cur_df[col].to_numpy(dtype=float)
            psi = round(compute_psi(r_arr, c_arr), 4)
            ks_res = ks_2samp(r_arr, c_arr)
            if psi >= 0.25:
                status, action = "RED", "RETRAIN_PIPELINE"
            elif psi >= 0.10 or min_cov < coverage_sla:
                status, action = "AMBER", "RECALIBRATE_CONFORMAL"
            else:
                status, action = "GREEN", "NO_ACTION"
            records.append(
                {
                    "audited_at": now,
                    "feature_name": col,
                    "psi_score": psi,
                    "ks_statistic": round(float(ks_res.statistic), 4),
                    "ks_pvalue": round(float(ks_res.pvalue), 6),
                    "min_conformal_coverage": round(min_cov, 4),
                    "health_status": status,
                    "recommended_action": action,
                }
            )

        telemetry = pd.DataFrame(records)
        con.execute(
            "CREATE OR REPLACE TABLE main_gold.mart_drift_telemetry AS SELECT * FROM telemetry"
        )
        return telemetry
    finally:
        con.close()


if __name__ == "__main__":
    print(run_drift_audit().to_string(index=False))
