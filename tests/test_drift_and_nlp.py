from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from nlp.executive_briefing import extract_executive_state, render_executive_briefing
from workers.drift_monitor import compute_psi, run_drift_audit


def test_psi_drift_detection() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(10.0, 2.0, 5000)
    same = rng.normal(10.0, 2.0, 5000)
    shifted = rng.normal(16.0, 2.0, 5000)
    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.25


def test_drift_and_nlp_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "nlp_drift.duckdb"
    rng = np.random.default_rng(42)
    n = 6000
    days = np.where(np.arange(n) < 3000, 1700, 1925)
    df = pd.DataFrame(
        {
            "day_num": days,
            "sell_price": rng.normal(4.0, 0.5, n),
            "rmean_7": rng.normal(3.0, 1.0, n),
            "units_sold": rng.poisson(3, n),
        }
    )
    metrics = pd.DataFrame(
        {
            "cat_id": ["HOBBIES"],
            "demand_regime": ["Smooth"],
            "rows": [200],
            "coverage_80": [0.84],
            "total_point_cost": [500.0],
            "total_conformal_cost": [420.0],
            "net_savings": [80.0],
        }
    )
    shadows = pd.DataFrame(
        {
            "store_id": ["CA_1"],
            "day_num": [1925],
            "budget_shadow_price": [0.045],
            "shelf_shadow_price": [0.112],
            "allocated_units": [1250.0],
        }
    )
    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA main_gold;")
    for name, frame in [
        ("mart_demand_features", df),
        ("mart_model_metrics", metrics),
        ("mart_shadow_prices", shadows),
    ]:
        con.register("tmp_v", frame)
        con.execute(f"CREATE TABLE main_gold.{name} AS SELECT * FROM tmp_v")
    con.close()

    tel = run_drift_audit(db_path=db_path, sample_rows=3000)
    assert (tel["health_status"] == "GREEN").all()
    payload = extract_executive_state(db_path=db_path)
    briefing = render_executive_briefing(payload)
    assert "200" in briefing
    assert "GREEN" in briefing
