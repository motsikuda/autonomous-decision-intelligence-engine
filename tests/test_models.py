from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from models.causal_elasticity import estimate_causal_elasticity
from models.conformal_forecaster import newsvendor_cost, train_and_evaluate_conformal


def test_newsvendor_cost_asymmetry() -> None:
    y = np.array([10.0, 10.0])
    q = np.array([8.0, 12.0])
    cu = np.array([2.0, 2.0])
    ch = np.array([0.5, 0.5])
    costs = newsvendor_cost(y, q, cu, ch)
    assert np.allclose(costs, np.array([4.0, 1.0]))


def test_phase3_models_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "model_test.duckdb"
    rng = np.random.default_rng(42)
    n = 600
    days = np.tile(np.arange(1850, 1942), 7)[:n]
    prices = rng.choice([2.0, 2.5, 3.0], size=n)
    prev_prices = rng.choice([2.0, 2.5, 3.0], size=n)
    regimes = rng.choice(["Smooth", "Intermittent"], size=n)
    cats = rng.choice(["FOODS", "HOBBIES"], size=n)
    units = np.where(regimes == "Smooth", rng.poisson(4, n), rng.binomial(1, 0.2, n))
    df = pd.DataFrame(
        {
            "item_id": [f"ITEM_{i % 6}" for i in range(n)],
            "dept_id": [f"{c}_1" for c in cats],
            "cat_id": cats,
            "store_id": ["CA_1"] * n,
            "state_id": ["CA"] * n,
            "day_num": days,
            "demand_regime": regimes,
            "sell_price": prices,
            "prev_sell_price": prev_prices,
            "price_change_pct": (prices - prev_prices) / prev_prices,
            "promo_depth_90d": rng.uniform(0, 0.2, n),
            "units_sold": units,
            "stockout_penalty_cu": np.where(cats == "FOODS", 0.9, 2.5),
            "holding_cost_ch": np.where(cats == "FOODS", 0.3, 0.1),
            "newsvendor_critical_fractile": np.where(cats == "FOODS", 0.75, 0.96),
            "lag_1": units,
            "lag_7": units,
            "lag_14": units,
            "lag_28": units,
            "rmean_7": units.astype(float) + 0.5,
            "rmean_28": units.astype(float) + 0.5,
            "rstd_28": np.ones(n),
            "nonzero_rate_28": np.where(regimes == "Smooth", 0.95, 0.2),
            "is_snap_day": rng.integers(0, 2, n),
            "days_since_snap": rng.integers(0, 30, n),
            "days_until_snap": rng.integers(0, 30, n),
            "is_event_day": rng.integers(0, 2, n),
            "wday": (days % 7) + 1,
            "month": ((days // 30) % 12) + 1,
            "adi_90d": np.where(regimes == "Smooth", 1.05, 4.5),
            "cv2_90d": np.where(regimes == "Smooth", 0.2, 0.3),
        }
    )
    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA main_gold;")
    con.register("df_view", df)
    con.execute("CREATE TABLE main_gold.mart_demand_features AS SELECT * FROM df_view")
    con.close()

    elast = estimate_causal_elasticity(db_path=db_path, sample_rows=400, max_train_day=1913)
    assert "price_elasticity" in elast.columns
    metrics = train_and_evaluate_conformal(
        db_path=db_path, train_sample=300, cal_sample=150, eval_stores=("CA_1",)
    )
    assert len(metrics) > 0
    assert ((metrics["coverage_80"] >= 0.0) & (metrics["coverage_80"] <= 1.0)).all()
