import time
from pathlib import Path

from models.causal_elasticity import estimate_causal_elasticity
from models.conformal_forecaster import train_and_evaluate_conformal
from nlp.executive_briefing import extract_executive_state, render_executive_briefing
from optimizer.supply_chain_optimizer import run_prescriptive_optimizer
from workers.drift_monitor import run_drift_audit
from workers.ingest_duckdb import ingest_landing_zone


def run_full_pipeline(
    db_path: Path = Path("warehouse/decision_engine.duckdb"),
) -> str:
    t0 = time.perf_counter()
    ingest_landing_zone(db_path=db_path)
    estimate_causal_elasticity(db_path=db_path)
    train_and_evaluate_conformal(db_path=db_path)
    run_prescriptive_optimizer(db_path=db_path)
    run_drift_audit(db_path=db_path)
    payload = extract_executive_state(db_path=db_path)
    briefing = render_executive_briefing(payload)
    elapsed = time.perf_counter() - t0
    print(f"[PIPELINE COMPLETE] Total runtime: {elapsed:.2f}s")
    print(briefing)
    return briefing


if __name__ == "__main__":
    run_full_pipeline()
