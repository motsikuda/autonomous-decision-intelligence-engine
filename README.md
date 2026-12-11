# Autonomous Retail and Supply-Chain Decision Intelligence Engine

[![Live Control Tower](https://img.shields.io/badge/Live_Control_Tower-Streamlit_App-FF4B4B?logo=streamlit&logoColor=white)](https://autonomous-decision-intelligence-engine-vqv4kub9zkz2e377m7obar.streamlit.app/)

> **Architected by [Kudakwashe Antony Motsi](https://www.linkedin.com/in/kudakwashe-motsi/)** - **Live Interactive Control Tower:** [https://autonomous-decision-intelligence-engine-vqv4kub9zkz2e377m7obar.streamlit.app/](https://autonomous-decision-intelligence-engine-vqv4kub9zkz2e377m7obar.streamlit.app/)

Production-grade end-to-end Decision Intelligence platform fusing **Analytics Engineering (Polars + DuckDB + dbt-core)**, **Causal Machine Learning (EconML Double ML)**, **Regime-Switching Conformal Forecasting (LightGBM + MAPIE)**, **Constrained Operations Research (SciPy HiGHS LP)**, **Self-Reading Drift Telemetry (PSI + KS-Test)**, and **Grounded Pydantic Executive Briefings**.

## Why This Exists & How to Navigate the Control Tower

Traditional analytics stops at point predictions (`"demand will be 120 units"`), leaving leaders blind to **tail uncertainty, causal price dilution, and hard budget or physical capacity limits**. This engine closes the loop across **Grocery Retail**, **NHS Clinical Pharmacy**, **Aviation MRO**, and **Grid Energy Balancing**:

- **Sidebar (Policy & Domain Levers):** Switch the **Operating Domain** (re-weighting underage vs. overage penalties) and stress-test **Working Capital Budget**, **Shelf/Reserve Capacity**, or **Exogenous Demand Surges**.
- **Tab 1 — CFO & Policy Story:** Traces **who** stays protected vs. rationed (`Sankey Flow`), **why** economic value shifted (`Counterfactual Waterfall`), and a live **Situation -> Mechanism -> Action** brief.
- **Tab 2 — Risk & Conformal X-Ray:** Visualizes distribution-free 80% Mondrian conformal intervals (`90.0%` empirical coverage), stockout events, and SKU risk concentration.
- **Tab 3 — Causal Elasticity Lab:** Uses `EconML` Double Machine Learning to map concave markdown profit curves and pinpoint the exact margin-optimal discount.
- **Tab 4 — Governance & Briefing:** Audits feature drift (`PSI` vs. SLA thresholds) and provides a `Pydantic`-grounded **Ask the Engine** interface powered by LP dual shadow prices.

## Verified Benchmark Results (M5 Forecasting Dataset)

| Pipeline Layer | Engine | Verified Production Metric |
| :--- | :--- | :--- |
| **Bronze/Raw Ingestion** | Polars + Pandera + DuckDB | **59,181,090** rows ingested (0 quarantined) across seed + 8 weekly CDC drops |
| **Silver/Gold Feature Store** | `dbt-core` + `dbt-duckdb` | **46,881,677** active post-launch rows; 15/15 models and zero-leakage tests passing |
| **Demand Regime Taxonomy** | Syntetos-Boylan (`ADI` / `CV2`) | **69.25%** Intermittent, **15.82%** Lumpy, **12.22%** Smooth, **2.71%** Erratic |
| **Mondrian Conformal Intervals** | LightGBM + MAPIE CQR | **90.0%** mean empirical coverage (**79.8%** min vs. 80.0% SLA) on 256,116 test rows |
| **Constrained LP Optimization** | SciPy HiGHS Solver | **677,069.70** units allocated; **$0.0320** capital shadow price (**$0.0726** weekend peak) |
| **Autonomous Drift Monitor** | PSI + Two-Sample KS | Max PSI **0.0599** (`GREEN` status, `NO_ACTION` directive) |

## Quickstart

```bash
# 1. Run automated unit and integration tests
python -m pytest -v

# 2. Fetch and MD5-verify M5 dataset, unpivot to Parquet, and ingest into DuckDB
python src/workers/fetch_m5.py
python src/workers/bronze_prep.py
python src/workers/ingest_duckdb.py

# 3. Materialize Silver/Gold marts and run zero-leakage SQL tests
python -m dbt.cli.main build --project-dir warehouse/dbt_project --profiles-dir warehouse/dbt_project

# 4. Run end-to-end causal, conformal, LP optimization, drift, and briefing pipeline
python src/run_pipeline.py

# 5. Launch the 4-persona Interactive Executive Control Tower
streamlit run app.py
```
