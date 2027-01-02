# `infraopt` — Engineering Optimization Cookbook Monorepo

Open-source Python `uv` monorepo implementing all **6 volumes** of the **Engineering Optimization Cookbook** series, paired with a unified multi-page **Streamlit Infrastructure Studio**. Every mathematical formulation, data schema, and solver call lives inside decoupled Python packages—keeping the interactive web workbench thin, testable, and audit-ready with zero solver imports in UI code.

## Monorepo Structure

| Component | Volume / Role | Highlights |
| :--- | :--- | :--- |
| [`packages/infraopt-core`](packages/infraopt-core) | **Volume 1** — Optimization Recipes in Python | Chapters 1–14: Pydantic/Pandera schemas, SI unit normalization & conditioning audits, solver router, LP/MILP/PWL/NLP/SOCP/MPC/DP/Pareto/CVaR/Surrogate/QP Safety Shield/Tornado/Feasibility Audit |
| [`packages/infraopt-transport`](packages/infraopt-transport) | **Volume 2** — Transportation & Mobility | 24 recipes (`2.1–2.12b`): dual turn graphs & gravity OD, UE/SO & Braess, cordon tolls & DNDP, MAXBAND, Signal MPC, EV-CVRPTW, transit Pareto, blocking+crew, bundled MR&R, work zones, CVaR DRT, safe RL ramp shield |
| [`packages/infraopt-water`](packages/infraopt-water) | **Volume 3** — Water & Wastewater Systems | 24 recipes (`3.1–3.12b`): network audit & HGL profile, DN sizing & NLP, PRV & FAVAD, ToU/VSD pumping, tank MPC, MCLP & N-1 sensors, multi-storm detention, WWTP biogas CHP, main renewal, CVaR drought supply, safe RL pressure shield |
| [`packages/infraopt-power`](packages/infraopt-power) | **Volume 4** — Power & Renewable Energy | 24 recipes (`4.1–4.12b`): grid audit & pu profile, piecewise ED, DC-OPF & N-1 LMPs, UC/hydro/uplift, BESS sweeps, smart EV depot, microgrid MPC, decarbonization frontier, TEP Big-M, grid renewal vs. greedy, CVaR dispatch, safe RL inverter shield |
| [`packages/infraopt-structural`](packages/infraopt-structural) | **Volume 5** — Structural & Building Systems | 24 recipes (`5.1–5.12b`): Maxwell audit & DSM, truss LP & sweeps, steel buckling MILP, RC beam NLP/SCM, NSGA-II cost-carbon archetypes, seismic vs. greedy, 1R1C holdout, HVAC MPC, HP buffer tank, envelope MILP, CVaR weather, safe RL HVAC shield |
| [`packages/infraopt-lifecycle`](packages/infraopt-lifecycle) | **Volume 6** — Lifecycle Asset Management & AI | 24 recipes (`6.1–6.12b`): ISO 55000 audit & backlog, Weibull censoring bias, Markov VoI, cross-sector capital & equity floors, Dig-Once vs. siloed, PdM/spares sweeps, GPR vs. random, ML warm-start MILP, 4-regime drift ROC, 3D equity Pareto, grounding guard, SHA-256 release gate |
| [`apps/streamlit-infrastructure-studio`](apps/streamlit-infrastructure-studio) | **Unified Workbench UI** | 12-page thin Streamlit Studio (**146 recipes total**, zero solver imports enforced by AST guard), unified VRIA Dollar (`$`) datasets, baseline-vs-scenario deltas, Plotly visuals, and JSON + Excel exports |

Additional workspace directories:
- `benchmarks/datasets/` — Curated deterministic synthetic Veridia Bay (`veridia_*.csv`) fixtures (`vol01`–`vol06`, standardized in Dollar `$`)
- `tests/` — Automated `pytest` verification suite (**140 tests**) and Streamlit `AppTest` + AST architecture guard
- `.github/workflows/ci.yml` — GitHub Actions CI (`ruff check .` + `pytest -v`)
- `Dockerfile` — Production container serving Streamlit on port `8501`

## Quickstart (`uv`)

```bash
git clone https://github.com/shinydatatech/infraopt.git
cd infraopt
uv sync
uv run pytest
uv run streamlit run apps/streamlit-infrastructure-studio/app.py
```

Every studio page ships with built-in deterministic sample datasets (plus optional CSV upload), explicit **Run Optimization** gating, Baseline vs. Scenario delta comparisons, interactive Plotly charts, and one-click SHA-256 **Governance Manifest (JSON)** + multi-sheet **Excel (`.xlsx`)** downloads.

## Lint & Verify Locally

```bash
uv run ruff check .
uv run pytest -v
```

## Docker

```bash
docker build -t infraopt-studio .
docker run -p 8501:8501 infraopt-studio
```

## Default Open-Source Solver Stack

- **HiGHS** (`appsi_highs`, `highspy`, `scipy.optimize.linprog(method="highs")`, `scipy.optimize.milp`)
- **Google OR-Tools** (`CP-SAT`, `RoutingModel`)
- **CVXPY** (`CLARABEL`, `OSQP`, `SCS`)
- **SciPy** (`L-BFGS-B`, `SLSQP`, `least_squares`, `minimize_scalar`)
- **`pymoo`** (`NSGA2`)
- **`scikit-learn`** (`GaussianProcessRegressor`, `LogisticRegression`)

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Shiny Data Technology.
