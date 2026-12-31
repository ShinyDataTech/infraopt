# `infraopt` — Engineering Optimization Cookbook Monorepo

Open-source Python `uv` monorepo implementing all **6 volumes** of the **Engineering Optimization Cookbook** series, paired with a unified multi-page **Streamlit Infrastructure Studio**. Every mathematical formulation, data schema, and solver call lives inside decoupled Python packages—keeping the interactive web workbench thin, testable, and audit-ready with zero solver imports in UI code.

## Monorepo Structure

| Component | Volume / Role | Highlights |
| :--- | :--- | :--- |
| [`packages/infraopt-core`](packages/infraopt-core) | **Volume 1** — Optimization Recipes in Python | Chapters 1–14: Pydantic/Pandera schemas, SI unit normalization & conditioning audits, solver router, LP/MILP/PWL/NLP/SOCP/MPC/DP/Pareto/CVaR/Surrogate/QP Safety Shield/Tornado/Feasibility Audit |
| [`packages/infraopt-transport`](packages/infraopt-transport) | **Volume 2** — Transportation & Mobility | OD skim, UE/SO, tolls, MAXBAND, Signal MPC, OR-Tools CVRPTW, transit, crew, MR&R, work zones, DRT |
| [`packages/infraopt-water`](packages/infraopt-water) | **Volume 3** — Water & Wastewater Systems | Network audit, DN sizing, PRVs, ToU/VSD pumps, tank MPC, MCLP, detention, WWTP, renewal |
| [`packages/infraopt-power`](packages/infraopt-power) | **Volume 4** — Power & Renewable Energy | Grid audit, ED, DC-OPF LMPs, UC, BESS, EV depot, microgrid MPC, capacity/TEP, renewal |
| [`packages/infraopt-structural`](packages/infraopt-structural) | **Volume 5** — Structural & Building Systems | Maxwell audit, truss LP, steel MILP, RC NLP, Pareto, seismic, 1R1C, HVAC MPC, retrofit |
| [`packages/infraopt-lifecycle`](packages/infraopt-lifecycle) | **Volume 6** — Lifecycle Asset Management & AI | ISO 55000, Weibull survival, Markov VoI, Dig-Once, PdM/spares, GPR surrogates, drift, 3D Pareto, SHA-256 governance manifests |
| [`apps/streamlit-infrastructure-studio`](apps/streamlit-infrastructure-studio) | **Unified Workbench UI** | Thin multi-page Streamlit Studio (zero solver imports enforced by AST guard) with baseline-vs-scenario deltas, Plotly visuals, and JSON + Excel exports |

Additional workspace directories:
- `benchmarks/datasets/` — Curated deterministic CSV/JSON fixtures (`vol01`–`vol06`)
- `tests/` — Automated `pytest` verification suite and Streamlit `AppTest` + AST architecture guard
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
