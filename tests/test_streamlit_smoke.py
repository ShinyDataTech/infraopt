"""Architecture guard and AppTest smoke suite for Streamlit Infrastructure Studio."""

import ast
import py_compile
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "apps" / "streamlit-infrastructure-studio"
FORBIDDEN_IMPORTS = {"pyomo", "scipy", "cvxpy", "ortools", "highspy", "pymoo", "sklearn"}


def _all_app_py_files() -> list[Path]:
    return sorted(APP_DIR.rglob("*.py"))


def test_zero_solver_imports_in_streamlit_ui():
    """Enforce strict separation of concerns: no solver/ML libraries inside UI files."""
    violations: list[str] = []
    for path in _all_app_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_IMPORTS:
                        violations.append(f"{path.name}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    violations.append(f"{path.name}:{node.lineno} imports from {node.module}")
    assert not violations, "Forbidden solver imports in Streamlit UI:\n" + "\n".join(violations)


def test_all_streamlit_files_compile():
    for path in _all_app_py_files():
        py_compile.compile(str(path), doraise=True)


@pytest.mark.parametrize(
    "rel_path",
    [
        "app.py",
        "pages/01_vol01_foundations.py",
        "pages/02_vol02_transport.py",
        "pages/03_vol03_water.py",
        "pages/04_vol04_power.py",
        "pages/05_vol05_structural.py",
        "pages/06_vol06_asset_register.py",
        "pages/07_vol06_survival_markov.py",
        "pages/08_vol06_capital_bundling.py",
        "pages/09_vol06_pdm_spares.py",
        "pages/10_vol06_surrogates_drift.py",
        "pages/11_vol06_equity_pareto.py",
        "pages/12_vol06_copilot_governance.py",
    ],
)
def test_streamlit_page_loads_cleanly(rel_path: str):
    at = AppTest.from_file(str(APP_DIR / rel_path), default_timeout=30)
    at.run()
    assert not at.exception, f"{rel_path} raised exception: {at.exception}"


@pytest.mark.parametrize(
    "rel_path",
    [
        "pages/01_vol01_foundations.py",
        "pages/06_vol06_asset_register.py",
        "pages/08_vol06_capital_bundling.py",
        "pages/12_vol06_copilot_governance.py",
    ],
)
def test_streamlit_primary_run_button_executes(rel_path: str):
    at = AppTest.from_file(str(APP_DIR / rel_path), default_timeout=30)
    at.run()
    assert not at.exception
    run_buttons = [b for b in at.button if b.label == "Run Optimization"]
    assert run_buttons, f"No 'Run Optimization' button found in {rel_path}"
    run_buttons[0].click().run()
    assert not at.exception, f"Clicking Run Optimization in {rel_path} failed: {at.exception}"


def test_vol01_all_expanded_recipes_render_and_run():
    """Verify key new Volume 1 chapter recipes load and execute cleanly in Streamlit."""
    page = str(APP_DIR / "pages" / "01_vol01_foundations.py")
    sample_labels = [
        "2.2 SI Unit Normalization & Conditioning Audit (Ch 2)",
        "3.2 Solver Ecosystem & Multi-API Benchmark (Ch 3)",
        "4.2 Multi-Quarry Aggregate Dispatch LP (Ch 4)",
        "5.2 Max-Flow Resilience & Time-Expanded Transfer (Ch 5)",
        "6.2 Pump Unit Commitment MILP (Ch 6)",
        "9.2 Backward Bellman DP Asset Renewal (Ch 9)",
        "13.2 Scenario Matrix & Tornado Sensitivity (Ch 13)",
        "14.2 Feasibility Auditor & SHA-256 Governance (Ch 14)",
    ]
    for lbl in sample_labels:
        at = AppTest.from_file(page, default_timeout=40)
        at.run()
        at.sidebar.selectbox[1].set_value(lbl).run()
        assert not at.exception, f"Selecting '{lbl}' raised: {at.exception}"
        run_buttons = [b for b in at.button if b.label == "Run Optimization"]
        assert run_buttons, f"No Run button for '{lbl}'"
        run_buttons[0].click().run()
        assert not at.exception, f"Running '{lbl}' raised: {at.exception}"
