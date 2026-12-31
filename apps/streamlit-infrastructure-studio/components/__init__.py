"""Shared UI components for the Unified Streamlit Infrastructure Studio."""

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = APP_ROOT.parent.parent
DATASETS_DIR = REPO_ROOT / "benchmarks" / "datasets"

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
