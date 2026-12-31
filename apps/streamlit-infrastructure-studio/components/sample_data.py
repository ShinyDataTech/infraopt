"""Cached sample dataset loaders with optional CSV upload override."""

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from components import DATASETS_DIR


@st.cache_data(show_spinner=False)
def load_csv_cached(rel_path: str) -> pd.DataFrame:
    """Load a deterministic CSV fixture relative to benchmarks/datasets/."""
    return pd.read_csv(DATASETS_DIR / rel_path)


@st.cache_data(show_spinner=False)
def load_bytes_cached(rel_path: str) -> bytes:
    """Load raw fixture bytes for deterministic SHA-256 governance hashing."""
    return (DATASETS_DIR / rel_path).read_bytes()


@st.cache_data(show_spinner=False)
def load_json_cached(rel_path: str) -> dict[str, Any]:
    """Load a deterministic JSON fixture relative to benchmarks/datasets/."""
    return json.loads((DATASETS_DIR / rel_path).read_text(encoding="utf-8"))


def load_or_upload_csv(
    key: str,
    default_rel_path: str,
    label: str = "Upload custom CSV (optional)",
) -> tuple[pd.DataFrame, bytes]:
    """Return DataFrame and raw bytes from an optional user CSV upload or the default fixture."""
    uploaded = st.file_uploader(label, type=["csv"], key=f"upload_{key}")
    if uploaded is not None:
        raw = uploaded.getvalue()
        return pd.read_csv(io.BytesIO(raw)), raw
    path = Path(DATASETS_DIR / default_rel_path)
    return load_csv_cached(default_rel_path).copy(), path.read_bytes()
