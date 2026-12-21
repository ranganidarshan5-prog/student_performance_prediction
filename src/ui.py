"""Shared Streamlit UI utilities, styling, sidebar, and dataset state helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import streamlit as st

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    PROJECT_ROOT,
    clean_dataset,
    detect_data_issues,
    load_dataset,
    validate_schema,
)
from src.database import DEFAULT_DB_PATH, fetch_all_students, sync_students_from_csv

STYLE_PATH = PROJECT_ROOT / "assets" / "style.css"

# Cohesive Blue & White Education Analytics palette
BLUE_PALETTE = [
    "#1e3a8a",
    "#1d4ed8",
    "#2563eb",
    "#0284c7",
    "#38bdf8",
    "#60a5fa",
]

LEVEL_COLORS: Dict[str, str] = {
    "Excellent": "#059669",
    "Good": "#1d4ed8",
    "Average": "#38bdf8",
    "Needs Improvement": "#d97706",
    "At Risk": "#dc2626",
}

RESULT_COLORS: Dict[str, str] = {
    "Pass": "#1d4ed8",
    "Fail": "#dc2626",
}


def setup_page(title: str = "Student Performance Prediction System", icon: str = "🎓") -> None:
    """Configure page layout and load the custom blue/white theme CSS."""
    st.set_page_config(
        page_title=title,
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent top page header card."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> str:
    """Return HTML markup for a dashboard KPI card."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


@st.cache_data(show_spinner=False)
def _load_default_csv(path_str: str) -> pd.DataFrame:
    return load_dataset(Path(path_str))


def get_active_datasets() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return ``(raw_df, cleaned_df, source_name)`` using session upload or default CSV."""
    if "uploaded_raw_df" in st.session_state and st.session_state["uploaded_raw_df"] is not None:
        raw_df = st.session_state["uploaded_raw_df"]
        cleaned_df = st.session_state["uploaded_clean_df"]
        source_name = st.session_state.get("uploaded_source_name", "Uploaded CSV")
        return raw_df, cleaned_df, source_name

    if DEFAULT_DATASET_PATH.exists():
        raw_df = _load_default_csv(str(DEFAULT_DATASET_PATH))
    elif DEFAULT_DB_PATH.exists():
        raw_df = fetch_all_students(DEFAULT_DB_PATH)
    else:
        raise FileNotFoundError(
            f"Default dataset not found at {DEFAULT_DATASET_PATH}. Please upload a CSV file."
        )

    cleaned_df = clean_dataset(raw_df)
    return raw_df, cleaned_df, DEFAULT_DATASET_PATH.name


def render_sidebar() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Render shared sidebar branding, CSV uploader, and dataset summary."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.6rem 0;">
                <div style="font-size: 1.08rem; font-weight: 700; line-height: 1.25;">
                    🎓 Student Performance
                </div>
                <div style="font-size: 0.78rem; opacity: 0.85;">
                    Prediction & Analytics System
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("**Dataset Source**")
        uploaded = st.file_uploader(
            "Upload Student CSV",
            type=["csv"],
            key="sidebar_csv_uploader",
            help="Upload a CSV with the 17 expected columns to explore and analyze.",
        )
        if uploaded is not None:
            file_sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("last_uploaded_sig") != file_sig:
                try:
                    raw = load_dataset(uploaded.getvalue())
                    missing = validate_schema(raw, require_targets=True)
                    if missing:
                        st.error(f"Missing columns: {', '.join(missing)}")
                    else:
                        cleaned = clean_dataset(raw)
                        if len(cleaned) == 0:
                            st.error("Uploaded CSV has no valid records after cleaning.")
                        else:
                            st.session_state["uploaded_raw_df"] = raw
                            st.session_state["uploaded_clean_df"] = cleaned
                            st.session_state["uploaded_source_name"] = uploaded.name
                            st.session_state["last_uploaded_sig"] = file_sig
                            st.success(f"Loaded {len(cleaned):,} records from {uploaded.name}")
                except Exception as exc:
                    st.error(f"Could not read CSV: {exc}")

        if st.session_state.get("uploaded_raw_df") is not None:
            if st.button("Reset to Default Dataset", width="stretch"):
                for key in (
                    "uploaded_raw_df",
                    "uploaded_clean_df",
                    "uploaded_source_name",
                    "last_uploaded_sig",
                ):
                    st.session_state.pop(key, None)
                st.rerun()

        raw_df, cleaned_df, source_name = get_active_datasets()
        issues = detect_data_issues(raw_df)

        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.12); border-radius: 10px; padding: 0.7rem 0.85rem; margin-top: 0.6rem; font-size: 0.82rem;">
                <div><b>Active File:</b> {source_name}</div>
                <div><b>Records:</b> {issues['total_rows']:,} | <b>Columns:</b> {issues['total_columns']}</div>
                <div><b>Missing:</b> {issues['total_missing_values']} | <b>Dup IDs:</b> {issues['duplicate_student_ids']}</div>
                <div><b>Database:</b> {'SQLite Connected' if DEFAULT_DB_PATH.exists() else 'Not initialized'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.caption("B.Tech Computer Engineering • Academic Analytics Project")

    return raw_df, cleaned_df, source_name
