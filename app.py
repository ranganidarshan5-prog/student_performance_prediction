"""Main entry page for the Student Performance Prediction System."""

from __future__ import annotations

import streamlit as st

from src.data_preprocessing import detect_data_issues, get_dataset_summary_stats
from src.database import DEFAULT_DB_PATH
from src.prediction import load_metadata, models_exist
from src.ui import render_kpi_card, render_sidebar, setup_page

setup_page(title="Student Performance Prediction System", icon="🎓")
raw_df, df, source_name = render_sidebar()

# Hero Banner
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">AI-Powered Education Analytics</div>
        <h1>Student Performance Prediction System</h1>
        <p>AI-Powered Academic Analytics and Student Success Prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI Summary
stats = get_dataset_summary_stats(df)
issues = detect_data_issues(raw_df)
metadata = load_metadata()

cols = st.columns(5)
kpis = [
    ("Total Students", f"{stats['total_students']:,}", f"{stats['total_columns']} dataset columns"),
    ("Avg Previous Score", f"{stats['avg_previous_score']:.1f}%", "Pre-exam benchmark"),
    ("Avg Final Score", f"{stats['avg_final_score']:.1f}%", "Actual exam outcome"),
    ("Avg Attendance", f"{stats['avg_attendance']:.1f}%", "Class attendance rate"),
    ("Pass Rate", f"{stats['pass_rate']:.1f}%", f"{stats['pass_count']} Pass / {stats['fail_count']} Fail"),
]
for col, (label, val, sub) in zip(cols, kpis):
    with col:
        st.markdown(render_kpi_card(label, val, sub), unsafe_allow_html=True)

st.markdown('<div class="section-title">Explore Modules</div>', unsafe_allow_html=True)

nav_cols = st.columns(5)
modules = [
    (
        "📊 Dashboard",
        "Interactive distributions, pass/fail overview, and grade & stream breakdowns.",
        "pages/1_Dashboard.py",
    ),
    (
        "🎯 Prediction",
        "Predict final score, performance level, and Pass/Fail with PDF report export.",
        "pages/2_Prediction.py",
    ),
    (
        "📋 Student Records",
        "Search, filter, sort, and export student records to CSV or Excel.",
        "pages/3_Student_Records.py",
    ),
    (
        "🔍 Data Analytics",
        "Correlation heatmap, permutation feature importance, and factor deep dives.",
        "pages/4_Data_Analytics.py",
    ),
    (
        "🤖 Model Performance",
        "Compare ML models, view confusion matrices, residuals, and export metrics.",
        "pages/5_Model_Performance.py",
    ),
]
for col, (title, desc, page_path) in zip(nav_cols, modules):
    with col:
        st.markdown(
            f'<div class="info-card"><h3>{title}</h3><p>{desc}</p></div>',
            unsafe_allow_html=True,
        )
        st.page_link(page_path, label=f"Open {title.split(' ', 1)[1]} →", width="stretch")

st.markdown('<div class="section-title">Dataset Quality & Preview</div>', unsafe_allow_html=True)

q_col1, q_col2 = st.columns([1.1, 1.9])
with q_col1:
    st.markdown(
        f"""
        <div class="info-card">
            <h3>Data Integrity Snapshot ({source_name})</h3>
            <ul>
                <li><b>Total Records:</b> {issues['total_rows']:,}</li>
                <li><b>Total Columns:</b> {issues['total_columns']}</li>
                <li><b>Missing Values:</b> {issues['total_missing_values']}</li>
                <li><b>Exact Duplicate Rows:</b> {issues['exact_duplicate_rows']}</li>
                <li><b>Duplicate Student IDs:</b> {issues['duplicate_student_ids']}</li>
                <li><b>Out-of-Range Values:</b> {sum(issues['out_of_range_counts'].values())}</li>
                <li><b>SQLite Database:</b> <code>{DEFAULT_DB_PATH.name}</code> ({'Ready' if DEFAULT_DB_PATH.exists() else 'Pending'})</li>
                <li><b>Trained ML Models:</b> {'Ready (Joblib)' if models_exist() else 'Not yet trained'}</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if metadata:
        reg_best = metadata["tasks"]["score_regression"]["best_model"]
        reg_r2 = metadata["tasks"]["score_regression"]["best_metrics"]["r2"]
        reg_rmse = metadata["tasks"]["score_regression"]["best_metrics"]["rmse"]
        st.info(
            f"**Active Score Model:** {reg_best}  \n"
            f"Test R² = **{reg_r2:.4f}** | Test RMSE = **{reg_rmse:.4f}**  \n"
            f"Leakage-free features only (`student_id`, `final_score`, `performance_level`, and `result` excluded)."
        )

with q_col2:
    st.markdown("**Dataset Preview (First 12 Rows)**")
    st.dataframe(raw_df.head(12), width="stretch", height=310)

with st.expander("View Descriptive Statistics of Numeric Columns"):
    st.dataframe(df.describe().T.round(2), width="stretch")
