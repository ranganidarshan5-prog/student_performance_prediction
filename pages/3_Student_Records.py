"""Student Records Page - Search, filter, sort, and export student data."""

from __future__ import annotations

import streamlit as st

from src.data_preprocessing import PERFORMANCE_DISPLAY_ORDER
from src.report_generator import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from src.ui import render_kpi_card, render_page_header, render_sidebar, setup_page

setup_page(title="Student Records | Student Performance Prediction", icon="📋")
raw_df, df, source_name = render_sidebar()

render_page_header(
    "📋 Student Records Management",
    f"Search, filter, sort, and export student records from {source_name}.",
)

# Filter & Search Controls
st.markdown('<div class="section-title">Search & Filter Records</div>', unsafe_allow_html=True)
f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1.2])
search_id = f1.text_input("Search by Student ID", placeholder="e.g., STU0001")
grades = sorted(df["class_grade"].unique().tolist())
sel_grades = f2.multiselect("Class Grade", options=grades, default=grades)
streams = sorted(df["subject_stream"].unique().tolist())
sel_streams = f3.multiselect("Subject Stream", options=streams, default=streams)
levels = [l for l in PERFORMANCE_DISPLAY_ORDER if l in set(df["performance_level"])]
sel_levels = f4.multiselect("Performance Level", options=levels, default=levels)

s1, s2 = st.columns([1.5, 1])
sort_col = s1.selectbox(
    "Sort By",
    options=[
        "student_id",
        "final_score",
        "previous_exam_score",
        "attendance_percentage",
        "study_hours_per_day",
        "assignment_completion_percentage",
        "class_grade",
    ],
    index=0,
)
sort_order = s2.radio("Sort Order", options=["Ascending", "Descending"], horizontal=True)

filtered = df.copy()
if search_id.strip():
    filtered = filtered[
        filtered["student_id"].astype(str).str.contains(search_id.strip(), case=False, na=False)
    ]
if sel_grades:
    filtered = filtered[filtered["class_grade"].isin(sel_grades)]
if sel_streams:
    filtered = filtered[filtered["subject_stream"].isin(sel_streams)]
if sel_levels:
    filtered = filtered[filtered["performance_level"].isin(sel_levels)]

filtered = filtered.sort_values(by=sort_col, ascending=(sort_order == "Ascending")).reset_index(drop=True)

# Summary KPIs for filtered selection
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(render_kpi_card("Matching Records", f"{len(filtered):,}", f"of {len(df):,} total"), unsafe_allow_html=True)
with k2:
    avg_s = f"{filtered['final_score'].mean():.1f}" if not filtered.empty else "—"
    st.markdown(render_kpi_card("Avg Final Score", avg_s, "Filtered group"), unsafe_allow_html=True)
with k3:
    avg_a = f"{filtered['attendance_percentage'].mean():.1f}%" if not filtered.empty else "—"
    st.markdown(render_kpi_card("Avg Attendance", avg_a, "Filtered group"), unsafe_allow_html=True)
with k4:
    pass_p = f"{(filtered['result'] == 'Pass').mean() * 100:.1f}%" if not filtered.empty else "—"
    st.markdown(render_kpi_card("Pass Rate", pass_p, "Filtered group"), unsafe_allow_html=True)

st.write("")
st.dataframe(filtered, width="stretch", height=440)

if not filtered.empty:
    st.markdown('<div class="section-title">Export Filtered Records</div>', unsafe_allow_html=True)
    e1, e2, _ = st.columns([1, 1, 2])
    with e1:
        st.download_button(
            label="📥 Download Filtered CSV",
            data=dataframe_to_csv_bytes(filtered),
            file_name="filtered_student_records.csv",
            mime="text/csv",
            width="stretch",
        )
    with e2:
        st.download_button(
            label="📊 Download Filtered Excel (.xlsx)",
            data=dataframe_to_excel_bytes(filtered, default_sheet_name="Student Records"),
            file_name="filtered_student_records.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
