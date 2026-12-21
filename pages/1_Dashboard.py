"""Dashboard Page - Overview KPIs and interactive visualizations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_preprocessing import PERFORMANCE_DISPLAY_ORDER, get_dataset_summary_stats
from src.ui import (
    BLUE_PALETTE,
    LEVEL_COLORS,
    RESULT_COLORS,
    render_kpi_card,
    render_page_header,
    render_sidebar,
    setup_page,
)

setup_page(title="Dashboard | Student Performance Prediction", icon="📊")
raw_df, df, source_name = render_sidebar()

render_page_header(
    "📊 Academic Analytics Dashboard",
    f"Live overview computed directly from the uploaded dataset ({source_name}, {len(df):,} records).",
)

# Optional quick filter bar on dashboard
with st.expander("Filter Dashboard View (Optional)", expanded=False):
    f1, f2, f3 = st.columns(3)
    grades = sorted(df["class_grade"].unique().tolist())
    streams = sorted(df["subject_stream"].unique().tolist())
    levels = [l for l in PERFORMANCE_DISPLAY_ORDER if l in set(df["performance_level"])]
    sel_grades = f1.multiselect("Class Grade", grades, default=grades)
    sel_streams = f2.multiselect("Subject Stream", streams, default=streams)
    sel_levels = f3.multiselect("Performance Level", levels, default=levels)

filtered = df[
    df["class_grade"].isin(sel_grades)
    & df["subject_stream"].isin(sel_streams)
    & df["performance_level"].isin(sel_levels)
].copy()

if filtered.empty:
    st.warning("No records match the current filters. Please broaden your selection.")
    st.stop()

stats = get_dataset_summary_stats(filtered)

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
kpi_items = [
    ("Total Students", f"{stats['total_students']:,}", f"Filtered from {len(df):,}"),
    ("Avg Previous Score", f"{stats['avg_previous_score']:.1f}", "Out of 100"),
    ("Avg Attendance", f"{stats['avg_attendance']:.1f}%", "Mean attendance"),
    ("Avg Study Hours", f"{stats['avg_study_hours']:.2f} h", "Hours per day"),
    ("Avg Assignments", f"{stats['avg_assignment_completion']:.1f}%", "Completion rate"),
]
for col, (label, val, sub) in zip([k1, k2, k3, k4, k5], kpi_items):
    with col:
        st.markdown(render_kpi_card(label, val, sub), unsafe_allow_html=True)

st.write("")

# Row 1: Performance Level Pie + Pass/Fail Distribution
c1, c2 = st.columns(2)
with c1:
    level_counts = (
        filtered["performance_level"]
        .value_counts()
        .reindex(PERFORMANCE_DISPLAY_ORDER, fill_value=0)
        .reset_index()
    )
    level_counts.columns = ["performance_level", "count"]
    level_counts = level_counts[level_counts["count"] > 0]
    fig_pie = px.pie(
        level_counts,
        names="performance_level",
        values="count",
        title="Performance Level Distribution",
        hole=0.45,
        color="performance_level",
        color_discrete_map=LEVEL_COLORS,
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(height=360, margin=dict(t=50, b=20, l=20, r=20), paper_bgcolor="white")
    st.plotly_chart(fig_pie, width="stretch")

with c2:
    res_counts = filtered["result"].value_counts().reset_index()
    res_counts.columns = ["result", "count"]
    fig_res = px.bar(
        res_counts,
        x="result",
        y="count",
        color="result",
        text="count",
        title="Pass / Fail Distribution",
        color_discrete_map=RESULT_COLORS,
    )
    fig_res.update_traces(textposition="outside")
    fig_res.update_layout(
        height=360,
        showlegend=False,
        xaxis_title="Result",
        yaxis_title="Number of Students",
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_res, width="stretch")

# Row 2: Final Score Distribution + Attendance Distribution
c3, c4 = st.columns(2)
with c3:
    fig_score = px.histogram(
        filtered,
        x="final_score",
        nbins=25,
        marginal="box",
        title="Student Final Score Distribution",
        color_discrete_sequence=["#1d4ed8"],
    )
    fig_score.update_layout(
        height=360,
        xaxis_title="Final Score",
        yaxis_title="Student Count",
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_score, width="stretch")

with c4:
    fig_att = px.histogram(
        filtered,
        x="attendance_percentage",
        nbins=25,
        marginal="box",
        title="Attendance Percentage Distribution",
        color_discrete_sequence=["#0284c7"],
    )
    fig_att.update_layout(
        height=360,
        xaxis_title="Attendance (%)",
        yaxis_title="Student Count",
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_att, width="stretch")

# Row 3: Study Hours vs Final Score + Previous Exam Score vs Final Score
c5, c6 = st.columns(2)
with c5:
    fig_study = px.scatter(
        filtered,
        x="study_hours_per_day",
        y="final_score",
        color="performance_level",
        color_discrete_map=LEVEL_COLORS,
        category_orders={"performance_level": PERFORMANCE_DISPLAY_ORDER},
        opacity=0.72,
        title="Study Hours Per Day vs Final Score",
        hover_data=["student_id", "subject_stream", "attendance_percentage"],
    )
    fig_study.update_layout(
        height=380,
        xaxis_title="Study Hours / Day",
        yaxis_title="Final Score",
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_study, width="stretch")

with c6:
    fig_prev = px.scatter(
        filtered,
        x="previous_exam_score",
        y="final_score",
        color="performance_level",
        color_discrete_map=LEVEL_COLORS,
        category_orders={"performance_level": PERFORMANCE_DISPLAY_ORDER},
        opacity=0.72,
        title="Previous Exam Score vs Final Score",
        hover_data=["student_id", "class_grade", "study_hours_per_day"],
    )
    fig_prev.update_layout(
        height=380,
        xaxis_title="Previous Exam Score",
        yaxis_title="Final Score",
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_prev, width="stretch")

# Row 4: Subject Stream Distribution & Comparison + Class-wise Performance
c7, c8 = st.columns(2)
with c7:
    stream_summary = (
        filtered.groupby("subject_stream", as_index=False)
        .agg(
            students=("student_id", "count"),
            avg_final=("final_score", "mean"),
            avg_previous=("previous_exam_score", "mean"),
        )
        .sort_values("avg_final", ascending=False)
    )
    fig_stream = px.bar(
        stream_summary,
        x="subject_stream",
        y=["avg_previous", "avg_final"],
        barmode="group",
        title="Subject Stream Comparison (Avg Previous vs Final Score)",
        labels={"value": "Average Score", "subject_stream": "Subject Stream", "variable": "Metric"},
        color_discrete_sequence=["#60a5fa", "#1e3a8a"],
    )
    fig_stream.update_layout(
        height=360,
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_stream, width="stretch")

with c8:
    grade_summary = (
        filtered.groupby("class_grade", as_index=False)
        .agg(
            students=("student_id", "count"),
            avg_final=("final_score", "mean"),
            avg_attendance=("attendance_percentage", "mean"),
        )
        .sort_values("class_grade")
    )
    grade_summary["class_label"] = "Grade " + grade_summary["class_grade"].astype(str)
    fig_grade = px.bar(
        grade_summary,
        x="class_label",
        y="avg_final",
        color="class_label",
        text=grade_summary["avg_final"].round(1),
        title="Class-wise Average Final Score",
        color_discrete_sequence=BLUE_PALETTE,
    )
    fig_grade.update_traces(textposition="outside")
    fig_grade.update_layout(
        height=360,
        showlegend=False,
        xaxis_title="Class Grade",
        yaxis_title="Average Final Score",
        yaxis_range=[0, max(100, float(grade_summary["avg_final"].max()) + 12)],
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_grade, width="stretch")

# Row 5: Stream & Grade counts
c9, c10 = st.columns(2)
with c9:
    stream_cnt = filtered["subject_stream"].value_counts().reset_index()
    stream_cnt.columns = ["subject_stream", "students"]
    fig_scnt = px.pie(
        stream_cnt,
        names="subject_stream",
        values="students",
        title="Subject Stream Distribution",
        hole=0.4,
        color_discrete_sequence=BLUE_PALETTE,
    )
    fig_scnt.update_traces(textposition="inside", textinfo="percent+label")
    fig_scnt.update_layout(height=320, margin=dict(t=50, b=20, l=20, r=20), paper_bgcolor="white")
    st.plotly_chart(fig_scnt, width="stretch")

with c10:
    grade_cnt = filtered["class_grade"].value_counts().sort_index().reset_index()
    grade_cnt.columns = ["class_grade", "students"]
    grade_cnt["class_grade"] = "Grade " + grade_cnt["class_grade"].astype(str)
    fig_gcnt = px.bar(
        grade_cnt,
        x="class_grade",
        y="students",
        text="students",
        title="Grade Distribution (Student Count)",
        color_discrete_sequence=["#2563eb"],
    )
    fig_gcnt.update_traces(textposition="outside")
    fig_gcnt.update_layout(
        height=320,
        xaxis_title="Class Grade",
        yaxis_title="Students",
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_gcnt, width="stretch")
