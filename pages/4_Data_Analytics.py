"""Data Analytics Page - Correlation heatmap, feature importance, factor deep dives."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

from src.data_preprocessing import NUMERIC_FEATURES, PERFORMANCE_DISPLAY_ORDER, TARGET_SCORE
from src.prediction import load_metadata
from src.ui import BLUE_PALETTE, LEVEL_COLORS, render_page_header, render_sidebar, setup_page

setup_page(title="Data Analytics | Student Performance Prediction", icon="🔍")
raw_df, df, source_name = render_sidebar()
metadata = load_metadata()

render_page_header(
    "🔍 Advanced Data Analytics & Insights",
    f"Explore correlations, feature associations, and academic factor trends in {source_name}.",
)

# 1. Correlation Heatmap (Seaborn / Matplotlib)
st.markdown('<div class="section-title">Numeric Correlation Heatmap</div>', unsafe_allow_html=True)
corr_cols = NUMERIC_FEATURES + [TARGET_SCORE]
corr_matrix = df[corr_cols].corr()

short_names = {
    "age": "Age",
    "class_grade": "Grade",
    "study_hours_per_day": "Study Hrs/Day",
    "attendance_percentage": "Attendance %",
    "previous_exam_score": "Prev Score",
    "assignment_completion_percentage": "Assignments %",
    "class_participation_score_1_to_10": "Participation",
    "revision_days_per_week": "Revision Days",
    "sleep_hours_per_day": "Sleep Hrs",
    "extracurricular_hours_per_week": "Extracurr Hrs",
    "final_score": "Final Score",
}
corr_display = corr_matrix.rename(index=short_names, columns=short_names)

hm_col1, hm_col2 = st.columns([1.45, 0.9])
with hm_col1:
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    fig.patch.set_facecolor("white")
    sns.heatmap(
        corr_display,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        center=0,
        linewidths=0.6,
        linecolor="#e2e8f0",
        cbar_kws={"shrink": 0.85},
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix", fontsize=12, fontweight="bold", color="#1e3a8a", pad=12)
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with hm_col2:
    target_corr = (
        corr_matrix[TARGET_SCORE]
        .drop(TARGET_SCORE)
        .sort_values(ascending=True)
        .reset_index()
    )
    target_corr.columns = ["Feature", "Correlation"]
    target_corr["Feature"] = target_corr["Feature"].map(short_names)
    fig_tc = px.bar(
        target_corr,
        x="Correlation",
        y="Feature",
        orientation="h",
        title="Correlation with Final Score",
        color="Correlation",
        color_continuous_scale="Blues",
    )
    fig_tc.update_layout(
        height=440,
        margin=dict(t=50, b=20, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_tc, width="stretch")

# 2. Permutation Feature Importance
st.markdown('<div class="section-title">Feature Importance (Model Associations)</div>', unsafe_allow_html=True)
if metadata:
    reg_task = metadata["tasks"]["score_regression"]
    imp_choice = st.radio(
        "Select Model for Permutation Feature Importance",
        options=[
            f"Best Regression Model ({reg_task['best_model']})",
            "Random Forest Regressor",
        ],
        horizontal=True,
    )
    imp_records = (
        reg_task["feature_importance"]
        if imp_choice.startswith("Best")
        else reg_task.get("rf_feature_importance", reg_task["feature_importance"])
    )
    imp_df = pd.DataFrame(imp_records).sort_values("importance_mean", ascending=True)
    fig_imp = px.bar(
        imp_df,
        x="importance_mean",
        y="feature",
        error_x="importance_std",
        orientation="h",
        title=f"Permutation Feature Importance (R² Drop on Test Set)",
        labels={"importance_mean": "Mean Importance (R² drop)", "feature": "Input Feature"},
        color="importance_mean",
        color_continuous_scale="Blues",
    )
    fig_imp.update_layout(
        height=420,
        margin=dict(t=50, b=30, l=20, r=20),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_imp, width="stretch")
    st.info(
        "**Important Interpretation Note:** Feature importance measures how strongly each "
        "variable is associated with the trained model's predictions on held-out data. "
        "It reflects **statistical associations, not proof of causation**."
    )
else:
    st.warning("Train models first (`python src/model_training.py`) to view permutation feature importance.")

# 3. Factor Deep-Dive Analyses
st.markdown('<div class="section-title">Academic Factor Deep-Dives</div>', unsafe_allow_html=True)
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Study Hours",
        "Attendance",
        "Previous Exam",
        "Assignments",
        "Subject Stream & Level",
    ]
)

with tab1:
    tmp = df.copy()
    tmp["study_band"] = pd.cut(
        tmp["study_hours_per_day"],
        bins=[-0.1, 1.5, 3.0, 4.5, 16.0],
        labels=["0–1.5 hrs", "1.5–3.0 hrs", "3.0–4.5 hrs", "4.5+ hrs"],
    )
    band_df = tmp.groupby("study_band", observed=False)["final_score"].agg(["count", "mean"]).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        fig_sb = px.bar(
            band_df,
            x="study_band",
            y="mean",
            text=band_df["mean"].round(1),
            title="Average Final Score by Daily Study Hours",
            labels={"study_band": "Study Hours Band", "mean": "Avg Final Score"},
            color_discrete_sequence=["#1d4ed8"],
        )
        fig_sb.update_traces(textposition="outside")
        fig_sb.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_sb, width="stretch")
    with c2:
        fig_sbox = px.box(
            tmp,
            x="study_band",
            y="final_score",
            title="Score Spread Across Study Hours Bands",
            color_discrete_sequence=["#0284c7"],
        )
        fig_sbox.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_sbox, width="stretch")

with tab2:
    tmp = df.copy()
    tmp["att_band"] = pd.cut(
        tmp["attendance_percentage"],
        bins=[-0.1, 65, 75, 85, 95, 100.1],
        labels=["<65%", "65–75%", "75–85%", "85–95%", "95–100%"],
    )
    att_df = tmp.groupby("att_band", observed=False)["final_score"].agg(["count", "mean"]).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        fig_ab = px.bar(
            att_df,
            x="att_band",
            y="mean",
            text=att_df["mean"].round(1),
            title="Average Final Score by Attendance Band",
            labels={"att_band": "Attendance Band", "mean": "Avg Final Score"},
            color_discrete_sequence=["#0284c7"],
        )
        fig_ab.update_traces(textposition="outside")
        fig_ab.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_ab, width="stretch")
    with c2:
        fig_as = px.scatter(
            tmp,
            x="attendance_percentage",
            y="final_score",
            color="performance_level",
            color_discrete_map=LEVEL_COLORS,
            opacity=0.68,
            title="Attendance vs Final Score",
        )
        fig_as.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_as, width="stretch")

with tab3:
    tmp = df.copy()
    tmp["score_delta"] = tmp["final_score"] - tmp["previous_exam_score"]
    c1, c2 = st.columns(2)
    with c1:
        fig_ps = px.scatter(
            tmp,
            x="previous_exam_score",
            y="final_score",
            color="subject_stream",
            color_discrete_sequence=BLUE_PALETTE,
            opacity=0.68,
            title="Previous Exam Score vs Final Score by Stream",
        )
        fig_ps.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_ps, width="stretch")
    with c2:
        fig_dl = px.histogram(
            tmp,
            x="score_delta",
            nbins=25,
            title="Score Change (Final Score − Previous Exam Score)",
            color_discrete_sequence=["#2563eb"],
        )
        fig_dl.update_layout(height=350, xaxis_title="Score Change", plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_dl, width="stretch")

with tab4:
    tmp = df.copy()
    tmp["asg_band"] = pd.cut(
        tmp["assignment_completion_percentage"],
        bins=[-0.1, 50, 70, 85, 100.1],
        labels=["30–50%", "50–70%", "70–85%", "85–100%"],
    )
    asg_df = tmp.groupby("asg_band", observed=False)["final_score"].agg(["count", "mean"]).reset_index()
    c1, c2 = st.columns(2)
    with c1:
        fig_asg = px.bar(
            asg_df,
            x="asg_band",
            y="mean",
            text=asg_df["mean"].round(1),
            title="Average Final Score by Assignment Completion",
            color_discrete_sequence=["#1e3a8a"],
        )
        fig_asg.update_traces(textposition="outside")
        fig_asg.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_asg, width="stretch")
    with c2:
        fig_asgb = px.box(
            tmp,
            x="asg_band",
            y="final_score",
            title="Score Distribution by Assignment Completion",
            color_discrete_sequence=["#38bdf8"],
        )
        fig_asgb.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_asgb, width="stretch")

with tab5:
    c1, c2 = st.columns(2)
    with c1:
        fig_sbx = px.box(
            df,
            x="subject_stream",
            y="final_score",
            color="subject_stream",
            color_discrete_sequence=BLUE_PALETTE,
            title="Final Score Distribution by Subject Stream",
        )
        fig_sbx.update_layout(height=350, showlegend=False, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_sbx, width="stretch")
    with c2:
        ctab = pd.crosstab(df["subject_stream"], df["performance_level"], normalize="index") * 100
        ctab = ctab[[c for c in PERFORMANCE_DISPLAY_ORDER if c in ctab.columns]].reset_index()
        ctab_melt = ctab.melt(id_vars="subject_stream", var_name="Performance Level", value_name="Share (%)")
        fig_stack = px.bar(
            ctab_melt,
            x="subject_stream",
            y="Share (%)",
            color="Performance Level",
            color_discrete_map=LEVEL_COLORS,
            title="Performance Level Mix by Subject Stream (%)",
        )
        fig_stack.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_stack, width="stretch")
