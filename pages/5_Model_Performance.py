"""Model Performance Page - Metrics, comparison charts, confusion matrices, exports."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.prediction import load_metadata
from src.report_generator import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    generate_evaluation_pdf_bytes,
)
from src.ui import render_kpi_card, render_page_header, render_sidebar, setup_page

setup_page(title="Model Performance | Student Performance Prediction", icon="🤖")
render_sidebar()

render_page_header(
    "🤖 Model Performance & Validation Report",
    "Transparent evaluation using held-out test sets, cross-validation, stratification, and leakage-free Scikit-learn Pipelines.",
)

metadata = load_metadata()
if not metadata:
    st.error("No trained model metadata found. Run `python src/model_training.py` first.")
    st.stop()

tasks = metadata["tasks"]
reg = tasks["score_regression"]
perf = tasks["performance_classification"]
res = tasks["result_classification"]

# Summary KPIs
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        render_kpi_card("Dataset Records", f"{metadata['dataset_rows']:,}", f"random_state = {metadata['random_state']}"),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        render_kpi_card("Train / Test Split", f"{metadata['train_size']} / {metadata['test_size']}", "80% train / 20% test"),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        render_kpi_card("Best Score Model", reg["best_model"].replace(" Regressor", ""), f"Test R² = {reg['best_metrics']['r2']:.4f}"),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        render_kpi_card("Best Level Model", perf["best_model"].replace(" Classifier", ""), f"Bal Acc = {perf['best_metrics']['balanced_accuracy']:.4f}"),
        unsafe_allow_html=True,
    )

st.write("")
st.caption(
    f"Last trained: **{metadata['trained_at']}** | "
    f"Excluded leakage columns: `{', '.join(metadata['excluded_columns'])}`"
)

# Download Evaluation Reports
reg_df = pd.DataFrame(reg["model_comparison"])
perf_df = pd.DataFrame(perf["model_comparison"])
res_df = pd.DataFrame(res["model_comparison"])

d1, d2, d3 = st.columns(3)
with d1:
    st.download_button(
        "📄 Download Evaluation Report (PDF)",
        data=generate_evaluation_pdf_bytes(metadata),
        file_name="model_evaluation_report.pdf",
        mime="application/pdf",
        width="stretch",
        type="primary",
    )
with d2:
    st.download_button(
        "📊 Download Metrics Workbook (Excel)",
        data=dataframe_to_excel_bytes(
            {
                "Score_Regression": reg_df,
                "Performance_Level": perf_df,
                "Pass_Fail": res_df,
            }
        ),
        file_name="model_evaluation_metrics.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
with d3:
    combined_csv = pd.concat(
        [
            reg_df.assign(task="final_score_regression"),
            perf_df.assign(task="performance_level_classification"),
            res_df.assign(task="result_classification"),
        ],
        ignore_index=True,
    )
    st.download_button(
        "📥 Download Metrics (CSV)",
        data=dataframe_to_csv_bytes(combined_csv),
        file_name="model_evaluation_metrics.csv",
        mime="text/csv",
        width="stretch",
    )

# Tabs for the 3 prediction tasks
tab_reg, tab_perf, tab_res = st.tabs(
    [
        "A. Final Score (Regression)",
        "B. Performance Level (Classification)",
        "C. Pass / Fail (Classification)",
    ]
)

with tab_reg:
    st.markdown(
        f"**Selected Best Model:** `{reg['best_model']}`  \n"
        f"**Selection Criterion:** {reg['selection_metric']} (chosen using training CV, never training accuracy)"
    )
    st.dataframe(
        reg_df[["model_name", "cv_r2_mean", "cv_rmse_mean", "mae", "mse", "rmse", "r2", "train_r2"]],
        width="stretch",
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_comp = px.bar(
            reg_df,
            x="model_name",
            y=["cv_r2_mean", "r2"],
            barmode="group",
            title="Regression Model Comparison (CV R² vs Test R²)",
            labels={"value": "R² Score", "model_name": "Model", "variable": "Metric"},
            color_discrete_sequence=["#60a5fa", "#1e3a8a"],
        )
        fig_comp.update_layout(height=360, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_comp, width="stretch")

    with c2:
        actual = reg["y_test"]
        predicted = reg["y_pred_test"]
        min_v = min(min(actual), min(predicted))
        max_v = max(max(actual), max(predicted))
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=actual,
                y=predicted,
                mode="markers",
                name="Test Predictions",
                marker=dict(color="#1d4ed8", size=7, opacity=0.72),
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#dc2626", dash="dash"),
            )
        )
        fig_avp.update_layout(
            title=f"Actual vs Predicted Final Score ({reg['best_model']})",
            xaxis_title="Actual Final Score",
            yaxis_title="Predicted Final Score",
            height=360,
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig_avp, width="stretch")

    # Residual chart
    residuals = [a - p for a, p in zip(actual, predicted)]
    fig_resid = px.histogram(
        x=residuals,
        nbins=25,
        title="Residual Error Distribution (Actual − Predicted)",
        labels={"x": "Residual (points)"},
        color_discrete_sequence=["#0284c7"],
    )
    fig_resid.update_layout(height=280, plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_resid, width="stretch")

with tab_perf:
    st.markdown(
        f"**Selected Best Model:** `{perf['best_model']}`  \n"
        f"**Selection Criterion:** {perf['selection_metric']}  \n"
        f"**Imbalance Handling:** {perf['class_imbalance_handling']}"
    )
    st.warning(
        "**Class Distribution Note:** The uploaded dataset is imbalanced across performance levels "
        f"(`{perf['class_distribution_full']}`). `Excellent` and `At Risk` each have very few records, "
        "so we use stratified splits, balanced class/sample weights, and report macro F1 and balanced "
        "accuracy alongside standard accuracy."
    )
    st.dataframe(
        perf_df[
            [
                "model_name",
                "cv_f1_macro",
                "cv_balanced_accuracy",
                "accuracy",
                "balanced_accuracy",
                "precision_weighted",
                "recall_weighted",
                "f1_weighted",
                "f1_macro",
            ]
        ],
        width="stretch",
    )

    c1, c2 = st.columns(2)
    with c1:
        labels = perf["labels"]
        cm = perf["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Predicted Label", "y": "Actual Label", "color": "Count"},
            title=f"Confusion Matrix — {perf['best_model']}",
        )
        fig_cm.update_layout(height=380, paper_bgcolor="white")
        st.plotly_chart(fig_cm, width="stretch")

    with c2:
        fig_pc = px.bar(
            perf_df,
            x="model_name",
            y=["accuracy", "balanced_accuracy", "f1_weighted", "f1_macro"],
            barmode="group",
            title="Performance Level Model Comparison (Test Set)",
            labels={"value": "Score", "model_name": "Model", "variable": "Metric"},
            color_discrete_sequence=["#1e3a8a", "#0284c7", "#38bdf8", "#93c5fd"],
        )
        fig_pc.update_layout(height=380, yaxis_range=[0, 1.05], plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_pc, width="stretch")

    with st.expander("View Full Classification Report (Per-Class Precision / Recall / F1)"):
        cr_df = pd.DataFrame(perf["classification_report"]).T.round(4)
        st.dataframe(cr_df, width="stretch")

    # Show class distribution table
    dist_df = pd.DataFrame(
        [
            {
                "Class": lbl,
                "Full Dataset": perf["class_distribution_full"].get(lbl, 0),
                "Train Split": perf["class_distribution_train"].get(lbl, 0),
                "Test Split": perf["class_distribution_test"].get(lbl, 0),
            }
            for lbl in perf["labels"]
        ]
    )
    st.markdown("**Class Distribution Across Splits**")
    st.dataframe(dist_df, width="stretch")

with tab_res:
    st.markdown(
        f"**Selected Best Model:** `{res['best_model']}`  \n"
        f"**Selection Criterion:** {res['selection_metric']}  \n"
        f"**Imbalance Handling:** {res['class_imbalance_handling']}"
    )
    st.warning(
        "**Severe Class Imbalance Alert:** In the uploaded dataset, `Pass` and `Fail` are distributed as "
        f"`{res['class_distribution_full']}`. A naive model predicting only `Pass` would achieve high raw "
        "accuracy while missing every student who needs support. Therefore, models are trained with balanced "
        "weights and compared using **Macro F1** and **Balanced Accuracy**."
    )
    st.dataframe(
        res_df[
            [
                "model_name",
                "cv_f1_macro",
                "cv_balanced_accuracy",
                "accuracy",
                "balanced_accuracy",
                "precision_weighted",
                "recall_weighted",
                "f1_weighted",
                "f1_macro",
            ]
        ],
        width="stretch",
    )

    c1, c2 = st.columns(2)
    with c1:
        labels = res["labels"]
        cm = res["confusion_matrix"]
        fig_cm2 = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Predicted Result", "y": "Actual Result", "color": "Count"},
            title=f"Confusion Matrix — {res['best_model']}",
        )
        fig_cm2.update_layout(height=360, paper_bgcolor="white")
        st.plotly_chart(fig_cm2, width="stretch")

    with c2:
        fig_rc = px.bar(
            res_df,
            x="model_name",
            y=["accuracy", "balanced_accuracy", "f1_macro"],
            barmode="group",
            title="Pass/Fail Model Comparison (Test Set)",
            labels={"value": "Score", "model_name": "Model", "variable": "Metric"},
            color_discrete_sequence=["#1e3a8a", "#0284c7", "#60a5fa"],
        )
        fig_rc.update_layout(height=360, yaxis_range=[0, 1.05], plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_rc, width="stretch")

    with st.expander("View Full Pass/Fail Classification Report"):
        cr_df2 = pd.DataFrame(res["classification_report"]).T.round(4)
        st.dataframe(cr_df2, width="stretch")
