"""Prediction Page - Interactive ML prediction form, gauge, recommendations, PDF export."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_preprocessing import DEFAULT_BINARY_OPTIONS, DEFAULT_STREAM_OPTIONS
from src.database import fetch_prediction_history, log_prediction
from src.prediction import models_exist, predict_student_performance
from src.recommendation import generate_recommendations
from src.report_generator import generate_student_pdf_bytes
from src.ui import LEVEL_COLORS, render_page_header, render_sidebar, setup_page

setup_page(title="Prediction | Student Performance Prediction", icon="🎯")
raw_df, df, source_name = render_sidebar()

render_page_header(
    "🎯 Student Performance Prediction",
    "Enter pre-exam student attributes to run live ML model inference, get supportive guidance, and download a PDF report.",
)

if not models_exist():
    st.error(
        "Trained model files were not found in `models/`. "
        "Please run `python src/model_training.py` first."
    )
    st.stop()

stream_options = sorted(df["subject_stream"].dropna().unique().tolist()) or DEFAULT_STREAM_OPTIONS

with st.form("prediction_form"):
    st.markdown('<div class="section-title">Student Profile & Academic Habits</div>', unsafe_allow_html=True)
    r0c1, r0c2, r0c3 = st.columns(3)
    student_label = r0c1.text_input("Student Name / ID (Optional, for report)", value="New Student")
    age = r0c2.number_input("Student Age", min_value=10, max_value=25, value=16, step=1)
    class_grade = r0c3.selectbox("Class Grade", options=[9, 10, 11, 12], index=1)

    r1c1, r1c2, r1c3 = st.columns(3)
    subject_stream = r1c1.selectbox("Subject Stream", options=stream_options)
    study_hours = r1c2.number_input(
        "Study Hours Per Day", min_value=0.0, max_value=16.0, value=3.0, step=0.1
    )
    attendance = r1c3.number_input(
        "Attendance Percentage (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.5
    )

    r2c1, r2c2, r2c3 = st.columns(3)
    prev_score = r2c1.number_input(
        "Previous Exam Score (0–100)", min_value=0.0, max_value=100.0, value=68.0, step=0.5
    )
    assignment_pct = r2c2.number_input(
        "Assignment Completion Percentage (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0
    )
    participation = r2c3.slider(
        "Class Participation Score (1–10)", min_value=1, max_value=10, value=6, step=1
    )

    r3c1, r3c2, r3c3 = st.columns(3)
    revision_days = r3c1.slider("Revision Days Per Week", min_value=0, max_value=7, value=4, step=1)
    sleep_hours = r3c2.number_input(
        "Sleep Hours Per Day", min_value=0.0, max_value=16.0, value=7.2, step=0.1
    )
    extra_hours = r3c3.number_input(
        "Extracurricular Hours Per Week", min_value=0.0, max_value=40.0, value=3.0, step=0.5
    )

    r4c1, r4c2, _ = st.columns(3)
    internet_access = r4c1.selectbox("Internet Access", options=DEFAULT_BINARY_OPTIONS, index=0)
    extra_tuition = r4c2.selectbox("Extra Tuition", options=DEFAULT_BINARY_OPTIONS, index=1)

    save_to_db = st.checkbox("Save this prediction to SQLite history database", value=True)
    submitted = st.form_submit_button("PREDICT STUDENT PERFORMANCE", type="primary", width="stretch")

if submitted:
    student_input = {
        "age": age,
        "class_grade": class_grade,
        "subject_stream": subject_stream,
        "study_hours_per_day": study_hours,
        "attendance_percentage": attendance,
        "previous_exam_score": prev_score,
        "assignment_completion_percentage": assignment_pct,
        "class_participation_score_1_to_10": participation,
        "revision_days_per_week": revision_days,
        "sleep_hours_per_day": sleep_hours,
        "extracurricular_hours_per_week": extra_hours,
        "internet_access": internet_access,
        "extra_tuition": extra_tuition,
    }
    with st.spinner("Running trained ML models..."):
        try:
            prediction = predict_student_performance(student_input)
            recommendations = generate_recommendations(
                student_input,
                prediction["predicted_final_score"],
                prediction["predicted_performance_level"],
                prediction["predicted_result"],
            )
            if save_to_db:
                log_prediction(
                    student_input,
                    prediction,
                    student_label=student_label.strip() or "Anonymous Student",
                )
            st.session_state["last_prediction_bundle"] = {
                "student_label": student_label.strip() or "Student",
                "student_input": student_input,
                "prediction": prediction,
                "recommendations": recommendations,
            }
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

bundle = st.session_state.get("last_prediction_bundle")
if bundle:
    pred = bundle["prediction"]
    recs = bundle["recommendations"]
    score_val = pred["predicted_final_score"]
    level_val = pred["predicted_performance_level"]
    result_val = pred["predicted_result"]
    interval = pred.get("score_interval")

    st.markdown('<div class="section-title">Prediction Results</div>', unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)
    with p1:
        sub_txt = (
            f"Est. range: {interval[0]:.1f}–{interval[1]:.1f} (± test RMSE {pred['score_rmse']:.1f})"
            if interval
            else "Regression model estimate"
        )
        st.markdown(
            f'<div class="pred-card blue">'
            f'<div class="pred-title">Predicted Final Score</div>'
            f'<div class="pred-main">{score_val:.1f} / 100</div>'
            f'<div class="pred-note">{sub_txt}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with p2:
        lvl_conf = pred.get("level_confidence")
        conf_txt = f"Model class probability: {lvl_conf * 100:.1f}%" if lvl_conf is not None else "Classifier output"
        st.markdown(
            f'<div class="pred-card teal">'
            f'<div class="pred-title">Predicted Performance Level</div>'
            f'<div class="pred-main">{level_val}</div>'
            f'<div class="pred-note">{conf_txt}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with p3:
        res_conf = pred.get("result_confidence")
        res_style = "green" if result_val == "Pass" else "amber"
        res_txt = f"Model class probability: {res_conf * 100:.1f}%" if res_conf is not None else "Classifier output"
        st.markdown(
            f'<div class="pred-card {res_style}">'
            f'<div class="pred-title">Predicted Pass / Fail Result</div>'
            f'<div class="pred-main">{result_val}</div>'
            f'<div class="pred-note">{res_txt}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Visual Score Gauge + Class Probabilities
    g1, g2 = st.columns([1.15, 1.0])
    with g1:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score_val,
                number={"suffix": " / 100", "font": {"color": "#1e3a8a", "size": 34}},
                title={"text": "Predicted Final Score Indicator", "font": {"size": 16, "color": "#0f172a"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#1d4ed8"},
                    "bgcolor": "white",
                    "steps": [
                        {"range": [0, 40], "color": "#fee2e2"},
                        {"range": [40, 55], "color": "#fef3c7"},
                        {"range": [55, 65], "color": "#e0f2fe"},
                        {"range": [65, 80], "color": "#dbeafe"},
                        {"range": [80, 100], "color": "#d1fae5"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(height=300, margin=dict(t=45, b=10, l=25, r=25), paper_bgcolor="white")
        st.plotly_chart(fig_gauge, width="stretch")

    with g2:
        if pred.get("level_probabilities"):
            prob_df = pd.DataFrame(
                [
                    {"Performance Level": k, "Probability (%)": round(v * 100, 1)}
                    for k, v in pred["level_probabilities"].items()
                ]
            ).sort_values("Probability (%)", ascending=True)
            fig_prob = go.Figure(
                go.Bar(
                    x=prob_df["Probability (%)"],
                    y=prob_df["Performance Level"],
                    orientation="h",
                    marker_color=[LEVEL_COLORS.get(lbl, "#1d4ed8") for lbl in prob_df["Performance Level"]],
                    text=[f"{v:.1f}%" for v in prob_df["Probability (%)"]],
                    textposition="outside",
                )
            )
            fig_prob.update_layout(
                title="Performance Level Class Probabilities",
                xaxis_range=[0, 105],
                height=300,
                margin=dict(t=45, b=20, l=20, r=20),
                plot_bgcolor="white",
                paper_bgcolor="white",
            )
            st.plotly_chart(fig_prob, width="stretch")

    st.caption(
        f"Models used — Score: **{pred['model_info']['score_model']}** | "
        f"Level: **{pred['model_info']['performance_model']}** | "
        f"Result: **{pred['model_info']['result_model']}** | "
        "Note: Because rare classes (`Excellent`, `At Risk`, `Fail`) are heavily imbalanced in the dataset, "
        "class probabilities reflect model uncertainty and should support—not replace—educator judgment."
    )

    # Recommendations
    st.markdown('<div class="section-title">Personalized Learning Recommendations</div>', unsafe_allow_html=True)
    for rec in recs:
        cls = "priority-high" if rec["priority"] == "high" else ("priority-positive" if rec["priority"] == "positive" else "")
        st.markdown(
            f'<div class="rec-card {cls}">'
            f'<div class="rec-title">{rec["category"]}: {rec["title"]}</div>'
            f'<p class="rec-body">{rec["advice"]}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # PDF Report Download
    pdf_bytes = generate_student_pdf_bytes(
        student_label=bundle["student_label"],
        student_input=bundle["student_input"],
        prediction=pred,
        recommendations=recs,
        save_to_reports=False,
    )
    st.download_button(
        label="📄 Download Student Prediction Report (PDF)",
        data=pdf_bytes,
        file_name=f"student_report_{bundle['student_label'].replace(' ', '_')}.pdf",
        mime="application/pdf",
        type="primary",
    )

# Recent history from SQLite
with st.expander("Recent Predictions Saved in SQLite Database"):
    hist_df = fetch_prediction_history(limit=25)
    if hist_df.empty:
        st.info("No predictions saved yet. Submit the form above to record one.")
    else:
        show_cols = [
            "created_at",
            "student_label",
            "class_grade",
            "subject_stream",
            "previous_exam_score",
            "attendance_percentage",
            "predicted_final_score",
            "predicted_performance_level",
            "predicted_result",
        ]
        st.dataframe(hist_df[show_cols], width="stretch")
