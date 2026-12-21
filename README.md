# Student Performance Prediction System

**AI-Powered Academic Analytics and Student Success Prediction**

A complete, end-to-end **B.Tech Computer Engineering** academic project built with **Python**, **Streamlit**, **Scikit-learn**, **Plotly**, **Seaborn/Matplotlib**, **SQLite**, **Joblib**, **OpenPyXL**, and **FPDF2**.

The application loads the real uploaded student dataset (`student_dataset.csv`), stores structured records and prediction logs in a separate SQLite database (`student_database.db`), trains leak-free Machine Learning pipelines for three prediction tasks, provides interactive analytics dashboards, generates supportive learning recommendations, and exports downloadable **PDF**, **CSV**, and **Excel** reports.

---

## 1. Problem Statement

Educational institutions collect rich pre-examination student data (study routines, attendance, previous exam scores, assignment completion, participation, and resource access), yet these signals are often reviewed only after final results are released. This project provides an interactive, transparent, and supportive analytics system that estimates student performance before the final examination so educators and learners can take timely, positive action.

---

## 2. Project Objectives

- Integrate and validate a real student dataset (`1,200` records, `17` columns) with missing-value, duplicate, and range checks.
- Maintain a separate SQLite database (`student_database.db`) storing student records, ML model run summaries, and logged prediction history.
- Prevent data leakage rigorously by excluding `student_id`, `final_score`, `performance_level`, and `result` from input features and fitting all preprocessing inside Scikit-learn `Pipeline` objects strictly on training splits.
- Train, cross-validate, compare, and persist models for:
  1. **Final Score Prediction (Regression)**
  2. **Performance Level Classification (5 classes)**
  3. **Pass / Fail Prediction (Binary Classification)**
- Provide an intuitive, responsive blue-and-white Streamlit dashboard with live visualizations, interactive predictions, student record management, analytics, and downloadable reports (PDF, CSV, Excel).
- Deliver supportive, practical, non-judgmental learning recommendations.

---

## 3. Technologies Used

| Category | Tools / Libraries |
| --- | --- |
| Language | Python 3.14 (compatible with Python 3.10+) |
| Web Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (`Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `SimpleImputer`, CV, Permutation Importance) |
| Visualization | Plotly, Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Database | SQLite (`student_database.db`) |
| Report Exports | FPDF2 (PDF), OpenPyXL (Excel `.xlsx`), CSV |
| Testing | Pytest |

---

## 4. Dataset Description

- **Source File:** `student_dataset.csv` (exact copy of the uploaded `student_performance_dataset.csv`)
- **Database File:** `student_database.db` (separate SQLite database with tables: `students`, `prediction_history`, `model_runs`)
- **Records:** `1,200` students | **Columns:** `17`
- **Data Quality:** `0` missing values, `0` exact duplicates, `0` duplicate student IDs

### Columns

| Column | Role | Description |
| --- | --- | --- |
| `student_id` | Identifier (Excluded from ML) | Unique student identifier (`STU0001`–`STU1200`) |
| `age` | Input Feature | Student age (13–18) |
| `class_grade` | Input Feature | Grade level (9, 10, 11, 12) |
| `subject_stream` | Input Feature | Science, Commerce, Arts, General |
| `study_hours_per_day` | Input Feature | Average daily study hours |
| `attendance_percentage` | Input Feature | Class attendance percentage (0–100) |
| `previous_exam_score` | Input Feature | Previous exam score (0–100) |
| `assignment_completion_percentage` | Input Feature | Assignment completion rate (0–100) |
| `class_participation_score_1_to_10` | Input Feature | Participation score (1–10) |
| `revision_days_per_week` | Input Feature | Revision days per week (0–7) |
| `sleep_hours_per_day` | Input Feature | Daily sleep hours |
| `extracurricular_hours_per_week` | Input Feature | Weekly extracurricular hours |
| `internet_access` | Input Feature | Yes / No |
| `extra_tuition` | Input Feature | Yes / No |
| `final_score` | Regression Target | Final examination score (0–100) |
| `performance_level` | Multi-class Target | Excellent, Good, Average, Needs Improvement, At Risk |
| `result` | Binary Target | Pass / Fail |

### Class Distributions (Actual Dataset)

- **Performance Level:** `Average`: 670 | `Good`: 290 | `Needs Improvement`: 212 | `Excellent`: 14 | `At Risk`: 14
- **Pass / Fail Result:** `Pass`: 1,186 (98.83%) | `Fail`: 14 (1.17%)

> **Imbalance Handling Note:** Because `Excellent`, `At Risk`, and `Fail` have only 14 records each, stratified splitting is used for classification and balanced class/sample weights are applied during training. Models are compared with **Macro F1** and **Balanced Accuracy** alongside standard Accuracy so minority-class detection is transparent.

---

## 5. System Architecture

```text
student_dataset.csv  ──┐
                       ├──► src/data_preprocessing.py (Schema & Range Checks, Leak-Free ColumnTransformer)
student_database.db  ◄─┘         │
  (students,                     ▼
   model_runs,          src/model_training.py (80/20 Split, Stratified CV, Balanced Weights)
   prediction_history)           │
                                 ├──► models/score_model.pkl
                                 ├──► models/performance_model.pkl
                                 ├──► models/result_model.pkl
                                 └──► models/metadata.json
                                           │
                                           ▼
                                   src/prediction.py + src/recommendation.py + src/report_generator.py
                                           │
                                           ▼
                                   Streamlit Multi-Page Web App (app.py + pages/1..5)
```

---

## 6. Model Evaluation Results (Actual Run)

- **Train / Test Split:** `960` train / `240` test (`80% / 20%`, `random_state=42`)
- **Leakage Prevention:** `student_id`, `final_score`, `performance_level`, and `result` excluded from `X`; preprocessing fit only on `X_train`.

### A. Final Score Prediction (Regression)

*Selection metric: 5-fold CV R² (higher is better)*

| Model | CV R² | Test R² | Test RMSE | Test MAE | Selected |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | **0.4031** | **0.4268** | **7.7483** | **6.2781** | **Best** |
| Gradient Boosting Regressor | 0.3604 | 0.3997 | 7.9292 | 6.4311 | — |
| Random Forest Regressor | 0.3432 | 0.3931 | 7.9731 | 6.5179 | — |
| Decision Tree Regressor | 0.1374 | 0.1992 | 9.1586 | 7.4635 | — |

### B. Performance Level Prediction (Classification)

*Selection metric: 5-fold Stratified CV Macro F1 (imbalance-aware)*

| Model | CV Macro F1 | Test Acc | Test Balanced Acc | Test F1 (Weighted) | Test F1 (Macro) | Selected |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.3021** | 0.4167 | **0.4193** | 0.4327 | 0.3118 | **Best** |
| Random Forest Classifier | 0.2687 | 0.5958 | 0.3107 | 0.5758 | 0.3234 | — |
| Decision Tree Classifier | 0.2613 | 0.4208 | 0.2670 | 0.4426 | 0.2540 | — |
| Gradient Boosting Classifier | 0.2558 | 0.4625 | 0.3100 | 0.4598 | 0.2824 | — |

> **Trade-off note:** Balanced Logistic Regression achieved the highest cross-validated Macro F1 and test Balanced Accuracy (better sensitivity to minority classes `Excellent` and `At Risk`), whereas Random Forest achieved higher raw Accuracy (`0.5958`) by favoring majority classes.

### C. Pass / Fail Prediction (Binary Classification)

*Selection metric: 5-fold Stratified CV Macro F1 (imbalance-aware)*

| Model | CV Macro F1 | Test Acc | Test Balanced Acc | Test F1 (Weighted) | Test F1 (Macro) | Selected |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.5520** | 0.9125 | **0.6266** | 0.9432 | **0.5205** | **Best** |
| Gradient Boosting Classifier | 0.5236 | 0.9708 | 0.4916 | 0.9729 | 0.4926 | — |
| Random Forest Classifier | 0.4971 | 0.9875 | 0.5000 | 0.9813 | 0.4969 | — |
| Decision Tree Classifier | 0.4899 | 0.9500 | 0.4810 | 0.9622 | 0.4872 | — |

> **Why not pick Random Forest for 98.75% Accuracy?** Because 98.8% of students pass, predicting "Pass" for everyone achieves ~98.8% accuracy with `0.5000` balanced accuracy (missing `Fail` cases completely). Balanced Logistic Regression actually separates minority `Fail` cases more effectively (`Balanced Acc = 0.6266`).

---

## 7. Project Structure

```text
student_performance_prediction/
├── app.py                        # Main Streamlit home & dataset quality page
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation
├── student_dataset.csv           # Preserved uploaded CSV dataset (1,200 rows)
├── student_database.db           # Separate SQLite database file
├── models/
│   ├── score_model.pkl           # Saved best regression pipeline
│   ├── performance_model.pkl     # Saved best performance-level pipeline
│   ├── result_model.pkl          # Saved best Pass/Fail pipeline
│   └── metadata.json             # Evaluation metrics, CMs, splits, feature importance
├── src/
│   ├── __init__.py
│   ├── database.py               # SQLite schema, sync, history logging
│   ├── data_preprocessing.py     # Loading, validation, cleaning, leak-free preprocessor
│   ├── model_training.py         # Full ML training & comparison workflow
│   ├── evaluation.py             # Regression/classification metrics & permutation importance
│   ├── prediction.py             # Model loading, input validation, live inference
│   ├── recommendation.py         # Supportive, non-judgmental learning recommendations
│   ├── report_generator.py       # PDF, CSV, and Excel export generators
│   └── ui.py                     # Shared Streamlit styling, sidebar, CSV uploader
├── pages/
│   ├── 1_Dashboard.py            # KPIs & interactive academic charts
│   ├── 2_Prediction.py           # Prediction form, score gauge, tips, PDF download
│   ├── 3_Student_Records.py      # Search, filter, sort, CSV/Excel exports
│   ├── 4_Data_Analytics.py       # Heatmap, feature importance, factor deep-dives
│   └── 5_Model_Performance.py    # Model comparison, confusion matrices, metric exports
├── reports/                      # Directory for optional saved PDF reports
├── assets/
│   └── style.css                 # Modern blue & white responsive theme
└── tests/
    └── test_system.py            # Automated pytest verification suite (9 tests)
```

---

## 8. Installation & How to Run

From inside the `student_performance_prediction` directory:

```powershell
# 1. Activate the existing virtual environment (or create one if moving to another machine)
# python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain models and rebuild student_database.db
python src\model_training.py

# 4. Run automated tests
pytest tests\test_system.py -v

# 5. Launch the Streamlit web application
streamlit run app.py
```

Or run directly with the virtual environment executable from the parent folder:

```powershell
.\student_performance_prediction\.venv\Scripts\streamlit.exe run .\student_performance_prediction\app.py
```

---

## 9. Screenshots Section

*Add screenshots of your local demonstration here:*
- `Home & Dataset Integrity Page` — *(add screenshot)*
- `Academic Analytics Dashboard` — *(add screenshot)*
- `Student Performance Prediction & PDF Report` — *(add screenshot)*
- `Student Records Search & Excel Export` — *(add screenshot)*
- `Data Analytics Heatmap & Feature Importance` — *(add screenshot)*
- `Model Performance & Confusion Matrices` — *(add screenshot)*

---

## 10. Future Enhancements

- Add calibrated probability estimation (e.g., isotonic/Platt calibration) when larger minority-class samples are collected.
- Support batch CSV prediction uploads with downloadable Excel prediction sheets.
- Integrate user authentication / role-based views (Teacher / Counselor / Student).
- Add longitudinal semester-over-semester tracking inside `student_database.db`.
