# 🎓 EduRiskDSS
### Student Academic Risk Early-Warning Decision Support System

An explainable, machine-learning-based Decision Support System designed to identify students who may be at risk of academic failure and help academic advisors prioritise timely support.

## Project Overview

EduRiskDSS predicts whether a student may receive a final grade below 10, using academic and student-related information available before the final outcome.

The system provides:
- Early academic risk prediction.
- Student-level risk ranking.
- SHAP-based model explainability.
- Suggested academic interventions.
- Advisor capacity-based decision support.
- An interactive Streamlit dashboard.

## Dataset

**Source:** UCI Student Performance Dataset – Portuguese course.

- Student records: 649
- Original features: 33
- At-risk students: 100 (15.41%)
- Not-at-risk students: 549 (84.59%)

**Target definition:** A student is classified as at risk when `G3 < 10`.

## Methodology

1. Data validation and preprocessing.
2. Exploratory Data Analysis.
3. Feature preparation for two early-warning scenarios.
4. Model development using Logistic Regression and Random Forest.
5. Threshold selection using training-fold cross-validation.
6. SHAP explainability.
7. Advisor ranking and intervention recommendations.
8. Streamlit dashboard development.

## Model Results

### Primary early-warning scenario (G1 available)

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 76.15% | 82.31% |
| Precision | 38.30% | 45.95% |
| Recall | 90.00% | 85.00% |
| F1 Score | 53.73% | 59.65% |
| ROC-AUC | 0.8873 | 0.8886 |

### Advisor Capacity Evaluation

Repeated stratified cross-validation (5 folds × 5 repeats):

| Ranking Strategy | Average at-risk students found in top 20 |
|---|---:|
| G1-only | 14.24 |
| Hybrid | 14.20 |
| Random Forest | 13.32 |

The G1-only ranking performed slightly better under the evaluated 20-student advisor capacity. This finding is reported transparently rather than claiming that machine learning outperforms the simpler baseline.

## Explainability

SHAP analysis identified the following influential features in the primary Random Forest model:

- First-period grade (G1)
- Previous failures
- School indicator
- Higher education intention
- Study time

SHAP contributions explain model behaviour and should not be interpreted as causal effects.

## Dashboard

The Streamlit dashboard contains four pages:

1. Executive Overview
2. At-Risk Students
3. Student Profile
4. Decision Support

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- SHAP
- Streamlit
- Plotly
- Joblib

## Project Structure

```text
EduRiskDSS/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── outputs/
├── reports/
├── src/
├── README.md
└── requirements.txt
```

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/abhii2604/EduRiskDSS-Copy.git
cd EduRiskDSS-Copy
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

## Limitations and Responsible Use

- The dataset contains only 649 records from two Portuguese schools.
- Results may not generalise to other institutions.
- Predictions are not confirmed academic outcomes.
- Risk scores should support, not replace, academic advisors.
- Student privacy, fairness and human oversight are essential.

## Team Members

- Abhinav Reddy Tirumala – Team Lead and Integration
- Yash David Bedekar  – Data Preparation and Model Development
- Anshu Kumar Gatla – Dashboard and User Interface
- Pankaj Kailas Kumawat – Literature Review, Evaluation and Documentation

## Academic Context

**Programme:** MSc Data Science  
**University:** University of Europe for Applied Sciences  
**Project:** Decision Support Systems  
**Academic Year:** 2026–2027
