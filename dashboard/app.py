import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pathlib import Path

# ------------------------------------------------
# PATHS
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "early_warning_g1_random_forest.joblib"
REGISTER_PATH = BASE_DIR / "outputs" / "advisor_risk_register.csv"
COMPARISON_PATH = BASE_DIR / "outputs" / "advisor_capacity_evaluation.csv"

HYBRID_PATH = BASE_DIR / "outputs" / "hybrid_evaluation_summary.csv"
REPEATED_PATH = BASE_DIR / "outputs" / "repeated_evaluation_summary.csv"

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------

st.set_page_config(
    page_title="EduRiskDSS",
    page_icon="🎓",
    layout="wide"
)

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(REGISTER_PATH)


@st.cache_data
def load_evaluation_data():
    hybrid = pd.read_csv(HYBRID_PATH)
    repeated = pd.read_csv(REPEATED_PATH)
    return hybrid, repeated


model = load_model()
df = load_data()
comparison = pd.read_csv(COMPARISON_PATH)
hybrid_results, repeated_results = load_evaluation_data()

# ------------------------------------------------
# HEADER
# ------------------------------------------------

st.title("🎓 EduRiskDSS")

st.subheader(
    "Student Academic Risk Early-Warning Decision Support System"
)

st.markdown(
    "An intelligent decision-support platform helping academic "
    "advisors identify students who may need academic support."
)

st.divider()

# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Executive Overview",
        "At-Risk Students",
        "Student Profile",
        "Decision Support"
    ]
)

# ------------------------------------------------
# EXECUTIVE OVERVIEW
# ------------------------------------------------

if page == "Executive Overview":

    st.header("Executive Overview")

    total = len(df)
    high = (df["Risk_Level"] == "High").sum()
    medium = (df["Risk_Level"] == "Medium").sum()
    low = (df["Risk_Level"] == "Low").sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Students in Test Set", total)
    col2.metric("High Risk", int(high))
    col3.metric("Medium Risk", int(medium))
    col4.metric("Low Risk", int(low))

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Risk Distribution")

        risk_data = pd.DataFrame({
            "Risk": ["High", "Medium", "Low"],
            "Students": [high, medium, low]
        })

        fig = px.pie(
            risk_data,
            names="Risk",
            values="Students",
            hole=0.45
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Model Performance")

        performance = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC"
            ],
            "Value": [
                82.31,
                45.95,
                85.00,
                59.65,
                88.86
            ]
        })

        fig = px.bar(
            performance,
            x="Metric",
            y="Value",
            text="Value",
            title="Random Forest Performance (%)"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Model metrics use the held-out test set and the selected "
        "0.47 decision threshold. Risk distribution is from the "
        "130-student test set, not the full dataset."
    )

# ------------------------------------------------
# AT-RISK STUDENTS
# ------------------------------------------------

elif page == "At-Risk Students":

    st.header("At-Risk Student Register")

    risk_filter = st.selectbox(
        "Filter by Risk Level",
        ["All", "High", "Medium", "Low"]
    )

    filtered = df.copy()

    if risk_filter != "All":
        filtered = filtered[
            filtered["Risk_Level"] == risk_filter
        ]

    st.dataframe(
        filtered[
            [
                "Advisor_Rank",
                "Risk_Probability",
                "Risk_Level",
                "G1",
                "failures",
                "absences",
                "Recommended_Action"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Student Risk Register",
        filtered.to_csv(index=False),
        file_name="edurisk_student_register.csv",
        mime="text/csv"
    )

# ------------------------------------------------
# STUDENT PROFILE
# ------------------------------------------------

elif page == "Student Profile":

    st.header("Individual Student Profile")

    rank = st.selectbox(
        "Select Student Advisor Rank",
        sorted(df["Advisor_Rank"].tolist())
    )

    student = df[
        df["Advisor_Rank"] == rank
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Risk Probability",
        f"{student['Risk_Probability'] * 100:.2f}%"
    )

    col2.metric(
        "Risk Level",
        str(student["Risk_Level"])
    )

    col3.metric(
        "Advisor Priority",
        f"#{int(student['Advisor_Rank'])}"
    )

    st.divider()

    st.subheader("Academic Indicators")

    indicators = {
        "First Period Grade": student["G1"],
        "Previous Failures": student["failures"],
        "Study Time Category": student["studytime"],
        "Absences": student["absences"],
        "Family Relationship": student["famrel"]
    }

    st.table(
        pd.DataFrame(
            list(indicators.items()),
            columns=["Indicator", "Value"]
        )
    )

    st.subheader("Recommended Interventions")

    actions = str(
        student["Recommended_Action"]
    ).split("; ")

    for action in actions:
        st.info("📌 " + action)

    st.caption(
        "This is a held-out test-set demonstration. "
        "The selected student is identified by advisor rank, "
        "not by a real student identity."
    )

# ------------------------------------------------
# DECISION SUPPORT
# ------------------------------------------------

elif page == "Decision Support":

    st.header("Advisor Decision Support")

    st.write(
        "Comparison of student-ranking strategies when an advisor "
        "has capacity to support a maximum of 20 students."
    )

    # Prepare cross-validation comparison
    hybrid_display = hybrid_results.copy()
    repeated_display = repeated_results.copy()

    hybrid_display["Strategy"] = hybrid_display["Strategy"].replace({
        "G1-only": "G1-only ranking"
    })

    repeated_display["Strategy"] = repeated_display["Strategy"].replace({
        "G1-only ranking": "G1-only ranking"
    })

    # Select the three strategies for the capacity comparison
    selected_strategies = [
        "G1-only ranking",
        "Hybrid",
        "Random Forest"
    ]

    capacity_results = hybrid_display[
        hybrid_display["Strategy"].isin(selected_strategies)
    ].copy()

    capacity_results["Strategy"] = pd.Categorical(
        capacity_results["Strategy"],
        categories=selected_strategies,
        ordered=True
    )

    capacity_results = capacity_results.sort_values("Strategy")

    st.subheader("Repeated Cross-Validation: Advisor Capacity")

    st.dataframe(
        capacity_results[
            [
                "Strategy",
                "At_Risk_Identified",
                "Precision_Top20",
                "Recall_Top20"
            ]
        ].rename(columns={
            "At_Risk_Identified": "Average At-Risk Students Found",
            "Precision_Top20": "Precision",
            "Recall_Top20": "Recall"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Chart
    chart_data = capacity_results.copy()

    chart_data["Recall_Percentage"] = (
        chart_data["Recall_Top20"] * 100
    )

    fig = px.bar(
        chart_data,
        x="Strategy",
        y="Recall_Percentage",
        text="Recall_Percentage",
        title="Average At-Risk Identification Rate (Top 20)",
        labels={
            "Recall_Percentage": "Recall (%)",
            "Strategy": "Ranking Strategy"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_range=[0, 100]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Results are averages across 25 repeated stratified "
        "cross-validation evaluations (5 folds × 5 repeats). "
        "Each strategy selects its top 20 students in each fold."
    )

    st.divider()

    st.subheader("Predictive Model Performance")

    model_metrics = repeated_display[
        repeated_display["Strategy"].isin([
            "Logistic Regression",
            "Random Forest"
        ])
    ].copy()

    st.dataframe(
        model_metrics[
            [
                "Strategy",
                "ROC_AUC",
                "PR_AUC"
            ]
        ].rename(columns={
            "ROC_AUC": "Average ROC-AUC",
            "PR_AUC": "Average PR-AUC"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "ROC-AUC and PR-AUC measure predictive discrimination. "
        "They are different from precision and recall under the "
        "fixed 20-student advisor capacity."
    )

    st.divider()

    st.subheader("Advisor Recommendations")

    st.markdown("""
    - **G1-only ranking:** Currently identifies the highest average
      number of at-risk students within the 20-student capacity.
    - **Hybrid ranking:** Combines Random Forest risk probability
      with G1 academic performance.
    - **Random Forest:** Provides predicted academic risk
      probabilities and additional student-level explanations.

    The current evaluation favours G1-only ranking for the
    limited-capacity shortlist. The predictive model can still
    provide supplementary risk estimates and explanations.

    Advisors should review each student's circumstances and may
    override any automated recommendation.
    """)

    st.warning(
        "Predictions are decision-support signals, not confirmed "
        "academic outcomes. Human review is required."
    )

# ------------------------------------------------
# FOOTER
# ------------------------------------------------

st.divider()

st.caption(
    "EduRiskDSS | Decision Support Systems | "
    "University of Europe for Applied Sciences | 2026"
)