import streamlit as st

from edumatch_core import (
    SemanticVectorRAG,
    build_input_frame,
    load_analytics_assets,
    score_student,
)


# =====================================================================
# 📦 STEP 1: INITIALIZE PRE-TRAINED MACHINE LEARNING ASSETS
# =====================================================================
@st.cache_resource
def get_analytics_assets():
    return load_analytics_assets()


german_retention_model, scaler, kmeans, X_train_cols = get_analytics_assets()


# =====================================================================
# 📚 STEP 2: EXPANDED SEMANTIC VECTOR RAG ENGINE (WITH BOLD & COLOR MARKDOWN)
# =====================================================================
@st.cache_resource
def load_semantic_rag():
    return SemanticVectorRAG()


semantic_rag_engine = load_semantic_rag()


# =====================================================================
# 🎨 STEP 3: STREAMLIT FRONT-END UI LAYOUT WITH FORM SYSTEM
# =====================================================================
st.set_page_config(page_title="EduMatch Dashboard", page_icon="🎓", layout="wide")

st.title(
    "EduMatch: Predictive Student Retention Pipeline With Advisor Decision Dashboard"
)
st.markdown(
    "Input a student's administrative, economic, and academic performance vectors "
    "to calculate empirical exmatriculation risks, map intervention segments, and extract "
    "matched legal regulatory provisions via mathematical cosine similarity."
)

st.write("---")

col1, col2 = st.columns([1, 2])

with col1:
    with st.form("advisor_input_form"):
        st.header("👤 Student Profile Inputs")

        age = st.slider("Age at Enrollment", 17, 60, value=22, step=1)
        gender = st.radio("Gender Identity", ["Female", "Male"])
        displaced = st.radio(
            "Relocated Student (Displaced Status)", ["Yes", "No"], index=1
        )
        bafoeg = st.radio(
            "Federal Financial Aid Status (BAföG)", ["Yes (Recipient)", "No"], index=1
        )
        arrears = st.radio(
            "Semester Tuition Fee Arrears", ["Yes (Delinquent)", "No"], index=1
        )

        st.markdown("**Academic Performance Data**")
        ects_s1 = st.slider("Earned ECTS (1st Semester)", 10, 40, value=30, step=5)
        grade_s1 = st.slider(
            "Grade Average Point (1st Semester)", 1.0, 5.0, value=2.0, step=0.1
        )
        ects_s2 = st.slider("Earned ECTS (2nd Semester)", 10, 40, value=25, step=5)
        grade_s2 = st.slider(
            "Grade Average Point (2nd Semester)", 1.0, 5.0, value=2.3, step=0.1
        )

        submitted = st.form_submit_button(
            "Calculate Risk & Match Regulations", type="primary"
        )


# =====================================================================
# 🧭 STEP 4: RUN PIPELINE CONDITIONALLY ON CLICK
# =====================================================================
with col2:
    st.header("📊 Advisor Analytical Output")

    if submitted:
        input_data = build_input_frame(
            age=age,
            gender=gender,
            displaced=displaced,
            bafoeg=bafoeg,
            arrears=arrears,
            ects_s1=ects_s1,
            grade_s1=grade_s1,
            ects_s2=ects_s2,
            grade_s2=grade_s2,
            feature_columns=X_train_cols,
        )

        if german_retention_model is not None:
            with st.spinner(
                "Processing performance metrics through neural matrices..."
            ):
                analysis = score_student(
                    input_data,
                    german_retention_model,
                    scaler,
                    kmeans,
                    rag_engine=semantic_rag_engine,
                )

            risk_message = (
                f"**Operational Status:** {analysis['status_indicator']}\n\n"
                f"**Calculated Exmatriculation Probability:** {analysis['risk_probability']:.0%}"
            )
            if analysis["is_critical"]:
                st.error(risk_message)
            else:
                st.success(risk_message)

            st.info(f"**🧭 Assigned Intervention Cohort:**\n\n{analysis['cluster_name']}")

            # 🎯 STRUCTURAL CHANGE: Using Markdown instead of text_area to pop bold and color text formatting cleanly
            st.markdown(
                "### **Vector-Matched Examination Regulations (Prüfungsordnung)**"
            )
            st.markdown(analysis["regulations_markdown"], unsafe_allow_html=True)
        else:
            st.warning(
                "⚠️ Baseline pipeline configurations missing. Please ensure your machine learning asset files (.pkl) are pushed under the /models directory to activate real-time analytics."
            )
    else:
        st.info(
            "💡 Adjust student parameter attributes inside the sidebar panel and click **'Calculate Risk & Match Regulations'** to process diagnostic indicators."
        )
