import streamlit as st
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from edumatch_utils import (
    CLUSTER_MAPPING,
    FEATURE_COLUMNS,
    REGULATORY_DOCUMENTS,
    RISK_RULES,
    binary_choice,
    clear_standing_message,
    format_regulation_match,
    normalize_profile,
    risk_summary,
)


# =====================================================================
# 📦 STEP 1: INITIALIZE PRE-TRAINED MACHINE LEARNING ASSETS
# =====================================================================
@st.cache_resource
def load_analytics_assets():
    try:
        model = joblib.load("models/german_retention_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        kmeans = joblib.load("models/kmeans_model.pkl")

        if hasattr(model, "feature_names_in_"):
            x_train_columns = list(model.feature_names_in_)
        else:
            x_train_columns = list(FEATURE_COLUMNS)
    except FileNotFoundError:
        model, scaler, kmeans, x_train_columns = None, None, None, None

    return model, scaler, kmeans, x_train_columns


german_retention_model, scaler, kmeans, X_train_cols = load_analytics_assets()


# =====================================================================
# 📚 STEP 2: EXPANDED SEMANTIC VECTOR RAG ENGINE (WITH BOLD & COLOR MARKDOWN)
# =====================================================================
class SemanticVectorRAG:
    def __init__(self):
        self.documents = REGULATORY_DOCUMENTS
        self.keywords_by_id = {doc["id"]: doc["keywords"] for doc in self.documents}
        self.corpus = [doc["keywords"] for doc in self.documents]
        self.vectorizer = TfidfVectorizer()
        self.vector_database = self.vectorizer.fit_transform(self.corpus)

    def query_vector_space(self, student_profile, threshold=0.10):
        profile = normalize_profile(student_profile)
        query_terms = [
            self.keywords_by_id[doc_id]
            for doc_id, matches in RISK_RULES
            if matches(profile)
        ]

        if not query_terms:
            return clear_standing_message(
                "No critical regulatory anomalies vector-matched."
            )

        query_vector = self.vectorizer.transform([" ".join(query_terms)])
        similarity_scores = cosine_similarity(
            query_vector, self.vector_database
        ).flatten()

        results = ""
        match_count = 1
        for idx, score in enumerate(similarity_scores):
            if score >= threshold:
                results += format_regulation_match(
                    match_count, self.documents[idx], score
                )
                match_count += 1

        return results or clear_standing_message(
            "Similarity values fell below tracking threshold."
        )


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
        input_data = pd.DataFrame(
            [
                {
                    "Grade_Avg_Sem1": grade_s1,
                    "Grade_Avg_Sem2": grade_s2,
                    "BAfoeg_Status": binary_choice(bafoeg, "Yes (Recipient)"),
                    "Fee_Arrears": binary_choice(arrears, "Yes (Delinquent)"),
                    "Displaced_Status": binary_choice(displaced, "Yes"),
                    "Gender": binary_choice(gender, "Male"),
                    "Age_At_Enrollment": age,
                    "ECTS_Earned_Sem1": ects_s1,
                    "ECTS_Earned_Sem2": ects_s2,
                }
            ]
        )

        if X_train_cols is not None:
            input_data = input_data[X_train_cols]

        if german_retention_model is not None:
            with st.spinner(
                "Processing performance metrics through neural matrices..."
            ):
                risk_probability = german_retention_model.predict_proba(input_data)[0][
                    1
                ]
                scaled_input = scaler.transform(input_data)
                assigned_cluster = kmeans.predict(scaled_input)[0]

                cluster_name = CLUSTER_MAPPING.get(
                    assigned_cluster, "Unknown Cluster Profile"
                )

                student_profile_dict = input_data.iloc[0].to_dict()
                rag_output = semantic_rag_engine.query_vector_space(
                    student_profile_dict
                )

            is_critical, summary = risk_summary(risk_probability)
            (st.error if is_critical else st.success)(summary)

            st.info(f"**🧭 Assigned Intervention Cohort:**\n\n{cluster_name}")

            # 🎯 STRUCTURAL CHANGE: Using Markdown instead of text_area to pop bold and color text formatting cleanly
            st.markdown(
                "### **Vector-Matched Examination Regulations (Prüfungsordnung)**"
            )
            st.markdown(rag_output, unsafe_allow_html=True)
        else:
            st.warning(
                "⚠️ Baseline pipeline configurations missing. Please ensure your machine learning asset files (.pkl) are pushed under the /models directory to activate real-time analytics."
            )
    else:
        st.info(
            "💡 Adjust student parameter attributes inside the sidebar panel and click **'Calculate Risk & Match Regulations'** to process diagnostic indicators."
        )
