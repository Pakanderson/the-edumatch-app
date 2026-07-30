"""Framework-agnostic analytics logic behind the EduMatch advisor dashboard.

The Streamlit entry point (``the-edumatch-app.py``) is a thin presentation layer
on top of the helpers defined here so that the predictive pipeline and the
regulatory retrieval engine can be exercised without a browser session.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = Path("models")
MODEL_FILENAME = "german_retention_model.pkl"
SCALER_FILENAME = "scaler.pkl"
KMEANS_FILENAME = "kmeans_model.pkl"

DEFAULT_FEATURE_COLUMNS = [
    "Grade_Avg_Sem1",
    "Grade_Avg_Sem2",
    "BAfoeg_Status",
    "Fee_Arrears",
    "Displaced_Status",
    "Gender",
    "Age_At_Enrollment",
    "ECTS_Earned_Sem1",
    "ECTS_Earned_Sem2",
]

CLUSTER_MAPPING = {
    0: "Cluster 0: Stabilized Academic Deficit (Financial Aid Cushioned)",
    1: "Cluster 1: Acute Academic Collapse (Severe Credit Deficit / Mature Students)",
    2: "Cluster 2: Latent Socioeconomic Risk (High Grades, Unpaid Semester Fees)",
}
UNKNOWN_CLUSTER_NAME = "Unknown Cluster Profile"

RISK_THRESHOLD = 0.5
CRITICAL_RISK_LABEL = "🔴 CRITICAL RISK"
STABLE_RISK_LABEL = "🟢 STABLE STATUS"

NO_ANOMALY_MESSAGE = (
    ":green[**✅ Clear Standing: No critical regulatory anomalies vector-matched.**]"
)
BELOW_THRESHOLD_MESSAGE = (
    ":green[**✅ Clear Standing: Similarity values fell below tracking threshold.**]"
)

MALE_LABEL = "Male"
DISPLACED_LABEL = "Yes"
BAFOEG_RECIPIENT_LABEL = "Yes (Recipient)"
ARREARS_LABEL = "Yes (Delinquent)"


def resolve_feature_columns(model):
    """Return the feature order the model was fitted on, or the documented default."""
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return list(DEFAULT_FEATURE_COLUMNS)


def load_analytics_assets(model_dir=MODEL_DIR):
    """Load the retention model, scaler and clustering model from ``model_dir``.

    Missing artifacts degrade gracefully to ``(None, None, None, None)`` so the
    dashboard can render an actionable warning instead of crashing.
    """
    model_dir = Path(model_dir)
    try:
        model = joblib.load(model_dir / MODEL_FILENAME)
        scaler = joblib.load(model_dir / SCALER_FILENAME)
        kmeans = joblib.load(model_dir / KMEANS_FILENAME)
    except FileNotFoundError:
        return None, None, None, None

    return model, scaler, kmeans, resolve_feature_columns(model)


class SemanticVectorRAG:
    """TF-IDF retrieval over examination regulations keyed by risk symptoms."""

    def __init__(self):
        self.documents = [
            {
                "id": "[PO-101]",
                "title": "Academic Progression Standard (ECTS Baseline)",
                "text": "Gemäß § 12 der Prüfungsordnung müssen Studierende bis zum Ende des zweiten Fachsemesters mindestens 30 ECTS-Punkte erbracht haben. Bei Unterschreitung dieser Schwelle von 15 ECTS pro Semester erfolgt eine automatische Einladung zur obligatorischen Studienberatung.",
                "keywords": "low ects credit deficit academic warning failed modules progression minimum credit requirements fail",
            },
            {
                "id": "[PO-102]",
                "title": "Academic Probation & Exam Limitations",
                "text": "Laut § 15 der Rahmenprüfungsordnung gefährdet ein Notendurchschnitt von schlechter als 4.0 in Hauptmodulen den Studienerfolg. Studierende geraten unter akademische Bewährung und müssen einen individuellen Studienverlaufsplan mit dem Prüfungsamt abstimmen.",
                "keywords": "bad grades high grade point average probation fail academic risk exam struggles failure",
            },
            {
                "id": "[PO-201]",
                "title": "Structural Leave of Absence (Urlaubssemester)",
                "text": "Laut § 18 der Immatrikulationsordnung können reife Studierende oder Erwerbstätige bei nachgewiesener Belastung ein Urlaubssemester beantragen. Während dieses Zeitraums ruhen die regulären ECTS-Fristen, wodurch eine Exmatrikulation wegen Fristüberschreitung abgewendet wird.",
                "keywords": "mature student age older working employment adjustment break pause balancing life study",
            },
            {
                "id": "[PO-202]",
                "title": "Integration Support for Relocated/Displaced Students",
                "text": "Nach § 5 des Landeshochschulgesetzes erhalten Studierende mit Fluchthintergrund oder Migrationshintergrund (Displaced Status) Zugang zu erweiterten Sprachzertifikatskursen und Härtefall-Fristverlängerungen bei Prüfungsfristen, um Integrationshemmnisse auszugleichen.",
                "keywords": "displaced relocated relocation student immigrant refugee language barrier adjustment structural move",
            },
            {
                "id": "[PO-301]",
                "title": "BAföG Progress Verification & Formblatt 5",
                "text": "Nach § 48 BAföG ist zum Ende des 4. Fachsemesters ein positiver Leistungsnachweis (Formblatt 5) vorzulegen. Eine frühzeitige Stabilisierung der ECTS-Zahlen im 1. und 2. Semester sichert den kontinuierlichen Erhalt der Bundesförderung und minimiert das Abbruchrisiko.",
                "keywords": "bafoeg financial aid recipient state funding grant verification support grant suspension money loss",
            },
            {
                "id": "[PO-302]",
                "title": "Hardship Applications & Installment Deferrals",
                "text": "Nach § 23 der Gebührenordnung führt ein Rückstand bei den Semesterbeiträgen zur Einleitung des Exmatrikulationsverfahrens. Betroffene Studierende können beim Studierendenwerk einen Härtefallantrag stellen, um eine Stundung oder Ratenzahlung der Rückstände zu vereinbaren.",
                "keywords": "fee arrears debt unpaid tuition bursar money outstanding balance delinquency financial distress fees unpaid",
            },
            {
                "id": "[PO-401]",
                "title": "Diversity and Gender-Specific Family Extensions",
                "text": "Gemäß § 21 der Gleichstellungsrichtlinie der Universität können Studierende mit Erziehungspflichten oder familiären Pflegeaufgaben alternative Prüfungsformen (Hausarbeiten statt Klausuren) beantragen, um geschlechtsspezifische Benachteiligungen im Studienverlauf zu reduzieren.",
                "keywords": "gender female identity equality family balancing kids parental leave balance diversity equity",
            },
            {
                "id": "[PO-501]",
                "title": "Psychosocial Counseling Intervention (Mental Health)",
                "text": "Bei extremen Diskrepanzen im Leistungsbild (z.B. hohe Noten im 1. Semester gefolgt von totalem ECTS-Einbruch im 2. Semester) verweist die Prüfungsordnung auf das psychosoziale Beratungsnetzwerk des Studierendenwerks zur Bewältigung von Prüfungsangst und Burnout.",
                "keywords": "stress anxiety mental health drop performance discrepancy collapse dropout burn out overwhelm panic",
            },
        ]

        self.corpus = [doc["keywords"] for doc in self.documents]
        self.vectorizer = TfidfVectorizer()
        self.vector_database = self.vectorizer.fit_transform(self.corpus)

    def build_query_terms(self, student_profile):
        """Translate a student profile into the symptom phrases used for retrieval."""
        query_terms = []

        ects_s1 = student_profile.get("ECTS_Earned_Sem1", 30)
        ects_s2 = student_profile.get("ECTS_Earned_Sem2", 30)
        grade_s1 = student_profile.get("Grade_Avg_Sem1", 2.0)
        grade_s2 = student_profile.get("Grade_Avg_Sem2", 2.0)

        if (ects_s1 + ects_s2) < 40 or ects_s2 < 15:
            query_terms.append(
                "low ects credit deficit warning failed progression minimum credit requirements fail"
            )
        if grade_s1 > 3.5 or grade_s2 > 3.5:
            query_terms.append(
                "bad grades high grade point average probation fail academic risk exam struggles failure"
            )
        if ects_s1 >= 30 and ects_s2 <= 15:
            query_terms.append(
                "stress anxiety mental health drop performance discrepancy collapse dropout burn out overwhelm"
            )
        if student_profile.get("Age_At_Enrollment", 22) > 26:
            query_terms.append(
                "mature student age older working employment adjustment break pause balancing life study"
            )
        if student_profile.get("Fee_Arrears", 0) == 1:
            query_terms.append(
                "fee arrears debt unpaid tuition bursar money outstanding balance delinquency financial distress fees unpaid"
            )
        if student_profile.get("BAfoeg_Status", 0) == 1:
            query_terms.append(
                "bafoeg financial aid recipient state funding grant verification support grant suspension money loss"
            )
        if student_profile.get("Displaced_Status", 0) == 1:
            query_terms.append(
                "displaced relocated relocation student immigrant refugee language barrier adjustment structural move"
            )
        if student_profile.get("Gender", 0) == 0:
            query_terms.append(
                "gender female identity equality family balancing kids parental leave balance diversity equity"
            )

        return query_terms

    def match_documents(self, student_profile, threshold=0.10):
        """Return ``(document, score)`` pairs scoring at or above ``threshold``."""
        query_terms = self.build_query_terms(student_profile)
        if not query_terms:
            return []

        query_vector = self.vectorizer.transform([" ".join(query_terms)])
        similarity_scores = cosine_similarity(
            query_vector, self.vector_database
        ).flatten()

        return [
            (self.documents[idx], float(score))
            for idx, score in enumerate(similarity_scores)
            if score >= threshold
        ]

    def query_vector_space(self, student_profile, threshold=0.10):
        """Render the matched regulations as Streamlit-flavored markdown."""
        if not self.build_query_terms(student_profile):
            return NO_ANOMALY_MESSAGE

        matches = self.match_documents(student_profile, threshold=threshold)

        results = ""
        for match_count, (doc, score) in enumerate(matches, start=1):
            results += f"📄 **[{match_count}]** :red[**{doc['id']}**] **{doc['title']}** *(Vector Match Score: {score:.2f})*\n\n"
            results += (
                f"&nbsp;&nbsp;&nbsp;&nbsp;**Regulatory Context:** {doc['text']}\n\n"
            )
            results += "--- \n\n"

        return results if results else BELOW_THRESHOLD_MESSAGE


def build_input_frame(
    age,
    gender,
    displaced,
    bafoeg,
    arrears,
    ects_s1,
    grade_s1,
    ects_s2,
    grade_s2,
    feature_columns=None,
):
    """Encode the advisor form selections into a single-row feature frame."""
    input_data = pd.DataFrame(
        [
            {
                "Grade_Avg_Sem1": grade_s1,
                "Grade_Avg_Sem2": grade_s2,
                "BAfoeg_Status": 1 if bafoeg == BAFOEG_RECIPIENT_LABEL else 0,
                "Fee_Arrears": 1 if arrears == ARREARS_LABEL else 0,
                "Displaced_Status": 1 if displaced == DISPLACED_LABEL else 0,
                "Gender": 1 if gender == MALE_LABEL else 0,
                "Age_At_Enrollment": age,
                "ECTS_Earned_Sem1": ects_s1,
                "ECTS_Earned_Sem2": ects_s2,
            }
        ]
    )

    if feature_columns is not None:
        input_data = input_data[list(feature_columns)]

    return input_data


def describe_cluster(cluster_id):
    """Map a KMeans cluster id onto its advisor-facing intervention cohort."""
    return CLUSTER_MAPPING.get(cluster_id, UNKNOWN_CLUSTER_NAME)


def is_critical_risk(risk_probability, threshold=RISK_THRESHOLD):
    return risk_probability > threshold


def risk_status_label(risk_probability, threshold=RISK_THRESHOLD):
    return (
        CRITICAL_RISK_LABEL
        if is_critical_risk(risk_probability, threshold)
        else STABLE_RISK_LABEL
    )


def score_student(input_data, model, scaler, kmeans, rag_engine=None, threshold=0.10):
    """Run the full pipeline: risk probability, cohort assignment and regulations."""
    risk_probability = float(model.predict_proba(input_data)[0][1])
    assigned_cluster = kmeans.predict(scaler.transform(input_data))[0]

    student_profile = input_data.iloc[0].to_dict()
    regulations = (
        rag_engine.query_vector_space(student_profile, threshold=threshold)
        if rag_engine is not None
        else ""
    )

    return {
        "risk_probability": risk_probability,
        "cluster_id": assigned_cluster,
        "cluster_name": describe_cluster(assigned_cluster),
        "status_indicator": risk_status_label(risk_probability),
        "is_critical": is_critical_risk(risk_probability),
        "regulations_markdown": regulations,
    }
