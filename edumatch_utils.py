"""Shared constants and helpers for the EduMatch Streamlit application."""

FEATURE_COLUMNS = [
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

RISK_THRESHOLD = 0.5


REGULATORY_DOCUMENTS = [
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

# Each rule maps a document id to the profile predicate that should retrieve it.
# Query keywords are sourced from the documents themselves, so terms are defined once.
RISK_RULES = [
    (
        "[PO-101]",
        lambda p: (p["ECTS_Earned_Sem1"] + p["ECTS_Earned_Sem2"]) < 40
        or p["ECTS_Earned_Sem2"] < 15,
    ),
    ("[PO-102]", lambda p: p["Grade_Avg_Sem1"] > 3.5 or p["Grade_Avg_Sem2"] > 3.5),
    (
        "[PO-501]",
        lambda p: p["ECTS_Earned_Sem1"] >= 30 and p["ECTS_Earned_Sem2"] <= 15,
    ),
    ("[PO-201]", lambda p: p["Age_At_Enrollment"] > 26),
    ("[PO-302]", lambda p: p["Fee_Arrears"] == 1),
    ("[PO-301]", lambda p: p["BAfoeg_Status"] == 1),
    ("[PO-202]", lambda p: p["Displaced_Status"] == 1),
    ("[PO-401]", lambda p: p["Gender"] == 0),
]

PROFILE_DEFAULTS = {
    "ECTS_Earned_Sem1": 30,
    "ECTS_Earned_Sem2": 30,
    "Grade_Avg_Sem1": 2.0,
    "Grade_Avg_Sem2": 2.0,
    "Age_At_Enrollment": 22,
    "Fee_Arrears": 0,
    "BAfoeg_Status": 0,
    "Displaced_Status": 0,
    "Gender": 0,
}


def normalize_profile(student_profile):
    """Fill missing profile features with their documented defaults."""
    return {**PROFILE_DEFAULTS, **student_profile}


def binary_choice(value, positive):
    """Map a radio/select label to its 1/0 model encoding."""
    return 1 if value == positive else 0


def clear_standing_message(reason):
    return f":green[**✅ Clear Standing: {reason}**]"


def risk_summary(risk_probability, threshold=RISK_THRESHOLD):
    """Return (is_critical, markdown_summary) for a predicted risk probability."""
    is_critical = risk_probability > threshold
    status_indicator = "🔴 CRITICAL RISK" if is_critical else "🟢 STABLE STATUS"
    summary = (
        f"**Operational Status:** {status_indicator}\n\n"
        f"**Calculated Exmatriculation Probability:** {risk_probability:.0%}"
    )
    return is_critical, summary


def format_regulation_match(index, doc, score):
    """Render a single vector-matched regulation entry as markdown."""
    return (
        f"📄 **[{index}]** :red[**{doc['id']}**] **{doc['title']}** "
        f"*(Vector Match Score: {score:.2f})*\n\n"
        f"&nbsp;&nbsp;&nbsp;&nbsp;**Regulatory Context:** {doc['text']}\n\n"
        "--- \n\n"
    )
