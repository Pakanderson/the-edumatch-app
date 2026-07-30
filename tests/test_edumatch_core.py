import re

import numpy as np
import pandas as pd
import pytest

import edumatch_core as core


BASELINE_PROFILE = {
    "Grade_Avg_Sem1": 1.5,
    "Grade_Avg_Sem2": 1.6,
    "BAfoeg_Status": 0,
    "Fee_Arrears": 0,
    "Displaced_Status": 0,
    "Gender": 1,
    "Age_At_Enrollment": 20,
    "ECTS_Earned_Sem1": 30,
    "ECTS_Earned_Sem2": 30,
}


def profile(**overrides):
    return {**BASELINE_PROFILE, **overrides}


@pytest.fixture(scope="module")
def rag():
    return core.SemanticVectorRAG()


class DummyModel:
    def __init__(self, probability=0.9, feature_names=None):
        self.probability = probability
        if feature_names is not None:
            self.feature_names_in_ = np.array(feature_names)
        self.seen = None

    def predict_proba(self, frame):
        self.seen = frame
        return np.array([[1 - self.probability, self.probability]])


class DummyScaler:
    def __init__(self):
        self.seen = None

    def transform(self, frame):
        self.seen = frame
        return np.asarray(frame, dtype=float)


class DummyKMeans:
    def __init__(self, cluster=1):
        self.cluster = cluster
        self.seen = None

    def predict(self, values):
        self.seen = values
        return np.array([self.cluster])


# ---------------------------------------------------------------------
# Asset loading
# ---------------------------------------------------------------------
def test_resolve_feature_columns_prefers_model_metadata():
    model = DummyModel(feature_names=["b", "a"])

    assert core.resolve_feature_columns(model) == ["b", "a"]


def test_resolve_feature_columns_falls_back_to_documented_default():
    columns = core.resolve_feature_columns(DummyModel())

    assert columns == core.DEFAULT_FEATURE_COLUMNS
    assert columns is not core.DEFAULT_FEATURE_COLUMNS


def test_load_analytics_assets_returns_all_none_when_artifacts_missing(tmp_path):
    assert core.load_analytics_assets(tmp_path / "absent") == (None, None, None, None)


def test_load_analytics_assets_reads_artifacts_and_feature_order(tmp_path):
    joblib = pytest.importorskip("joblib")
    columns = ["Grade_Avg_Sem1", "ECTS_Earned_Sem1"]
    joblib.dump(DummyModel(feature_names=columns), tmp_path / core.MODEL_FILENAME)
    joblib.dump(DummyScaler(), tmp_path / core.SCALER_FILENAME)
    joblib.dump(DummyKMeans(), tmp_path / core.KMEANS_FILENAME)

    model, scaler, kmeans, feature_columns = core.load_analytics_assets(tmp_path)

    assert isinstance(model, DummyModel)
    assert isinstance(scaler, DummyScaler)
    assert isinstance(kmeans, DummyKMeans)
    assert feature_columns == columns


def test_load_analytics_assets_accepts_string_directory(tmp_path):
    assert core.load_analytics_assets(str(tmp_path)) == (None, None, None, None)


# ---------------------------------------------------------------------
# Retrieval query construction
# ---------------------------------------------------------------------
def test_healthy_profile_produces_no_query_terms(rag):
    assert rag.build_query_terms(profile()) == []


def test_empty_profile_defaults_to_female_and_otherwise_healthy(rag):
    terms = rag.build_query_terms({})

    assert len(terms) == 1
    assert "gender female" in terms[0]


@pytest.mark.parametrize(
    "overrides, expected_keyword",
    [
        ({"ECTS_Earned_Sem1": 15, "ECTS_Earned_Sem2": 20}, "low ects credit deficit"),
        ({"ECTS_Earned_Sem2": 10}, "low ects credit deficit"),
        ({"Grade_Avg_Sem1": 4.0}, "bad grades"),
        ({"Grade_Avg_Sem2": 4.0}, "bad grades"),
        ({"ECTS_Earned_Sem2": 15}, "mental health"),
        ({"Age_At_Enrollment": 27}, "mature student"),
        ({"Fee_Arrears": 1}, "fee arrears"),
        ({"BAfoeg_Status": 1}, "bafoeg financial aid"),
        ({"Displaced_Status": 1}, "displaced relocated"),
        ({"Gender": 0}, "gender female"),
    ],
)
def test_each_risk_symptom_triggers_its_own_query_term(rag, overrides, expected_keyword):
    terms = rag.build_query_terms(profile(**overrides))

    assert any(expected_keyword in term for term in terms)


@pytest.mark.parametrize("age", [26, 27])
def test_mature_student_term_uses_strict_age_boundary(rag, age):
    terms = rag.build_query_terms(profile(Age_At_Enrollment=age))
    triggered = any("mature student" in term for term in terms)

    assert triggered is (age == 27)


def test_multiple_risk_factors_accumulate_terms(rag):
    terms = rag.build_query_terms(
        profile(
            ECTS_Earned_Sem2=10,
            Grade_Avg_Sem1=4.5,
            Fee_Arrears=1,
            BAfoeg_Status=1,
            Displaced_Status=1,
            Gender=0,
            Age_At_Enrollment=35,
        )
    )

    assert len(terms) == 8


# ---------------------------------------------------------------------
# Retrieval scoring / rendering
# ---------------------------------------------------------------------
def test_documents_and_vector_database_are_aligned(rag):
    assert len(rag.documents) == 8
    assert rag.vector_database.shape[0] == len(rag.documents)


def test_match_documents_is_empty_without_symptoms(rag):
    assert rag.match_documents(profile()) == []


def test_match_documents_returns_scored_documents_above_threshold(rag):
    matches = rag.match_documents(profile(Fee_Arrears=1))

    assert matches
    assert all(score >= 0.10 for _, score in matches)
    assert matches[0][0]["id"] == "[PO-302]"


def test_match_documents_scores_are_sorted_by_document_order(rag):
    matches = rag.match_documents(profile(Grade_Avg_Sem1=4.5, Fee_Arrears=1))
    ids = [doc["id"] for doc, _ in matches]

    assert ids == sorted(ids, key=lambda doc_id: [d["id"] for d in rag.documents].index(doc_id))


def test_higher_threshold_filters_weaker_matches(rag):
    student = profile(Grade_Avg_Sem1=4.5, Fee_Arrears=1, Displaced_Status=1)

    permissive = rag.match_documents(student, threshold=0.0)
    strict = rag.match_documents(student, threshold=0.99)

    assert len(permissive) > len(strict)
    assert strict == []


def test_query_vector_space_reports_clear_standing_for_healthy_profile(rag):
    assert rag.query_vector_space(profile()) == core.NO_ANOMALY_MESSAGE


def test_query_vector_space_falls_back_when_all_scores_below_threshold(rag):
    output = rag.query_vector_space(profile(Fee_Arrears=1), threshold=1.01)

    assert output == core.BELOW_THRESHOLD_MESSAGE


def test_query_vector_space_renders_numbered_markdown_entries(rag):
    output = rag.query_vector_space(profile(Fee_Arrears=1, BAfoeg_Status=1))

    assert "**[1]**" in output
    assert "**[2]**" in output
    assert ":red[**[PO-301]**]" in output
    assert ":red[**[PO-302]**]" in output
    assert "Regulatory Context:" in output
    assert output.count("--- \n\n") == output.count("Regulatory Context:")


def test_query_vector_space_formats_scores_with_two_decimals(rag):
    output = rag.query_vector_space(profile(Grade_Avg_Sem1=4.5, Fee_Arrears=1))

    assert re.findall(r"\(Vector Match Score: \d\.\d{2}\)", output)


# ---------------------------------------------------------------------
# Feature frame construction
# ---------------------------------------------------------------------
def form_inputs(**overrides):
    inputs = {
        "age": 22,
        "gender": "Female",
        "displaced": "No",
        "bafoeg": "No",
        "arrears": "No",
        "ects_s1": 30,
        "grade_s1": 2.0,
        "ects_s2": 25,
        "grade_s2": 2.3,
    }
    inputs.update(overrides)
    return inputs


def test_build_input_frame_encodes_negative_selections_as_zero():
    frame = core.build_input_frame(**form_inputs())

    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["Gender"] == 0
    assert row["Displaced_Status"] == 0
    assert row["BAfoeg_Status"] == 0
    assert row["Fee_Arrears"] == 0
    assert row["Age_At_Enrollment"] == 22
    assert row["ECTS_Earned_Sem1"] == 30
    assert row["ECTS_Earned_Sem2"] == 25
    assert row["Grade_Avg_Sem1"] == pytest.approx(2.0)
    assert row["Grade_Avg_Sem2"] == pytest.approx(2.3)


def test_build_input_frame_encodes_affirmative_selections_as_one():
    frame = core.build_input_frame(
        **form_inputs(
            gender=core.MALE_LABEL,
            displaced=core.DISPLACED_LABEL,
            bafoeg=core.BAFOEG_RECIPIENT_LABEL,
            arrears=core.ARREARS_LABEL,
        )
    )
    row = frame.iloc[0]

    assert row["Gender"] == 1
    assert row["Displaced_Status"] == 1
    assert row["BAfoeg_Status"] == 1
    assert row["Fee_Arrears"] == 1


def test_build_input_frame_uses_default_column_order_without_feature_columns():
    frame = core.build_input_frame(**form_inputs())

    assert list(frame.columns) == core.DEFAULT_FEATURE_COLUMNS


def test_build_input_frame_reorders_columns_to_model_feature_order():
    columns = ["ECTS_Earned_Sem2", "Gender", "Grade_Avg_Sem1"]

    frame = core.build_input_frame(**form_inputs(), feature_columns=columns)

    assert list(frame.columns) == columns


def test_build_input_frame_rejects_unknown_feature_columns():
    with pytest.raises(KeyError):
        core.build_input_frame(**form_inputs(), feature_columns=["Not_A_Feature"])


# ---------------------------------------------------------------------
# Risk labelling and cohort mapping
# ---------------------------------------------------------------------
@pytest.mark.parametrize("cluster_id, expected", list(core.CLUSTER_MAPPING.items()))
def test_describe_cluster_maps_known_clusters(cluster_id, expected):
    assert core.describe_cluster(cluster_id) == expected


@pytest.mark.parametrize("cluster_id", [-1, 3, 99, None])
def test_describe_cluster_falls_back_for_unknown_clusters(cluster_id):
    assert core.describe_cluster(cluster_id) == core.UNKNOWN_CLUSTER_NAME


@pytest.mark.parametrize(
    "probability, critical",
    [(0.0, False), (0.5, False), (0.500001, True), (1.0, True)],
)
def test_is_critical_risk_uses_strict_threshold(probability, critical):
    assert core.is_critical_risk(probability) is critical


def test_is_critical_risk_honours_custom_threshold():
    assert core.is_critical_risk(0.3, threshold=0.2) is True
    assert core.is_critical_risk(0.3, threshold=0.8) is False


@pytest.mark.parametrize(
    "probability, expected",
    [(0.2, core.STABLE_RISK_LABEL), (0.5, core.STABLE_RISK_LABEL), (0.9, core.CRITICAL_RISK_LABEL)],
)
def test_risk_status_label(probability, expected):
    assert core.risk_status_label(probability) == expected


# ---------------------------------------------------------------------
# End-to-end scoring pipeline
# ---------------------------------------------------------------------
def test_score_student_combines_risk_cohort_and_regulations(rag):
    frame = core.build_input_frame(**form_inputs(arrears=core.ARREARS_LABEL))
    model, scaler, kmeans = DummyModel(0.82), DummyScaler(), DummyKMeans(cluster=2)

    analysis = core.score_student(frame, model, scaler, kmeans, rag_engine=rag)

    assert analysis["risk_probability"] == pytest.approx(0.82)
    assert analysis["cluster_id"] == 2
    assert analysis["cluster_name"] == core.CLUSTER_MAPPING[2]
    assert analysis["status_indicator"] == core.CRITICAL_RISK_LABEL
    assert analysis["is_critical"] is True
    assert ":red[**[PO-302]**]" in analysis["regulations_markdown"]


def test_score_student_scales_features_before_clustering():
    frame = core.build_input_frame(**form_inputs())
    scaler, kmeans = DummyScaler(), DummyKMeans()

    core.score_student(frame, DummyModel(0.1), scaler, kmeans)

    pd.testing.assert_frame_equal(scaler.seen, frame)
    assert kmeans.seen.shape == (1, len(frame.columns))


def test_score_student_without_rag_engine_returns_empty_regulations():
    frame = core.build_input_frame(**form_inputs())

    analysis = core.score_student(frame, DummyModel(0.1), DummyScaler(), DummyKMeans(0))

    assert analysis["regulations_markdown"] == ""
    assert analysis["is_critical"] is False
    assert analysis["status_indicator"] == core.STABLE_RISK_LABEL


def test_score_student_passes_threshold_to_rag_engine(rag):
    frame = core.build_input_frame(**form_inputs(arrears=core.ARREARS_LABEL))

    analysis = core.score_student(
        frame, DummyModel(0.4), DummyScaler(), DummyKMeans(0), rag_engine=rag, threshold=1.01
    )

    assert analysis["regulations_markdown"] == core.BELOW_THRESHOLD_MESSAGE


def test_score_student_with_real_artifacts_produces_consistent_output(rag):
    joblib = pytest.importorskip("joblib")
    model_dir = core.MODEL_DIR
    if not (model_dir / core.MODEL_FILENAME).exists():
        pytest.skip("packaged .pkl artifacts unavailable")

    model, scaler, kmeans, feature_columns = core.load_analytics_assets(model_dir)
    frame = core.build_input_frame(
        **form_inputs(ects_s1=10, ects_s2=10, grade_s1=4.5, grade_s2=4.8),
        feature_columns=feature_columns,
    )

    analysis = core.score_student(frame, model, scaler, kmeans, rag_engine=rag)

    assert 0.0 <= analysis["risk_probability"] <= 1.0
    assert analysis["cluster_name"] != core.UNKNOWN_CLUSTER_NAME
    assert analysis["status_indicator"] == core.risk_status_label(
        analysis["risk_probability"]
    )
    assert joblib is not None
