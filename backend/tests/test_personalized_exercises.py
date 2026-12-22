from typing import Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.security import VerifiedUser, verify_firebase_token
from app.api.routes import assessment as assessment_routes
from app.schemas.assessment import AssessmentReportResponse, DimensionResultSchema
from app.services.exercise_generator import PersonalizedExerciseGenerator
from tests.conftest import FakeTransactionalFirestore


def _make_report(
    *,
    session_id: str = "sess_ex_001",
    overall_score: Optional[float] = 74.0,
    tier: Optional[str] = "COMPETENT",
    dims: dict[str, DimensionResultSchema],
) -> AssessmentReportResponse:
    return AssessmentReportResponse(
        assessment_id=f"asmt_{session_id}",
        session_id=session_id,
        status="COMPLETED",
        schema_version="1.0",
        rubric_version="rubric-v1.0",
        pipeline_version="assessment-v0.1",
        evaluated_turn_count=3,
        overall_score=overall_score,
        overall_confidence=0.82,
        learning_tier_recommendation=tier,  # type: ignore[arg-type]
        dimension_results=dims,
        requested_at=1000,
        started_at=1001,
        completed_at=1005,
        updated_at=1005,
    )


def _dim(
    score: Optional[float],
    *,
    status: str = "SCORED",
    areas: Optional[list[str]] = None,
    summary: str = "",
) -> DimensionResultSchema:
    return DimensionResultSchema(
        score=score,
        confidence=0.85 if score is not None else None,
        status=status,  # type: ignore[arg-type]
        evidence_summary=summary,
        strengths=[],
        areas_to_improve=areas or [],
        evaluator_version="v1",
    )


def test_weak_grammar_prioritizes_articles_and_prepositions() -> None:
    report = _make_report(
        dims={
            "fluency": _dim(90.0),
            "grammar": _dim(
                62.0,
                areas=[
                    "Recurring errors with articles and prepositions.",
                ],
            ),
            "pronunciation": _dim(84.0),
            "vocabulary": _dim(82.0),
            "coherence": _dim(80.0),
        }
    )
    plan = PersonalizedExerciseGenerator().generate(report)
    assert plan.primary_focus_dimension == "grammar"
    assert plan.secondary_focus_dimension is None
    assert len(plan.exercises) == 4
    titles_and_targets = " ".join(
        ex.title.lower() + " " + " ".join(ex.practice_targets)
        for ex in plan.exercises
    )
    assert "article" in titles_and_targets
    assert "preposition" in titles_and_targets
    assert sum(1 for ex in plan.exercises if ex.exercise_type == "SPEAKING_DRILL") >= 2


def test_weak_pronunciation_injects_flagged_words_and_prosody() -> None:
    report = _make_report(
        dims={
            "fluency": _dim(88.0),
            "grammar": _dim(82.0),
            "pronunciation": _dim(
                60.1,
                areas=[
                    "Focus on prosody and word stress rhythm.",
                    "Practice flagged words such as: the, i'm, that",
                ],
            ),
            "vocabulary": _dim(81.0),
            "coherence": _dim(79.0),
        }
    )
    plan = PersonalizedExerciseGenerator().generate(report)
    assert plan.primary_focus_dimension == "pronunciation"
    assert len(plan.exercises) == 4
    first = plan.exercises[0]
    assert first.exercise_type == "SPEAKING_DRILL"
    assert "the" in first.practice_targets
    assert "i'm" in first.practice_targets
    assert "that" in first.practice_targets
    assert "the, i'm, that" in first.prompt


def test_weak_vocabulary_targets_overused_good() -> None:
    report = _make_report(
        dims={
            "fluency": _dim(86.0),
            "grammar": _dim(82.0),
            "pronunciation": _dim(84.0),
            "vocabulary": _dim(
                54.0,
                areas=["Overused generic word 'good' (7 times); try more specific alternatives."],
            ),
            "coherence": _dim(80.0),
        }
    )
    plan = PersonalizedExerciseGenerator().generate(report)
    assert plan.primary_focus_dimension == "vocabulary"
    assert any("good" in ex.title.lower() for ex in plan.exercises)
    assert sum(1 for ex in plan.exercises if ex.exercise_type == "SPEAKING_DRILL") >= 2


def test_weak_coherence_and_weak_fluency_routing() -> None:
    coh_report = _make_report(
        session_id="sess_coh_weak",
        dims={
            "fluency": _dim(88.0),
            "grammar": _dim(85.0),
            "pronunciation": _dim(82.0),
            "vocabulary": _dim(80.0),
            "coherence": _dim(52.0, areas=["Add contrast connectors like 'however'."]),
        },
    )
    coh_plan = PersonalizedExerciseGenerator().generate(coh_report)
    assert coh_plan.primary_focus_dimension == "coherence"
    assert sum(1 for ex in coh_plan.exercises if ex.exercise_type == "SPEAKING_DRILL") >= 2
    assert sum(1 for ex in coh_plan.exercises if ex.exercise_type == "MULTIPLE_CHOICE") >= 1

    flu_report = _make_report(
        session_id="sess_flu_weak",
        dims={
            "fluency": _dim(58.0, areas=["Reduce long pauses between clauses."]),
            "grammar": _dim(85.0),
            "pronunciation": _dim(82.0),
            "vocabulary": _dim(80.0),
            "coherence": _dim(81.0),
        },
    )
    flu_plan = PersonalizedExerciseGenerator().generate(flu_report)
    assert flu_plan.primary_focus_dimension == "fluency"
    assert all(ex.exercise_type == "SPEAKING_DRILL" for ex in flu_plan.exercises)


def test_two_weak_dimensions_returns_three_plus_two() -> None:
    report = _make_report(
        dims={
            "fluency": _dim(89.0),
            "grammar": _dim(68.0, areas=["Recurring preposition and article issues."]),
            "pronunciation": _dim(60.1, areas=["Practice flagged words such as: the, i'm, that"]),
            "vocabulary": _dim(80.0),
            "coherence": _dim(79.0),
        }
    )
    plan = PersonalizedExerciseGenerator().generate(report)
    assert plan.primary_focus_dimension == "pronunciation"
    assert plan.secondary_focus_dimension == "grammar"
    assert len(plan.exercises) == 5
    assert sum(1 for ex in plan.exercises if ex.target_dimension == "pronunciation") == 3
    assert sum(1 for ex in plan.exercises if ex.target_dimension == "grammar") == 2


def test_all_strong_dimensions_returns_polish_drills_and_deterministic() -> None:
    report = _make_report(
        overall_score=90.2,
        tier="ADVANCED",
        dims={
            "fluency": _dim(93.0),
            "grammar": _dim(91.0),
            "pronunciation": _dim(89.0),
            "vocabulary": _dim(88.0),
            "coherence": _dim(90.0),
        },
    )
    gen = PersonalizedExerciseGenerator()
    plan1 = gen.generate(report)
    plan2 = gen.generate(report)
    assert plan1 == plan2
    assert plan1.primary_focus_dimension == "vocabulary"
    assert plan1.secondary_focus_dimension is None
    assert len(plan1.exercises) == 4
    assert "polish" in plan1.plan_summary.lower()


def _build_exercises_test_client(db: FakeTransactionalFirestore) -> TestClient:
    from app.core.config import Settings

    app = FastAPI()
    app.include_router(assessment_routes.router, prefix="/api/v1")
    app.dependency_overrides[verify_firebase_token] = lambda: VerifiedUser(
        uid="uid_alice", email="alice@example.com"
    )
    app.dependency_overrides[assessment_routes.get_assessment_service] = (
        lambda: assessment_routes.get_assessment_service(
            db=db, settings=Settings(app_env="test")
        )
    )
    return TestClient(app)


def _seed_session_and_report(
    db: FakeTransactionalFirestore,
    *,
    session_id: str,
    report_status: Optional[str],
    dims: Optional[dict] = None,
) -> None:
    db.collection("session_owners").document(session_id).set({"uid": "uid_alice"})
    db.collection("users").document("uid_alice").collection("sessions").document(session_id).set(
        {"sessionId": session_id, "uid": "uid_alice", "status": "COMPLETED", "turnCount": 3}
    )
    if report_status is not None:
        db.collection("users").document("uid_alice").collection("reports").document(session_id).set(
            {
                "assessmentId": f"asmt_{session_id}",
                "sessionId": session_id,
                "uid": "uid_alice",
                "status": report_status,
                "progressStage": "DONE" if report_status == "COMPLETED" else "EVALUATING",
                "schemaVersion": "1.0",
                "rubricVersion": "rubric-v1.0",
                "pipelineVersion": "assessment-v0.1",
                "evaluatedTurnCount": 3,
                "overallScore": 76.0 if dims else None,
                "overallConfidence": 0.80 if dims else None,
                "learningTierRecommendation": "COMPETENT" if dims else None,
                "dimensionResults": dims or {},
                "strengths": [],
                "areasToImprove": [],
                "modelVersions": {},
                "requestedAt": 1000,
                "startedAt": 1001,
                "completedAt": 1005,
                "updatedAt": 1005,
            }
        )


def test_exercises_endpoint_200_404_and_409() -> None:
    db = FakeTransactionalFirestore()
    _seed_session_and_report(
        db,
        session_id="sess_ready_001",
        report_status="COMPLETED",
        dims={
            "fluency": {
                "score": 88.0,
                "confidence": 0.85,
                "status": "SCORED",
                "evidenceSummary": "Good pace.",
                "strengths": [],
                "areasToImprove": [],
                "evaluatorVersion": "fluency-v1",
            },
            "grammar": {
                "score": 66.0,
                "confidence": 0.80,
                "status": "SCORED",
                "evidenceSummary": "Article errors.",
                "strengths": [],
                "areasToImprove": ["Review articles and prepositions."],
                "evaluatorVersion": "grammar-v1",
            },
        },
    )
    _seed_session_and_report(db, session_id="sess_missing_rep", report_status=None)
    _seed_session_and_report(db, session_id="sess_pending_rep", report_status="PROCESSING")
    _seed_session_and_report(db, session_id="sess_empty_dims", report_status="COMPLETED", dims={})

    client = _build_exercises_test_client(db)

    ok = client.get("/api/v1/assessment/session/sess_ready_001/exercises")
    assert ok.status_code == 200
    body = ok.json()
    assert body["primary_focus_dimension"] == "grammar"
    assert len(body["exercises"]) == 4

    missing = client.get("/api/v1/assessment/session/sess_missing_rep/exercises")
    assert missing.status_code == 404

    pending = client.get("/api/v1/assessment/session/sess_pending_rep/exercises")
    assert pending.status_code == 409

    empty_dims = client.get("/api/v1/assessment/session/sess_empty_dims/exercises")
    assert empty_dims.status_code == 409


def test_evaluate_speaking_drill_unit_cases() -> None:
    from app.services.speaking_drill_evaluator import evaluate_speaking_drill

    # 1. Strong answer hitting all targets
    strong = evaluate_speaking_drill(
        exercise_id="ex_1",
        target_dimension="coherence",
        transcript="Remote learning helps many students because schedules stay flexible; however, some miss campus life, for example group labs.",
        practice_targets=["because", "however", "for example"],
        min_words=8,
    )
    assert strong.passed is True
    assert strong.score == 100.0
    assert strong.targets_hit == ["because", "however", "for example"]
    assert strong.targets_missed == []

    # 2. Partial target hit (>= 50%) with enough words
    partial = evaluate_speaking_drill(
        exercise_id="ex_2",
        target_dimension="coherence",
        transcript="First I outline my slides and in addition I rehearse the opening twice before presenting.",
        practice_targets=["first", "in addition", "finally"],
        min_words=8,
    )
    assert partial.passed is True
    assert partial.targets_hit == ["first", "in addition"]
    assert partial.targets_missed == ["finally"]
    assert "finally" in partial.feedback.lower()

    # 3. Too short or missing targets -> passed=False
    short_fail = evaluate_speaking_drill(
        exercise_id="ex_3",
        target_dimension="pronunciation",
        transcript="I'm here today.",
        practice_targets=["the", "i'm", "that"],
        min_words=8,
    )
    assert short_fail.passed is False
    assert "i'm" in short_fail.targets_hit
    assert "the" in short_fail.targets_missed
    assert "8 words" in short_fail.feedback

    # 4. Empty/silent transcript
    empty = evaluate_speaking_drill(
        exercise_id="ex_4",
        target_dimension="fluency",
        transcript="   ",
        practice_targets=["steady tempo"],
        min_words=8,
    )
    assert empty.passed is False
    assert empty.score == 0.0
    assert empty.word_count == 0
    assert empty.targets_missed == ["steady tempo"]


def test_evaluate_speaking_endpoint_200_cleanup_and_422(monkeypatch, tmp_path) -> None:
    import tempfile as _tempfile
    from app.services.stt_service import SttTranscriptionResult

    created_temps: list[str] = []
    real_named_temp = _tempfile.NamedTemporaryFile

    def _tracking_temp(*args, **kwargs):
        f = real_named_temp(*args, dir=str(tmp_path), **kwargs)
        created_temps.append(f.name)
        return f

    monkeypatch.setattr(_tempfile, "NamedTemporaryFile", _tracking_temp)

    class _StubSttService:
        def transcribe_wav_bytes(self, *, wav_bytes: bytes, fallback_duration_sec: float):
            return SttTranscriptionResult(
                transcript="I visited the museum on Monday, decided to take notes, and completed my summary.",
                duration_sec=4.0,
                words=[],
            )

    db = FakeTransactionalFirestore()
    app = FastAPI()
    app.include_router(assessment_routes.router, prefix="/api/v1")
    app.dependency_overrides[verify_firebase_token] = lambda: VerifiedUser(
        uid="uid_alice", email="alice@example.com"
    )
    app.dependency_overrides[assessment_routes.get_exercise_stt_service] = (
        lambda: _StubSttService()
    )
    client = TestClient(app)

    ok = client.post(
        "/api/v1/assessment/exercises/evaluate-speaking",
        files={"audio": ("drill.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={
            "exercise_id": "ex_gram_speak_1",
            "target_dimension": "grammar",
            "practice_targets_json": '["visited", "decided", "completed"]',
            "min_words": "8",
        },
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["passed"] is True
    assert body["score"] == 100.0
    assert body["targets_hit"] == ["visited", "decided", "completed"]
    assert len(created_temps) == 1
    import os
    assert not os.path.exists(created_temps[0])

    empty_audio = client.post(
        "/api/v1/assessment/exercises/evaluate-speaking",
        files={"audio": ("empty.wav", b"", "audio/wav")},
        data={
            "exercise_id": "ex_gram_speak_1",
            "target_dimension": "grammar",
            "practice_targets_json": "[]",
            "min_words": "8",
        },
    )
    assert empty_audio.status_code == 422

    bad_targets = client.post(
        "/api/v1/assessment/exercises/evaluate-speaking",
        files={"audio": ("drill.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={
            "exercise_id": "ex_gram_speak_1",
            "target_dimension": "grammar",
            "practice_targets_json": "{not-a-list}",
            "min_words": "8",
        },
    )
    assert bad_targets.status_code == 422
