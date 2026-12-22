from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import vocabulary as vocabulary_routes
from app.core.security import VerifiedUser, verify_firebase_token
from app.services.word_of_five_hours_service import (
    CURATED_WORDS,
    WINDOW_SECONDS,
    WordOfFiveHoursService,
)
from tests.conftest import FakeTransactionalFirestore


def test_five_hour_window_stability_and_rotation() -> None:
    db = FakeTransactionalFirestore()
    svc = WordOfFiveHoursService(db=db, dictionary_fetcher=lambda _w: None)

    t0 = 1_800_000_000  # Exact multiple of 18,000
    w1_a = svc.get_current_word("uid_alice", now_epoch=t0 + 100)
    w1_b = svc.get_current_word("uid_alice", now_epoch=t0 + 3600)

    assert w1_a.slot_id == w1_b.slot_id
    assert w1_a.word == w1_b.word
    assert w1_a.acknowledged is False
    assert w1_a.next_word_at == t0 + WINDOW_SECONDS
    assert w1_a.seconds_until_next == WINDOW_SECONDS - 100

    # Acknowledge in slot 1
    ack = svc.acknowledge_current_word("uid_alice", now_epoch=t0 + 4000)
    assert ack.acknowledged is True
    assert ack.learnt_words_count == 1

    # Advance 5 hours into next slot -> new word, acknowledged=False
    w2 = svc.get_current_word("uid_alice", now_epoch=t0 + WINDOW_SECONDS + 5)
    assert w2.slot_id != w1_a.slot_id
    assert w2.word != w1_a.word
    assert w2.acknowledged is False
    assert w2.learnt_words_count == 1


def test_acknowledge_is_idempotent_and_tracks_newest_first() -> None:
    db = FakeTransactionalFirestore()
    svc = WordOfFiveHoursService(db=db, dictionary_fetcher=lambda _w: None)

    t0 = 1_800_000_000
    first = svc.acknowledge_current_word("uid_alice", now_epoch=t0 + 50)
    second = svc.acknowledge_current_word("uid_alice", now_epoch=t0 + 500)

    assert first.learnt_words_count == 1
    assert second.learnt_words_count == 1
    assert second.learnt_words[0].learned_at == t0 + 50

    # Acknowledge a second word in next 5-hour slot -> newest-first ordering
    third = svc.acknowledge_current_word("uid_alice", now_epoch=t0 + WINDOW_SECONDS + 10)
    assert third.learnt_words_count == 2
    assert third.learnt_words[0].learned_at == t0 + WINDOW_SECONDS + 10
    assert third.learnt_words[1].learned_at == t0 + 50


def test_dictionary_api_parsing_and_graceful_fallback() -> None:
    assert len(CURATED_WORDS) == 48

    def _ok_fetcher(word: str):
        return [
            {
                "word": word,
                "phonetic": "/fəˈnetɪk/",
                "meanings": [
                    {
                        "partOfSpeech": "adjective",
                        "definitions": [
                            {
                                "definition": f"Live API definition for {word}.",
                                "example": f"Live API example using {word}.",
                            }
                        ],
                    }
                ],
            }
        ]

    db = FakeTransactionalFirestore()
    svc_ok = WordOfFiveHoursService(db=db, dictionary_fetcher=_ok_fetcher)
    res_ok = svc_ok.get_current_word("uid_alice", now_epoch=1_800_000_000)
    assert res_ok.source == "dictionary_api"
    assert res_ok.phonetic == "/fəˈnetɪk/"
    assert res_ok.definition.startswith("Live API definition")
    assert res_ok.example.startswith("Live API example")

    def _failing_fetcher(_word: str):
        raise TimeoutError("Simulated network timeout")

    svc_err = WordOfFiveHoursService(db=db, dictionary_fetcher=_failing_fetcher)
    res_err = svc_err.get_current_word("uid_alice", now_epoch=1_800_000_000)
    assert res_err.source == "curated_fallback"
    assert len(res_err.definition) > 0
    assert len(res_err.example) > 0


def test_vocabulary_endpoints_get_and_acknowledge() -> None:
    db = FakeTransactionalFirestore()
    svc = WordOfFiveHoursService(db=db, dictionary_fetcher=lambda _w: None)

    app = FastAPI()
    app.include_router(vocabulary_routes.router, prefix="/api/v1")
    app.dependency_overrides[verify_firebase_token] = lambda: VerifiedUser(
        uid="uid_alice", email="alice@example.com"
    )
    app.dependency_overrides[vocabulary_routes.get_word_of_five_hours_service] = (
        lambda: svc
    )
    client = TestClient(app)

    r_get = client.get("/api/v1/vocabulary/word-of-five-hours")
    assert r_get.status_code == 200
    body_get = r_get.json()
    assert body_get["acknowledged"] is False
    assert body_get["window_hours"] == 5
    assert body_get["learnt_words_count"] == 0

    r_post = client.post("/api/v1/vocabulary/word-of-five-hours/acknowledge", json={})
    assert r_post.status_code == 200
    body_post = r_post.json()
    assert body_post["acknowledged"] is True
    assert body_post["learnt_words_count"] == 1
    assert body_post["learnt_words"][0]["word"] == body_get["word"]
