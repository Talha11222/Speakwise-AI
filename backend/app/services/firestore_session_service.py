import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal, Optional

from google.cloud import firestore

from app.schemas.conversation import (
    ConversationMessageSchema,
    SessionSummarySchema,
    TopicItem,
)

COLLECTION_USERS = "users"
COLLECTION_SESSIONS = "sessions"
COLLECTION_TURNS = "turns"
COLLECTION_REPORTS = "reports"
COLLECTION_SESSION_OWNERS = "session_owners"
COLLECTION_ASSESSMENT_JOB_QUEUE = "assessment_job_queue"
OPENING_TURN_ID = "opening"


class SessionNotFoundError(Exception):
    pass


class SessionOwnershipError(Exception):
    pass


class SessionClosedError(Exception):
    pass


class TurnInFlightError(Exception):
    pass


@dataclass(frozen=True)
class UserLearnerContext:
    learning_tier: str
    speaking_goal: Optional[str]


@dataclass(frozen=True)
class TurnReservation:
    action: Literal["REPLAY_COMPLETED", "GENERATE_AI_NEW", "GENERATE_AI_RETRY"]
    turn_data: dict[str, Any]
    session_data: dict[str, Any]


def _now_ms() -> int:
    return int(time.time() * 1000)


def session_dict_to_schema(data: dict[str, Any]) -> SessionSummarySchema:
    return SessionSummarySchema(
        session_id=str(data["sessionId"]),
        topic_id=str(data.get("topicId", "")),
        topic_title=str(data.get("topicTitle", "")),
        topic_category=str(data.get("topicCategory", "")),
        learning_tier=str(data.get("learningTier", "FOUNDATION")),
        status="COMPLETED" if data.get("status") == "COMPLETED" else "ACTIVE",
        turn_count=int(data.get("turnCount", 0)),
        last_message_preview=str(data.get("lastMessagePreview", "")),
        started_at=int(data.get("startedAt", 0)),
        updated_at=int(data.get("updatedAt", 0)),
        ended_at=int(data.get("endedAt", 0)),
    )


def build_turn_messages(
    turn_id: str, turn_data: dict[str, Any]
) -> tuple[ConversationMessageSchema, Optional[ConversationMessageSchema]]:
    turn_number = int(turn_data["turnNumber"])
    user_msg = ConversationMessageSchema(
        message_id=f"{turn_id}_user",
        turn_number=turn_number,
        sequence_index=(2 * turn_number) - 1,
        role="user",
        text=str(turn_data["userTranscript"]),
        audio_duration_sec=float(turn_data.get("audioDurationSec", 0.0)),
        created_at=int(turn_data.get("userCreatedAt", 0)),
    )
    ai_reply = turn_data.get("aiReply")
    ai_status = turn_data.get("aiStatus")
    if ai_status == "COMPLETED" and isinstance(ai_reply, str) and ai_reply.strip():
        ai_msg: Optional[ConversationMessageSchema] = ConversationMessageSchema(
            message_id=f"{turn_id}_ai",
            turn_number=turn_number,
            sequence_index=2 * turn_number,
            role="assistant",
            text=ai_reply,
            audio_duration_sec=0.0,
            created_at=int(turn_data.get("aiCreatedAt", 0)),
        )
    else:
        ai_msg = None
    return user_msg, ai_msg


class FirestoreSessionService:
    """
    Authoritative Firestore persistence service for conversation sessions and turns.
    Every path and operation enforces ownership against `verified_uid` because
    Firebase Admin SDK bypasses client Firestore Security Rules.
    """

    def __init__(self, db: Any, pending_turn_stale_seconds: int = 30) -> None:
        self._db = db
        self._stale_ms = max(5, pending_turn_stale_seconds) * 1000

    def _user_ref(self, uid: str):
        return self._db.collection(COLLECTION_USERS).document(uid)

    def _session_ref(self, uid: str, session_id: str):
        return (
            self._user_ref(uid)
            .collection(COLLECTION_SESSIONS)
            .document(session_id)
        )

    def _owner_ref(self, session_id: str):
        return self._db.collection(COLLECTION_SESSION_OWNERS).document(session_id)

    def get_user_learner_context(self, verified_uid: str) -> UserLearnerContext:
        snap = self._user_ref(verified_uid).get()
        if not snap.exists:
            return UserLearnerContext(learning_tier="FOUNDATION", speaking_goal=None)
        data = snap.to_dict() or {}
        tier = str(data.get("learningTier") or "FOUNDATION").upper()
        if tier not in ("FOUNDATION", "DEVELOPING", "COMPETENT", "ADVANCED"):
            tier = "FOUNDATION"
        goal = data.get("speakingGoal")
        clean_goal = goal.strip() if isinstance(goal, str) and goal.strip() else None
        return UserLearnerContext(learning_tier=tier, speaking_goal=clean_goal)

    def verify_active_session_ownership(
        self, verified_uid: str, session_id: str, require_active: bool = True
    ) -> dict[str, Any]:
        owner_snap = self._owner_ref(session_id).get()
        if owner_snap.exists:
            owner_uid = (owner_snap.to_dict() or {}).get("uid")
            if owner_uid != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to access this conversation session."
                )

        session_snap = self._session_ref(verified_uid, session_id).get()
        if not session_snap.exists:
            raise SessionNotFoundError("Conversation session not found.")

        data = session_snap.to_dict() or {}
        if data.get("uid") != verified_uid:
            raise SessionOwnershipError(
                "You do not have permission to access this conversation session."
            )
        if require_active and data.get("status") != "ACTIVE":
            raise SessionClosedError("Conversation session has already ended.")
        return data

    def create_session_with_opening(
        self,
        verified_uid: str,
        topic: TopicItem,
        learning_tier: str,
        opening_text: str,
    ) -> tuple[SessionSummarySchema, ConversationMessageSchema]:
        session_id = uuid.uuid4().hex
        now_ms = _now_ms()

        session_doc = {
            "sessionId": session_id,
            "uid": verified_uid,
            "topicId": topic.topic_id,
            "topicTitle": topic.title,
            "topicCategory": topic.category,
            "topicDescription": topic.description,
            "learningTier": learning_tier,
            "status": "ACTIVE",
            "turnCount": 0,
            "openingPrompt": opening_text,
            "lastMessagePreview": opening_text[:120],
            "startedAt": now_ms,
            "updatedAt": now_ms,
            "endedAt": 0,
        }
        opening_turn_doc = {
            "turnId": OPENING_TURN_ID,
            "turnNumber": 0,
            "userTranscript": "",
            "audioDurationSec": 0.0,
            "userCreatedAt": 0,
            "pendingStartedAt": 0,
            "aiReply": opening_text,
            "aiStatus": "COMPLETED",
            "aiErrorCode": None,
            "aiCreatedAt": now_ms,
        }

        session_ref = self._session_ref(verified_uid, session_id)
        opening_ref = session_ref.collection(COLLECTION_TURNS).document(OPENING_TURN_ID)
        owner_ref = self._owner_ref(session_id)

        batch = self._db.batch()
        batch.set(owner_ref, {"sessionId": session_id, "uid": verified_uid, "createdAt": now_ms})
        batch.set(session_ref, session_doc)
        batch.set(opening_ref, opening_turn_doc)
        batch.commit()

        opening_message = ConversationMessageSchema(
            message_id="opening_ai",
            turn_number=0,
            sequence_index=0,
            role="assistant",
            text=opening_text,
            audio_duration_sec=0.0,
            created_at=now_ms,
        )
        return session_dict_to_schema(session_doc), opening_message

    def reserve_or_replay_user_turn(
        self,
        verified_uid: str,
        session_id: str,
        client_turn_id: str,
        user_transcript: str,
        duration_sec: float,
    ) -> TurnReservation:
        """
        Phase 1 of turn handling: executes inside a Firestore transaction so simultaneous
        requests cannot allocate duplicate turn numbers or corrupt `turnCount`, and persists
        `userTranscript` BEFORE any Gemini call is made.
        """
        owner_ref = self._owner_ref(session_id)
        session_ref = self._session_ref(verified_uid, session_id)
        turn_ref = session_ref.collection(COLLECTION_TURNS).document(client_turn_id)
        stale_ms = self._stale_ms

        @firestore.transactional
        def _tx_reserve(transaction) -> TurnReservation:
            # All reads strictly precede all writes so transaction retries remain pure.
            owner_snap = owner_ref.get(transaction=transaction)
            if owner_snap.exists:
                owner_uid = (owner_snap.to_dict() or {}).get("uid")
                if owner_uid != verified_uid:
                    raise SessionOwnershipError(
                        "You do not have permission to access this conversation session."
                    )

            session_snap = session_ref.get(transaction=transaction)
            if not session_snap.exists:
                raise SessionNotFoundError("Conversation session not found.")

            session_data = dict(session_snap.to_dict() or {})
            if session_data.get("uid") != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to access this conversation session."
                )

            turn_snap = turn_ref.get(transaction=transaction)
            now_ms = _now_ms()

            if turn_snap.exists:
                turn_data = dict(turn_snap.to_dict() or {})
                ai_status = turn_data.get("aiStatus")
                ai_reply = turn_data.get("aiReply")

                if ai_status == "COMPLETED" and isinstance(ai_reply, str) and ai_reply.strip():
                    return TurnReservation(
                        action="REPLAY_COMPLETED",
                        turn_data=turn_data,
                        session_data=session_data,
                    )

                if session_data.get("status") != "ACTIVE":
                    raise SessionClosedError("Conversation session has already ended.")

                if ai_status == "PENDING":
                    pending_since = int(
                        turn_data.get("pendingStartedAt", turn_data.get("userCreatedAt", 0))
                    )
                    if (now_ms - pending_since) < stale_ms:
                        raise TurnInFlightError(
                            "This speaking turn is currently being processed."
                        )

                # Retry on a previously FAILED (or stale PENDING) turn:
                # Preserve existing `turnNumber` and `userTranscript`; do NOT increment `turnCount`.
                retried_turn = {
                    **turn_data,
                    "aiStatus": "PENDING",
                    "aiErrorCode": None,
                    "pendingStartedAt": now_ms,
                }
                transaction.set(turn_ref, retried_turn)
                transaction.update(session_ref, {"updatedAt": now_ms})
                return TurnReservation(
                    action="GENERATE_AI_RETRY",
                    turn_data=retried_turn,
                    session_data={**session_data, "updatedAt": now_ms},
                )

            if session_data.get("status") != "ACTIVE":
                raise SessionClosedError("Conversation session has already ended.")

            next_turn_number = int(session_data.get("turnCount", 0)) + 1
            new_turn = {
                "turnId": client_turn_id,
                "turnNumber": next_turn_number,
                "userTranscript": user_transcript,
                "audioDurationSec": round(float(duration_sec), 2),
                "userCreatedAt": now_ms,
                "pendingStartedAt": now_ms,
                "aiReply": None,
                "aiStatus": "PENDING",
                "aiErrorCode": None,
                "aiCreatedAt": 0,
            }
            session_updates = {
                "turnCount": next_turn_number,
                "lastMessagePreview": user_transcript[:120],
                "updatedAt": now_ms,
            }
            transaction.set(turn_ref, new_turn)
            transaction.update(session_ref, session_updates)
            return TurnReservation(
                action="GENERATE_AI_NEW",
                turn_data=new_turn,
                session_data={**session_data, **session_updates},
            )

        transaction = self._db.transaction()
        return _tx_reserve(transaction)

    def load_history_before_turn(
        self, verified_uid: str, session_id: str, before_turn_number: int
    ) -> list[tuple[str, str]]:
        """Loads ordered `(role, text)` history strictly prior to `before_turn_number`."""
        turns_col = self._session_ref(verified_uid, session_id).collection(COLLECTION_TURNS)
        snapshots = list(turns_col.stream())
        docs = [snap.to_dict() or {} for snap in snapshots]
        docs.sort(key=lambda d: int(d.get("turnNumber", 0)))

        history: list[tuple[str, str]] = []
        for doc in docs:
            t_num = int(doc.get("turnNumber", 0))
            if t_num >= before_turn_number:
                continue
            if t_num == 0:
                opening = doc.get("aiReply")
                if isinstance(opening, str) and opening.strip():
                    history.append(("assistant", opening.strip()))
            else:
                u_text = doc.get("userTranscript")
                if isinstance(u_text, str) and u_text.strip():
                    history.append(("user", u_text.strip()))
                a_text = doc.get("aiReply")
                if doc.get("aiStatus") == "COMPLETED" and isinstance(a_text, str) and a_text.strip():
                    history.append(("assistant", a_text.strip()))
        return history

    def mark_turn_completed(
        self,
        verified_uid: str,
        session_id: str,
        client_turn_id: str,
        ai_reply: str,
    ) -> dict[str, Any]:
        now_ms = _now_ms()
        session_ref = self._session_ref(verified_uid, session_id)
        turn_ref = session_ref.collection(COLLECTION_TURNS).document(client_turn_id)

        turn_updates = {
            "aiReply": ai_reply,
            "aiStatus": "COMPLETED",
            "aiErrorCode": None,
            "aiCreatedAt": now_ms,
        }
        batch = self._db.batch()
        batch.update(turn_ref, turn_updates)
        batch.update(
            session_ref,
            {
                "lastMessagePreview": ai_reply[:120],
                "updatedAt": now_ms,
            },
        )
        batch.commit()

        final_snap = turn_ref.get()
        return final_snap.to_dict() or turn_updates

    def mark_turn_failed(
        self,
        verified_uid: str,
        session_id: str,
        client_turn_id: str,
        error_code: str,
    ) -> None:
        now_ms = _now_ms()
        session_ref = self._session_ref(verified_uid, session_id)
        turn_ref = session_ref.collection(COLLECTION_TURNS).document(client_turn_id)
        turn_ref.update(
            {
                "aiStatus": "FAILED",
                "aiErrorCode": error_code,
                "pendingStartedAt": 0,
            }
        )
        session_ref.update({"updatedAt": now_ms})

    def end_session(
        self, verified_uid: str, session_id: str
    ) -> SessionSummarySchema:
        owner_ref = self._owner_ref(session_id)
        session_ref = self._session_ref(verified_uid, session_id)

        @firestore.transactional
        def _tx_end(transaction) -> dict[str, Any]:
            owner_snap = owner_ref.get(transaction=transaction)
            if owner_snap.exists:
                owner_uid = (owner_snap.to_dict() or {}).get("uid")
                if owner_uid != verified_uid:
                    raise SessionOwnershipError(
                        "You do not have permission to modify this conversation session."
                    )

            session_snap = session_ref.get(transaction=transaction)
            if not session_snap.exists:
                raise SessionNotFoundError("Conversation session not found.")

            data = dict(session_snap.to_dict() or {})
            if data.get("uid") != verified_uid:
                raise SessionOwnershipError(
                    "You do not have permission to modify this conversation session."
                )

            if data.get("status") == "COMPLETED":
                return data

            now_ms = _now_ms()
            updates = {
                "status": "COMPLETED",
                "endedAt": now_ms,
                "updatedAt": now_ms,
            }
            transaction.update(session_ref, updates)
            return {**data, **updates}

        transaction = self._db.transaction()
        updated = _tx_end(transaction)
        return session_dict_to_schema(updated)
