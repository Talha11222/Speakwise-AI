import time
from dataclasses import dataclass
from typing import Any, Literal, Optional

from google.cloud import firestore
from pydantic import ValidationError

from app.schemas.conversation import validate_safe_doc_id
from app.schemas.turn_evidence import TurnEvidenceDocumentSchema
from app.services.firestore_session_service import (
    COLLECTION_SESSION_OWNERS,
    COLLECTION_SESSIONS,
    COLLECTION_TURNS,
    COLLECTION_USERS,
    SessionClosedError,
    SessionNotFoundError,
    SessionOwnershipError,
)

COLLECTION_TURN_EVIDENCE = "turn_evidence"

EvidenceSaveAction = Literal[
    "CREATED",
    "UPDATED_PRE_COMMIT",
    "CREATED_FOR_COMMITTED_TURN",
    "OVERWROTE_FAILED",
    "PRESERVED_COMMITTED",
]

TurnEvidenceLookupState = Literal["PRESENT", "MISSING", "MALFORMED"]


@dataclass(frozen=True)
class EvidenceSaveResult:
    action: EvidenceSaveAction
    evidence: TurnEvidenceDocumentSchema
    written: bool


@dataclass(frozen=True)
class CommittedTurnEvidence:
    turn_id: str
    turn_number: int
    user_transcript: str
    audio_duration_sec: float
    user_created_at: int
    ai_status: str
    evidence_state: TurnEvidenceLookupState
    evidence: Optional[TurnEvidenceDocumentSchema]


@dataclass(frozen=True)
class SessionCommittedEvidenceResult:
    session_id: str
    uid: str
    session_status: str
    committed_turns: list[CommittedTurnEvidence]
    orphan_evidence_count: int
    missing_evidence_count: int
    malformed_evidence_count: int


def _now_ms() -> int:
    return int(time.time() * 1000)


class FirestoreEvidenceService:
    """
    Admin-SDK Firestore service for persisting, retrieving, and joining per-turn
    structured audio evidence at `users/{uid}/sessions/{sessionId}/turn_evidence/{clientTurnId}`.

    Enforces dual ownership checks (`session_owners/{sessionId}` and
    `users/{uid}/sessions/{sessionId}`) and strict committed-turn association.
    """

    def __init__(self, db: Any) -> None:
        self._db = db

    def _owner_ref(self, session_id: str):
        return self._db.collection(COLLECTION_SESSION_OWNERS).document(session_id)

    def _session_ref(self, uid: str, session_id: str):
        return (
            self._db.collection(COLLECTION_USERS)
            .document(uid)
            .collection(COLLECTION_SESSIONS)
            .document(session_id)
        )

    def _turn_ref(self, uid: str, session_id: str, client_turn_id: str):
        return self._session_ref(uid, session_id).collection(COLLECTION_TURNS).document(
            client_turn_id
        )

    def _evidence_ref(self, uid: str, session_id: str, client_turn_id: str):
        return (
            self._session_ref(uid, session_id)
            .collection(COLLECTION_TURN_EVIDENCE)
            .document(client_turn_id)
        )

    def _verify_dual_ownership(
        self,
        *,
        verified_uid: str,
        session_id: str,
        owner_snap: Any,
        session_snap: Any,
    ) -> dict[str, Any]:
        if not owner_snap.exists:
            if not session_snap.exists:
                raise SessionNotFoundError("Conversation session not found.")
            raise SessionOwnershipError(
                "Session ownership record is missing; access denied."
            )

        owner_uid = (owner_snap.to_dict() or {}).get("uid")
        if owner_uid != verified_uid:
            raise SessionOwnershipError(
                "You do not have permission to access this conversation session."
            )

        if not session_snap.exists:
            raise SessionNotFoundError("Conversation session not found.")

        session_data = dict(session_snap.to_dict() or {})
        if session_data.get("uid") != verified_uid:
            raise SessionOwnershipError(
                "You do not have permission to access this conversation session."
            )
        return session_data

    def save_turn_evidence(
        self,
        *,
        verified_uid: str,
        session_id: str,
        client_turn_id: str,
        evidence: TurnEvidenceDocumentSchema,
    ) -> EvidenceSaveResult:
        """
        Transactionally and idempotently persists compact structured evidence under
        `users/{verified_uid}/sessions/{session_id}/turn_evidence/{client_turn_id}`.

        - Completes all Firestore reads strictly before any write.
        - Rejects cross-user access and closed sessions.
        - Prevents stale duplicate STT requests from overwriting valid (`COMPLETED` or
          `PARTIAL`) evidence for an already committed conversation turn, while still
          allowing safe retry when prior evidence failed or was missing.
        """
        clean_uid = (verified_uid or "").strip()
        if not clean_uid:
            raise SessionOwnershipError("Verified user UID is required.")
        clean_session_id = validate_safe_doc_id(session_id, "session_id")
        clean_turn_id = validate_safe_doc_id(client_turn_id, "client_turn_id")

        if (
            evidence.uid != clean_uid
            or evidence.session_id != clean_session_id
            or evidence.turn_id != clean_turn_id
        ):
            raise ValueError(
                "Turn evidence identifiers must match the verified UID, session_id, and client_turn_id."
            )

        owner_ref = self._owner_ref(clean_session_id)
        session_ref = self._session_ref(clean_uid, clean_session_id)
        turn_ref = self._turn_ref(clean_uid, clean_session_id, clean_turn_id)
        evidence_ref = self._evidence_ref(clean_uid, clean_session_id, clean_turn_id)

        @firestore.transactional
        def _tx_save(transaction) -> EvidenceSaveResult:
            # All reads strictly precede all writes for Firestore transaction safety.
            owner_snap = owner_ref.get(transaction=transaction)
            session_snap = session_ref.get(transaction=transaction)
            turn_snap = turn_ref.get(transaction=transaction)
            existing_evidence_snap = evidence_ref.get(transaction=transaction)

            session_data = self._verify_dual_ownership(
                verified_uid=clean_uid,
                session_id=clean_session_id,
                owner_snap=owner_snap,
                session_snap=session_snap,
            )
            session_status = session_data.get("status")
            turn_committed = turn_snap.exists

            if session_status not in ("ACTIVE", "COMPLETED"):
                raise SessionClosedError(
                    "Conversation session is not in a valid state for evidence persistence."
                )
            if session_status == "COMPLETED" and not turn_committed:
                raise SessionClosedError("Conversation session has already ended.")

            existing_raw = existing_evidence_snap.to_dict() if existing_evidence_snap.exists else None
            existing_parsed = self._parse_evidence_doc(
                raw_data=existing_raw,
                expected_uid=clean_uid,
                expected_session_id=clean_session_id,
                expected_turn_id=clean_turn_id,
            )

            # Committed-turn protection: never let a stale duplicate STT overwrite
            # valid (COMPLETED / PARTIAL) evidence for an already committed turn,
            # whether the session is ACTIVE or COMPLETED.
            if (
                turn_committed
                and existing_parsed is not None
                and existing_parsed.extraction_status in ("COMPLETED", "PARTIAL")
            ):
                return EvidenceSaveResult(
                    action="PRESERVED_COMMITTED",
                    evidence=existing_parsed,
                    written=False,
                )

            # After session completion, recovery is strictly limited to an already
            # committed turn whose evidence is missing or FAILED.
            if (
                session_status == "COMPLETED"
                and existing_evidence_snap.exists
                and (existing_parsed is None or existing_parsed.extraction_status != "FAILED")
            ):
                raise SessionClosedError(
                    "Conversation session has already ended and existing evidence cannot be overwritten."
                )

            now_ms = _now_ms()
            preserved_created_at = (
                existing_parsed.created_at
                if existing_parsed is not None and existing_parsed.created_at > 0
                else (evidence.created_at if evidence.created_at > 0 else now_ms)
            )
            final_evidence = evidence.model_copy(
                update={
                    "created_at": preserved_created_at,
                    "updated_at": now_ms,
                }
            )
            payload = final_evidence.model_dump(mode="json")

            if turn_committed and existing_evidence_snap.exists:
                action: EvidenceSaveAction = "OVERWROTE_FAILED"
            elif turn_committed:
                action = "CREATED_FOR_COMMITTED_TURN"
            elif existing_evidence_snap.exists:
                action = "UPDATED_PRE_COMMIT"
            else:
                action = "CREATED"

            transaction.set(evidence_ref, payload)
            return EvidenceSaveResult(
                action=action,
                evidence=final_evidence,
                written=True,
            )

        transaction = self._db.transaction()
        return _tx_save(transaction)

    def get_turn_evidence(
        self,
        *,
        verified_uid: str,
        session_id: str,
        client_turn_id: str,
    ) -> Optional[TurnEvidenceDocumentSchema]:
        """Retrieves a single turn's evidence after dual ownership verification."""
        clean_uid = (verified_uid or "").strip()
        if not clean_uid:
            raise SessionOwnershipError("Verified user UID is required.")
        clean_session_id = validate_safe_doc_id(session_id, "session_id")
        clean_turn_id = validate_safe_doc_id(client_turn_id, "client_turn_id")

        owner_snap = self._owner_ref(clean_session_id).get()
        session_snap = self._session_ref(clean_uid, clean_session_id).get()
        self._verify_dual_ownership(
            verified_uid=clean_uid,
            session_id=clean_session_id,
            owner_snap=owner_snap,
            session_snap=session_snap,
        )

        ev_snap = self._evidence_ref(clean_uid, clean_session_id, clean_turn_id).get()
        if not ev_snap.exists:
            return None
        return self._parse_evidence_doc(
            raw_data=ev_snap.to_dict(),
            expected_uid=clean_uid,
            expected_session_id=clean_session_id,
            expected_turn_id=clean_turn_id,
        )

    def load_committed_turn_evidence(
        self,
        *,
        verified_uid: str,
        session_id: str,
    ) -> SessionCommittedEvidenceResult:
        """
        Loads all committed spoken turns (`turnNumber >= 1`) in chronological order and
        left-joins matching `turn_evidence/{clientTurnId}` documents.

        - Ignores orphan evidence documents without a matching committed turn.
        - Preserves committed turns even when evidence is missing or malformed.
        """
        clean_uid = (verified_uid or "").strip()
        if not clean_uid:
            raise SessionOwnershipError("Verified user UID is required.")
        clean_session_id = validate_safe_doc_id(session_id, "session_id")

        owner_snap = self._owner_ref(clean_session_id).get()
        session_ref = self._session_ref(clean_uid, clean_session_id)
        session_snap = session_ref.get()
        session_data = self._verify_dual_ownership(
            verified_uid=clean_uid,
            session_id=clean_session_id,
            owner_snap=owner_snap,
            session_snap=session_snap,
        )

        # 1. Load committed spoken turns (turnNumber >= 1 with non-blank userTranscript)
        raw_turn_snaps = list(session_ref.collection(COLLECTION_TURNS).stream())
        committed_turn_docs: list[tuple[str, dict[str, Any]]] = []
        for snap in raw_turn_snaps:
            data = snap.to_dict() or {}
            turn_number = int(data.get("turnNumber", 0))
            transcript = data.get("userTranscript")
            if turn_number >= 1 and isinstance(transcript, str) and transcript.strip():
                turn_id = str(data.get("turnId") or snap.id).strip()
                if turn_id:
                    committed_turn_docs.append((turn_id, data))

        committed_turn_docs.sort(
            key=lambda item: (
                int(item[1].get("turnNumber", 0)),
                int(item[1].get("userCreatedAt", 0)),
                item[0],
            )
        )

        # 2. Load turn_evidence subcollection
        raw_evidence_snaps = list(session_ref.collection(COLLECTION_TURN_EVIDENCE).stream())
        evidence_by_id: dict[str, Optional[dict[str, Any]]] = {
            snap.id: snap.to_dict() for snap in raw_evidence_snaps
        }

        # 3. Strict left-join on committed turns; exclude orphans
        committed_turn_ids = {tid for tid, _ in committed_turn_docs}
        orphan_count = sum(1 for eid in evidence_by_id if eid not in committed_turn_ids)

        joined: list[CommittedTurnEvidence] = []
        missing_count = 0
        malformed_count = 0

        for turn_id, tdata in committed_turn_docs:
            if turn_id not in evidence_by_id:
                missing_count += 1
                evidence_state: TurnEvidenceLookupState = "MISSING"
                parsed_ev: Optional[TurnEvidenceDocumentSchema] = None
            else:
                parsed_ev = self._parse_evidence_doc(
                    raw_data=evidence_by_id[turn_id],
                    expected_uid=clean_uid,
                    expected_session_id=clean_session_id,
                    expected_turn_id=turn_id,
                )
                if parsed_ev is None:
                    malformed_count += 1
                    evidence_state = "MALFORMED"
                else:
                    evidence_state = "PRESENT"

            joined.append(
                CommittedTurnEvidence(
                    turn_id=turn_id,
                    turn_number=int(tdata.get("turnNumber", 0)),
                    user_transcript=str(tdata.get("userTranscript", "")).strip(),
                    audio_duration_sec=float(tdata.get("audioDurationSec", 0.0)),
                    user_created_at=int(tdata.get("userCreatedAt", 0)),
                    ai_status=str(tdata.get("aiStatus", "PENDING")),
                    evidence_state=evidence_state,
                    evidence=parsed_ev,
                )
            )

        return SessionCommittedEvidenceResult(
            session_id=clean_session_id,
            uid=clean_uid,
            session_status="COMPLETED" if session_data.get("status") == "COMPLETED" else "ACTIVE",
            committed_turns=joined,
            orphan_evidence_count=orphan_count,
            missing_evidence_count=missing_count,
            malformed_evidence_count=malformed_count,
        )

    @staticmethod
    def _parse_evidence_doc(
        *,
        raw_data: Optional[dict[str, Any]],
        expected_uid: str,
        expected_session_id: str,
        expected_turn_id: str,
    ) -> Optional[TurnEvidenceDocumentSchema]:
        if not isinstance(raw_data, dict):
            return None
        try:
            parsed = TurnEvidenceDocumentSchema.model_validate(raw_data)
        except ValidationError:
            return None
        if (
            parsed.uid != expected_uid
            or parsed.session_id != expected_session_id
            or parsed.turn_id != expected_turn_id
        ):
            return None
        return parsed
