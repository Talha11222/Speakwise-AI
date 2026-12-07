from collections.abc import Iterator
import copy
import faulthandler
import io
import math
import struct
import sys
import threading
import uuid
import wave
from dataclasses import dataclass
from typing import Any, Callable, Optional

import pytest
from google.api_core import exceptions as google_exceptions

PER_TEST_TIMEOUT_SECONDS = 15


@pytest.fixture(autouse=True)
def _per_test_hang_watchdog() -> Iterator[None]:
    """
    Arms CPython's C-level watchdog timer before every test (including fixture teardown).
    If a test blocks past PER_TEST_TIMEOUT_SECONDS, dumps all thread stack traces and exits.
    """
    faulthandler.enable(file=sys.stderr, all_threads=True)
    faulthandler.dump_traceback_later(
        PER_TEST_TIMEOUT_SECONDS, repeat=False, file=sys.stderr, exit=True
    )
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def build_valid_wav_bytes(duration_sec: float = 0.6, sample_rate: int = 16000) -> bytes:
    """Builds a valid 16 kHz 16-bit mono PCM RIFF/WAVE payload in memory."""
    frame_count = max(1, int(sample_rate * duration_sec))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        pcm = bytearray()
        for i in range(frame_count):
            sample = int(3000 * math.sin(2.0 * math.pi * 300.0 * (i / sample_rate)))
            pcm.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(pcm))
    return buf.getvalue()


@dataclass(frozen=True)
class FakeDocumentSnapshot:
    id: str
    _data: Optional[dict[str, Any]]

    @property
    def exists(self) -> bool:
        return self._data is not None

    def to_dict(self) -> Optional[dict[str, Any]]:
        return copy.deepcopy(self._data) if self._data is not None else None


class FakeDocumentReference:
    def __init__(self, store: "FakeTransactionalFirestore", path: str) -> None:
        self._store = store
        self.path = path
        self.id = path.rsplit("/", 1)[-1]

    def collection(self, name: str) -> "FakeCollectionReference":
        return FakeCollectionReference(self._store, f"{self.path}/{name}")

    def get(self, transaction: Optional["FakeTransaction"] = None) -> FakeDocumentSnapshot:
        if transaction is not None:
            return transaction._read_doc(self)
        return self._store._get_snapshot(self.path)

    def set(self, data: dict[str, Any]) -> None:
        self._store._set_doc(self.path, data)

    def update(self, updates: dict[str, Any]) -> None:
        self._store._update_doc(self.path, updates)

    def delete(self) -> None:
        self._store._delete_doc(self.path)


class FakeQuery:
    def __init__(
        self,
        store: "FakeTransactionalFirestore",
        prefix: str,
        order_field: Optional[str] = None,
        start_after_value: Any = None,
        limit_count: Optional[int] = None,
    ) -> None:
        self._store = store
        self._prefix = prefix
        self._order_field = order_field
        self._start_after_value = start_after_value
        self._limit_count = limit_count

    def order_by(self, field_path: str) -> "FakeQuery":
        return FakeQuery(
            self._store,
            self._prefix,
            order_field=field_path,
            start_after_value=self._start_after_value,
            limit_count=self._limit_count,
        )

    def start_after(self, document_fields_or_snapshot: Any) -> "FakeQuery":
        cursor_val = document_fields_or_snapshot
        if isinstance(document_fields_or_snapshot, dict) and self._order_field:
            cursor_val = document_fields_or_snapshot.get(self._order_field)
        elif isinstance(document_fields_or_snapshot, (list, tuple)) and document_fields_or_snapshot:
            cursor_val = document_fields_or_snapshot[0]
        return FakeQuery(
            self._store,
            self._prefix,
            order_field=self._order_field,
            start_after_value=cursor_val,
            limit_count=self._limit_count,
        )

    def limit(self, count: int) -> "FakeQuery":
        return FakeQuery(
            self._store,
            self._prefix,
            order_field=self._order_field,
            start_after_value=self._start_after_value,
            limit_count=count,
        )

    def stream(self) -> list[FakeDocumentSnapshot]:
        snaps = self._store._stream_collection(self._prefix)
        if self._order_field:
            field = self._order_field
            snaps = [
                s for s in snaps if isinstance(s._data, dict) and field in s._data
            ]
            snaps.sort(key=lambda s: str((s._data or {}).get(field, "")))
            if self._start_after_value is not None:
                marker = str(self._start_after_value)
                snaps = [
                    s for s in snaps if str((s._data or {}).get(field, "")) > marker
                ]
        if self._limit_count is not None:
            snaps = snaps[: max(0, self._limit_count)]
        return snaps


class FakeCollectionReference:
    def __init__(self, store: "FakeTransactionalFirestore", prefix: str) -> None:
        self._store = store
        self._prefix = prefix

    def document(self, doc_id: str) -> FakeDocumentReference:
        return FakeDocumentReference(self._store, f"{self._prefix}/{doc_id}")

    def order_by(self, field_path: str) -> FakeQuery:
        return FakeQuery(self._store, self._prefix, order_field=field_path)

    def limit(self, count: int) -> FakeQuery:
        return FakeQuery(self._store, self._prefix, limit_count=count)

    def stream(self) -> list[FakeDocumentSnapshot]:
        return self._store._stream_collection(self._prefix)


class FakeWriteBatch:
    def __init__(self, store: "FakeTransactionalFirestore") -> None:
        self._store = store
        self._ops: list[tuple[str, str, dict[str, Any]]] = []

    def set(self, ref: FakeDocumentReference, data: dict[str, Any]) -> None:
        self._ops.append(("set", ref.path, copy.deepcopy(data)))

    def update(self, ref: FakeDocumentReference, updates: dict[str, Any]) -> None:
        self._ops.append(("update", ref.path, copy.deepcopy(updates)))

    def delete(self, ref: FakeDocumentReference) -> None:
        self._ops.append(("delete", ref.path, {}))

    def commit(self) -> None:
        self._store._apply_ops_atomically(self._ops)


class FakeTransaction:
    """
    Compatible with `@google.cloud.firestore.transactional` (`_Transactional.__call__`).
    Enforces Firestore's read-before-write rule and optimistic concurrency control (OCC),
    raising `google.api_core.exceptions.Aborted` on version conflicts so `_Transactional`
    executes real automatic transaction retries.
    """

    def __init__(
        self,
        store: "FakeTransactionalFirestore",
        max_attempts: int = 10,
        read_only: bool = False,
    ) -> None:
        self._store = store
        self._max_attempts = max_attempts
        self._read_only = read_only
        self._id: Optional[bytes] = None
        self.in_progress: bool = False
        self._read_versions: dict[str, int] = {}
        self._write_ops: list[tuple[str, str, dict[str, Any]]] = []
        self._has_written: bool = False
        self.attempt_count: int = 0

    def _clean_up(self) -> None:
        self._read_versions.clear()
        self._write_ops.clear()
        self._has_written = False
        self.in_progress = False
        self._id = None

    def _begin(self, retry_id: Optional[bytes] = None) -> None:
        self._id = retry_id or uuid.uuid4().bytes
        self.in_progress = True
        self.attempt_count += 1

    def _read_doc(self, ref: FakeDocumentReference) -> FakeDocumentSnapshot:
        if self._has_written:
            raise ValueError(
                "Firestore transaction violation: cannot perform a read after a write."
            )
        snap, version = self._store._get_snapshot_with_version(ref.path)
        self._read_versions.setdefault(ref.path, version)
        return snap

    def set(self, ref: FakeDocumentReference, data: dict[str, Any]) -> None:
        self._has_written = True
        self._write_ops.append(("set", ref.path, copy.deepcopy(data)))

    def update(self, ref: FakeDocumentReference, updates: dict[str, Any]) -> None:
        self._has_written = True
        self._write_ops.append(("update", ref.path, copy.deepcopy(updates)))

    def delete(self, ref: FakeDocumentReference) -> None:
        self._has_written = True
        self._write_ops.append(("delete", ref.path, {}))

    def _commit(self) -> list[Any]:
        self._store._commit_transaction(
            read_versions=self._read_versions,
            write_ops=self._write_ops,
            attempt_number=self.attempt_count,
        )
        self._clean_up()
        return []

    def _rollback(self) -> None:
        self._clean_up()


class FakeTransactionalFirestore:
    """Thread-safe in-memory Firestore double with OCC versioning and conflict injection."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._docs: dict[str, dict[str, Any]] = {}
        self._versions: dict[str, int] = {}
        self.conflict_hook: Optional[Callable[[int, dict[str, int]], bool]] = None
        self.aborted_commits_count: int = 0

    def collection(self, name: str) -> FakeCollectionReference:
        return FakeCollectionReference(self, name)

    def batch(self) -> FakeWriteBatch:
        return FakeWriteBatch(self)

    def transaction(self, max_attempts: int = 10) -> FakeTransaction:
        return FakeTransaction(self, max_attempts=max_attempts)

    def _get_snapshot(self, path: str) -> FakeDocumentSnapshot:
        with self._lock:
            doc = self._docs.get(path)
            return FakeDocumentSnapshot(
                id=path.rsplit("/", 1)[-1],
                _data=copy.deepcopy(doc) if doc is not None else None,
            )

    def _get_snapshot_with_version(
        self, path: str
    ) -> tuple[FakeDocumentSnapshot, int]:
        with self._lock:
            doc = self._docs.get(path)
            ver = self._versions.get(path, 0)
            snap = FakeDocumentSnapshot(
                id=path.rsplit("/", 1)[-1],
                _data=copy.deepcopy(doc) if doc is not None else None,
            )
            return snap, ver

    def _set_doc(self, path: str, data: dict[str, Any]) -> None:
        with self._lock:
            self._docs[path] = copy.deepcopy(data)
            self._versions[path] = self._versions.get(path, 0) + 1

    def _update_doc(self, path: str, updates: dict[str, Any]) -> None:
        with self._lock:
            if path not in self._docs:
                raise KeyError(f"Document '{path}' does not exist for update.")
            self._docs[path].update(copy.deepcopy(updates))
            self._versions[path] = self._versions.get(path, 0) + 1

    def _delete_doc(self, path: str) -> None:
        with self._lock:
            self._docs.pop(path, None)
            self._versions[path] = self._versions.get(path, 0) + 1

    def _apply_ops_atomically(
        self, ops: list[tuple[str, str, dict[str, Any]]]
    ) -> None:
        with self._lock:
            for kind, path, payload in ops:
                if kind == "set":
                    self._docs[path] = copy.deepcopy(payload)
                elif kind == "update":
                    if path not in self._docs:
                        raise KeyError(f"Document '{path}' does not exist.")
                    self._docs[path].update(copy.deepcopy(payload))
                elif kind == "delete":
                    self._docs.pop(path, None)
                self._versions[path] = self._versions.get(path, 0) + 1

    def _commit_transaction(
        self,
        read_versions: dict[str, int],
        write_ops: list[tuple[str, str, dict[str, Any]]],
        attempt_number: int,
    ) -> None:
        with self._lock:
            if self.conflict_hook is not None and self.conflict_hook(
                attempt_number, read_versions
            ):
                self.aborted_commits_count += 1
                raise google_exceptions.Aborted(
                    "Simulated optimistic concurrency conflict."
                )

            for path, expected_ver in read_versions.items():
                current_ver = self._versions.get(path, 0)
                if current_ver != expected_ver:
                    self.aborted_commits_count += 1
                    raise google_exceptions.Aborted(
                        f"Optimistic concurrency conflict on '{path}': "
                        f"read v{expected_ver}, current v{current_ver}."
                    )

            self._apply_ops_atomically(write_ops)

    def _stream_collection(self, prefix: str) -> list[FakeDocumentSnapshot]:
        target_slash_count = prefix.count("/") + 1
        results: list[FakeDocumentSnapshot] = []
        with self._lock:
            for path, data in self._docs.items():
                if path.startswith(prefix + "/") and path.count("/") == target_slash_count:
                    results.append(
                        FakeDocumentSnapshot(
                            id=path.rsplit("/", 1)[-1],
                            _data=copy.deepcopy(data),
                        )
                    )
        return results


@pytest.fixture()
def fake_db() -> FakeTransactionalFirestore:
    db = FakeTransactionalFirestore()
    db.collection("users").document("uid_alice").set(
        {
            "uid": "uid_alice",
            "email": "alice@example.com",
            "displayName": "Alice",
            "learningTier": "DEVELOPING",
            "speakingGoal": "Speak clearly during project demos",
            "profileCompleted": True,
            "createdAt": 1700000000000,
            "updatedAt": 1700000000000,
        }
    )
    db.collection("users").document("uid_bob").set(
        {
            "uid": "uid_bob",
            "email": "bob@example.com",
            "displayName": "Bob",
            "learningTier": "COMPETENT",
            "speakingGoal": "Job interviews",
            "profileCompleted": True,
            "createdAt": 1700000000000,
            "updatedAt": 1700000000000,
        }
    )
    return db
