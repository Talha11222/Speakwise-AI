"""
Bounded, single-worker in-process assessment dispatcher (Mission 3.5.2).

Designed specifically for the academic single-instance FastAPI deployment:
- Exactly ONE background worker thread per process (`start()` is idempotent).
- Bounded in-memory queue (`max_queue_size`) with strictly non-blocking `dispatch()`.
- In-memory deduplication of queued/active `(uid, session_id)` keys so repeated
  dispatches do not queue duplicate executions.
- Firestore remains the sole durable source of truth: if the queue is full, the
  worker is not running, or the server shuts down mid-queue, the canonical Firestore
  report (`users/{uid}/reports/{sessionId}`) and queue index remain untouched and
  recoverable via `AssessmentJobManager.recover_stale_jobs()`.
- Does NOT claim exactly-once execution; relies on Firestore transactional leases
  and monotonic attempt-count fencing inside `AssessmentJobManager.execute_job()`.
- Single-process limitation: an in-memory queue does not share state across multiple
  OS worker processes; multi-instance production deployment should replace this
  `JobDispatcher` implementation with Cloud Tasks / PubSub.
"""

import asyncio
import logging
import queue
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

JobExecutorFn = Callable[[str, str], Optional[dict[str, Any]]]


class SingleWorkerAssessmentDispatcher:
    """
    Bounded single-worker `JobDispatcher` executing durable assessment jobs outside
    the FastAPI HTTP request path.
    """

    def __init__(
        self,
        *,
        max_queue_size: int = 64,
        executor: Optional[JobExecutorFn] = None,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1.")

        self._max_queue_size = int(max_queue_size)
        self._queue: queue.Queue[Optional[tuple[str, str]]] = queue.Queue(
            maxsize=self._max_queue_size
        )
        self._lock = threading.Lock()
        self._queued_or_active: set[tuple[str, str]] = set()
        self._executor: Optional[JobExecutorFn] = executor
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False
        self._stopping = False

    @property
    def max_queue_size(self) -> int:
        return self._max_queue_size

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                self._running
                and not self._stopping
                and self._worker_thread is not None
                and self._worker_thread.is_alive()
            )

    @property
    def pending_in_memory_count(self) -> int:
        with self._lock:
            return len(self._queued_or_active)

    def bind_executor(self, executor: JobExecutorFn) -> None:
        """Binds or updates the job execution callable (typically `job_manager.execute_job`)."""
        with self._lock:
            self._executor = executor

    def start(self, executor: Optional[JobExecutorFn] = None) -> None:
        """
        Starts the single background worker thread idempotently.
        Never spawns a second worker thread if one is already alive.
        """
        with self._lock:
            if executor is not None:
                self._executor = executor
            if (
                self._running
                and self._worker_thread is not None
                and self._worker_thread.is_alive()
            ):
                return

            self._stopping = False
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="speakwise-assessment-worker",
                daemon=True,
            )
            self._worker_thread.start()
            logger.info(
                "Assessment single-worker dispatcher started (queue_capacity=%d).",
                self._max_queue_size,
            )

    def dispatch(self, verified_uid: str, session_id: str) -> bool:
        """
        Non-blocking dispatch into the bounded in-memory queue.
        Returns True if accepted or already queued/active; returns False if the
        worker is stopped, unconfigured, or the queue is at capacity (leaving the
        durable Firestore job recoverable).
        """
        clean_uid = (verified_uid or "").strip()
        clean_sid = (session_id or "").strip()
        if not clean_uid or not clean_sid:
            return False

        key = (clean_uid, clean_sid)
        with self._lock:
            if (
                not self._running
                or self._stopping
                or self._executor is None
                or self._worker_thread is None
                or not self._worker_thread.is_alive()
            ):
                logger.warning(
                    "Assessment dispatch skipped for session=%s: worker is not accepting work "
                    "(durable Firestore job remains recoverable).",
                    clean_sid,
                )
                return False

            if key in self._queued_or_active:
                return True

            try:
                self._queue.put_nowait(key)
            except queue.Full:
                logger.warning(
                    "Assessment queue full (capacity=%d); session=%s remains durably PENDING "
                    "for later recovery.",
                    self._max_queue_size,
                    clean_sid,
                )
                return False

            self._queued_or_active.add(key)
            return True

    def stop_accepting(self) -> None:
        """
        Immediately stops accepting new in-memory dispatches without blocking.
        Called at the start of application shutdown so neither HTTP requests nor
        an in-progress recovery thread can enqueue new work after shutdown begins.
        """
        with self._lock:
            self._stopping = True
            self._running = False

    def shutdown(self, timeout_seconds: float = 10.0) -> bool:
        """
        Stops accepting new in-memory work and gives the active job a bounded
        opportunity to finish. Unstarted queued items are left untouched in
        Firestore so they remain recoverable on restart.

        Returns True if the worker thread exited cleanly within `timeout_seconds`.
        """
        with self._lock:
            self._stopping = True
            self._running = False
            worker = self._worker_thread

        if worker is None or not worker.is_alive():
            self._clear_queued_state()
            return True

        # Wake the worker if it is blocked on queue.get(); ignore if queue is full
        # because the worker checks `self._stopping` after finishing the current item.
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        worker.join(timeout=max(0.1, float(timeout_seconds)))
        exited_cleanly = not worker.is_alive()
        if exited_cleanly:
            self._clear_queued_state()
            logger.info("Assessment single-worker dispatcher shut down cleanly.")
        else:
            logger.warning(
                "Assessment worker still finishing active job after %.1fs shutdown wait; "
                "unfinished durable jobs remain recoverable on restart.",
                timeout_seconds,
            )
        return exited_cleanly

    def _clear_queued_state(self) -> None:
        with self._lock:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._queued_or_active.clear()

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                if self._stopping:
                    break

            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if item is None:
                # Shutdown sentinel
                break

            with self._lock:
                if self._stopping:
                    # Leave unstarted item durably PENDING in Firestore for restart recovery
                    self._queued_or_active.discard(item)
                    break
                executor = self._executor

            uid, session_id = item
            try:
                if executor is None:
                    logger.error(
                        "Assessment worker has no bound executor for session=%s.",
                        session_id,
                    )
                else:
                    executor(uid, session_id)
            except Exception as exc:
                # Log failure visibly without exposing user PII, tokens, or transcripts
                logger.error(
                    "Assessment worker execution error for session=%s: %s",
                    session_id,
                    type(exc).__name__,
                )
            finally:
                with self._lock:
                    self._queued_or_active.discard(item)


class PeriodicAssessmentRecovery:
    """
    Lightweight asyncio periodic recovery task integrated into FastAPI lifespan.

    Reuses `AssessmentJobManager.recover_stale_jobs()` with bounded batches and a
    non-overlapping lock guard so durable PENDING jobs rejected on queue-full and
    expired PROCESSING jobs are reconsidered while FastAPI remains running —
    without creating a second worker or dispatcher.
    """

    def __init__(
        self,
        *,
        job_manager: Any,
        interval_seconds: float = 15.0,
        batch_size: int = 25,
        max_pages_per_cycle: int = 10,
        include_fresh_pending: bool = True,
    ) -> None:
        if interval_seconds <= 0.0:
            raise ValueError("interval_seconds must be positive.")
        if batch_size < 1 or batch_size > 100:
            raise ValueError("batch_size must be between 1 and 100.")
        if max_pages_per_cycle < 1:
            raise ValueError("max_pages_per_cycle must be at least 1.")

        self._job_manager = job_manager
        self._interval_seconds = float(interval_seconds)
        self._batch_size = int(batch_size)
        self._max_pages_per_cycle = int(max_pages_per_cycle)
        self._include_fresh_pending = bool(include_fresh_pending)

        self._cycle_lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._active_cycle_finished = threading.Event()
        self._active_cycle_finished.set()
        self._stop_event: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task[None]] = None

        self.completed_cycles: int = 0
        self.error_count: int = 0
        self.skipped_overlap_count: int = 0

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def is_cycle_active(self) -> bool:
        """
        Truthfully reports whether an underlying `run_once()` thread is still active.
        Remains True even if the asyncio wrapper task was cancelled or timed out,
        until the underlying synchronous call actually exits and releases `_cycle_lock`.
        """
        return not self._active_cycle_finished.is_set()

    def run_once(self) -> Optional[dict[str, int]]:
        """
        Executes one bounded recovery cycle synchronously.
        Returns None without overlapping if a prior cycle is still in progress.
        Checks `_stop_flag` cooperatively between recovery pages; note that an
        in-progress blocking Firestore network call cannot be forcibly interrupted
        by Python and will complete before returning.
        """
        if self._stop_flag.is_set():
            return None

        if not self._cycle_lock.acquire(blocking=False):
            self.skipped_overlap_count += 1
            logger.debug("Skipping periodic assessment recovery cycle: prior cycle still active.")
            return None

        self._active_cycle_finished.clear()
        try:
            totals = {
                "pages": 0,
                "scanned": 0,
                "discovered": 0,
                "eligible_pending": 0,
                "eligible_expired_processing": 0,
                "failed_max_attempts": 0,
                "cleaned_terminal": 0,
                "dispatched": 0,
                "skipped_invalid": 0,
            }
            cursor: Optional[str] = None
            for _ in range(self._max_pages_per_cycle):
                if self._stop_flag.is_set():
                    break
                batch = self._job_manager.recover_stale_jobs(
                    batch_size=self._batch_size,
                    cursor=cursor,
                    include_fresh_pending=self._include_fresh_pending,
                )
                totals["pages"] += 1
                totals["scanned"] += batch.scanned_count
                totals["discovered"] += batch.discovered_count
                totals["eligible_pending"] += batch.eligible_pending_count
                totals["eligible_expired_processing"] += batch.eligible_expired_processing_count
                totals["failed_max_attempts"] += batch.failed_max_attempts_count
                totals["cleaned_terminal"] += batch.cleaned_terminal_count
                totals["dispatched"] += batch.dispatched_count
                totals["skipped_invalid"] += batch.skipped_invalid_count
                if not batch.has_more or not batch.next_cursor:
                    break
                cursor = batch.next_cursor

            self.completed_cycles += 1
            if totals["dispatched"] > 0 or totals["failed_max_attempts"] > 0:
                logger.info(
                    "Periodic assessment recovery cycle #%d: scanned=%d dispatched=%d "
                    "failed_max_attempts=%d",
                    self.completed_cycles,
                    totals["scanned"],
                    totals["dispatched"],
                    totals["failed_max_attempts"],
                )
            return totals
        except Exception as exc:
            self.error_count += 1
            logger.error(
                "Periodic assessment recovery cycle failed: %s",
                type(exc).__name__,
            )
            return None
        finally:
            self._active_cycle_finished.set()
            self._cycle_lock.release()

    async def start(self) -> None:
        if self.is_running:
            return
        self._stop_flag.clear()
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(
            self._loop(),
            name="speakwise-assessment-periodic-recovery",
        )
        logger.info(
            "Periodic assessment recovery started (interval=%.2fs, batch_size=%d).",
            self._interval_seconds,
            self._batch_size,
        )

    async def stop(self, timeout_seconds: float = 5.0) -> bool:
        """
        Cooperatively stops periodic recovery and waits up to `timeout_seconds`
        for any active recovery thread to finish and release `_cycle_lock`.

        Returns True ONLY when both the asyncio loop and any active underlying
        recovery thread have actually exited. If the timeout expires while a
        blocking Firestore call is still running, logs a warning and returns False
        without claiming the underlying thread has terminated.
        """
        self._stop_flag.set()
        stop_event = self._stop_event
        task = self._task
        if stop_event is not None:
            stop_event.set()

        if task is None:
            return self._active_cycle_finished.is_set()

        try:
            await asyncio.wait_for(
                asyncio.shield(task),
                timeout=max(0.05, float(timeout_seconds)),
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Periodic assessment recovery did not finish within %.2fs; "
                "underlying recovery thread may still be completing a blocking call.",
                timeout_seconds,
            )
            # Detach asyncio loop wait without claiming the OS thread has terminated
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            return False
        except asyncio.CancelledError:
            return self._active_cycle_finished.is_set()

        self._task = None
        self._stop_event = None
        return self._active_cycle_finished.is_set()

    async def _loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set() and not self._stop_flag.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self._interval_seconds,
                )
                break
            except asyncio.TimeoutError:
                pass

            if self._stop_event.is_set() or self._stop_flag.is_set():
                break

            await asyncio.to_thread(self.run_once)
