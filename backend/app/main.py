from contextlib import asynccontextmanager
import inspect
import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api.routes import assessment, conversation, health, vocabulary
from app.core.config import Settings, get_settings
from app.core.security import get_firestore_client
from app.services.assessment_dispatcher import (
    PeriodicAssessmentRecovery,
    SingleWorkerAssessmentDispatcher,
)

logger = logging.getLogger(__name__)


def _resolve_settings(app: FastAPI) -> Settings:
    override = app.dependency_overrides.get(get_settings)
    return override() if override is not None else get_settings()


def _resolve_firestore_client(app: FastAPI, settings: Settings):
    """
    Resolves the Firestore client for application lifespan startup.
    - When overridden in tests, supports both 0-arg lambdas and `(settings)` callables.
    - In normal server startup (no override), passes `settings` explicitly to
      `get_firestore_client(settings=settings)`.
    """
    override = app.dependency_overrides.get(get_firestore_client)
    if override is not None:
        try:
            params = inspect.signature(override).parameters
        except (TypeError, ValueError):
            params = {}
        if "settings" in params:
            return override(settings=settings)
        return override()
    return get_firestore_client(settings=settings)


@asynccontextmanager
async def _app_lifespan(app: FastAPI):
    settings = _resolve_settings(app)
    dispatcher = SingleWorkerAssessmentDispatcher(
        max_queue_size=settings.assessment_queue_capacity
    )
    app.state.assessment_dispatcher = dispatcher
    app.state.startup_recovery_summary = None
    app.state.periodic_recovery = None
    periodic_recovery: PeriodicAssessmentRecovery | None = None

    try:
        db = _resolve_firestore_client(app, settings)
        assessment_service = assessment.get_assessment_service(db=db, settings=settings)
        evidence_service = assessment.get_evidence_service(db=db)
        fluency_evaluator = assessment.get_fluency_evaluator(
            evidence_service=evidence_service
        )
        grammar_provider_override = app.dependency_overrides.get(
            assessment.get_grammar_provider
        )
        grammar_provider = (
            grammar_provider_override()
            if grammar_provider_override is not None
            else assessment.get_grammar_provider(settings=settings)
        )
        grammar_evaluator = assessment.get_grammar_evaluator(
            settings=settings,
            evidence_service=evidence_service,
            grammar_provider=grammar_provider,
        )
        pronunciation_override = app.dependency_overrides.get(
            assessment.get_pronunciation_evaluator
        )
        pronunciation_evaluator = (
            pronunciation_override()
            if pronunciation_override is not None
            else assessment.get_pronunciation_evaluator(
                settings=settings,
                evidence_service=evidence_service,
            )
        )
        vocabulary_override = app.dependency_overrides.get(
            assessment.get_vocabulary_evaluator
        )
        vocabulary_evaluator = (
            vocabulary_override()
            if vocabulary_override is not None
            else assessment.get_vocabulary_evaluator(
                evidence_service=evidence_service,
            )
        )
        coherence_override = app.dependency_overrides.get(
            assessment.get_coherence_evaluator
        )
        coherence_evaluator = (
            coherence_override()
            if coherence_override is not None
            else assessment.get_coherence_evaluator(
                evidence_service=evidence_service,
            )
        )
        runner = assessment.get_assessment_runner(
            fluency_evaluator=fluency_evaluator,
            grammar_evaluator=grammar_evaluator,
            evidence_service=evidence_service,
            pronunciation_evaluator=pronunciation_evaluator,
            vocabulary_evaluator=vocabulary_evaluator,
            coherence_evaluator=coherence_evaluator,
        )
        job_manager = assessment.get_assessment_job_manager(
            assessment_service=assessment_service,
            runner=runner,
            dispatcher=dispatcher,
        )
        dispatcher.start(executor=job_manager.execute_job)

        if settings.assessment_startup_recovery_enabled:
            try:
                app.state.startup_recovery_summary = (
                    assessment.run_startup_assessment_recovery(job_manager)
                )
            except Exception as exc:
                logger.error(
                    "Assessment startup recovery failed: %s",
                    type(exc).__name__,
                )

        if settings.assessment_periodic_recovery_enabled:
            periodic_recovery = PeriodicAssessmentRecovery(
                job_manager=job_manager,
                interval_seconds=settings.assessment_periodic_recovery_interval_seconds,
                batch_size=settings.assessment_periodic_recovery_batch_size,
            )
            app.state.periodic_recovery = periodic_recovery
            await periodic_recovery.start()
    except Exception as exc:
        logger.error(
            "Assessment worker startup failed: %s",
            type(exc).__name__,
        )
        dispatcher.stop_accepting()
        if periodic_recovery is not None:
            await periodic_recovery.stop(
                timeout_seconds=min(5.0, settings.assessment_shutdown_timeout_seconds)
            )
        dispatcher.shutdown(
            timeout_seconds=settings.assessment_shutdown_timeout_seconds
        )
        raise

    try:
        yield
    finally:
        # 1. Stop accepting any new dispatches immediately (from HTTP or late recovery).
        dispatcher.stop_accepting()
        # 2. Cooperatively drain any active periodic recovery cycle within a bounded wait.
        if periodic_recovery is not None:
            await periodic_recovery.stop(
                timeout_seconds=min(5.0, settings.assessment_shutdown_timeout_seconds)
            )
        # 3. Give the active worker job a bounded window to finish cleanly.
        dispatcher.shutdown(
            timeout_seconds=settings.assessment_shutdown_timeout_seconds
        )


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="SpeakWise AI Backend",
        version=settings.app_version,
        docs_url="/docs" if settings.app_env == "development" else None,
        redoc_url=None,
        lifespan=_app_lifespan,
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        # Never expose internal stack traces, file paths, or headers to clients.
        logger.error("Unhandled server exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )

    app.include_router(health.router, prefix="/api/v1")
    app.include_router(conversation.router, prefix="/api/v1")
    app.include_router(assessment.router, prefix="/api/v1")
    app.include_router(vocabulary.router, prefix="/api/v1")
    return app


app = create_app()
