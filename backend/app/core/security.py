import logging
import threading
from dataclasses import dataclass
from typing import Annotated, Optional

import firebase_admin
from fastapi import Depends, Header, HTTPException, status
from firebase_admin import auth as firebase_auth
from firebase_admin import credentials, firestore

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)
_firebase_init_lock = threading.Lock()


@dataclass(frozen=True)
class VerifiedUser:
    """Identity extracted exclusively from a cryptographically verified Firebase ID token."""

    uid: str
    email: Optional[str] = None


def ensure_firebase_initialized(settings: Settings) -> firebase_admin.App:
    """Initializes the default Firebase Admin app once in a thread-safe manner."""
    with _firebase_init_lock:
        try:
            return firebase_admin.get_app()
        except ValueError:
            cred_path = settings.resolve_firebase_credentials_path()
            if not cred_path.is_file():
                logger.error(
                    "Firebase service-account file is not present at configured location."
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Authentication service is not configured on the server.",
                )
            cred = credentials.Certificate(str(cred_path))
            options = (
                {"projectId": settings.firebase_project_id}
                if settings.firebase_project_id
                else None
            )
            return firebase_admin.initialize_app(cred, options=options)


def get_firestore_client(
    settings: Annotated[Settings, Depends(get_settings)],
):
    """Provides the initialized Firestore Admin client."""
    ensure_firebase_initialized(settings)
    return firestore.client()


def verify_firebase_token(
    authorization: Annotated[Optional[str], Header()] = None,
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
) -> VerifiedUser:
    """
    FastAPI dependency that verifies `Authorization: Bearer <Firebase_ID_Token>`.
    Never logs raw token contents and never trusts client-supplied UIDs.
    """
    if settings is None:
        settings = get_settings()

    if not authorization or not authorization.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    raw_token = parts[1].strip()
    ensure_firebase_initialized(settings)

    try:
        decoded = firebase_auth.verify_id_token(raw_token, check_revoked=True)
    except firebase_auth.ExpiredIdTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except firebase_auth.RevokedIdTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has been revoked.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except (
        firebase_auth.InvalidIdTokenError,
        ValueError,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except firebase_auth.CertificateFetchError:
        logger.error("Failed to fetch Firebase public signing certificates.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to verify authentication token at this time.",
        )
    except Exception:
        logger.error("Unexpected failure during Firebase token verification.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication verification failed.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    uid = decoded.get("uid") if isinstance(decoded, dict) else None
    if not uid or not isinstance(uid, str):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token payload is missing a valid user identifier.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    email = decoded.get("email") if isinstance(decoded, dict) else None
    return VerifiedUser(uid=uid, email=email if isinstance(email, str) else None)
