from fastapi import APIRouter, HTTPException

from  models.auth_models import (
    RegisterRequest,
    LoginRequest
)

from  database_service.user_repository import (
    create_user,
    find_user_by_email
)

from  database_service.authentication.password_utils import (
    hash_password,
    verify_password
)

from  database_service.authentication.auth import (
    create_access_token
)

from fastapi import Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from  database_service.authentication.auth import verify_token
from  database_service.session_sync import persist_session
from  session_service.session_manager import sessions
from  processing.file_store import file_store
from  rag.service import clear_user, user_prefix
import queue_service.jobs as queue_jobs

optional_bearer = HTTPBearer(auto_error=False)

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)


@router.post("/register")
async def register(
    request: RegisterRequest
):

    existing = await find_user_by_email(
        request.email
    )

    if existing:

        raise HTTPException(
            status_code=409,
            detail="User already exists."
        )

    document = {

        "email": request.email,

        "password_hash": hash_password(
            request.password
        ),

        "refresh_tokens": [],

        "session": {

            "jd_name": "",

            "jd_text": "",

            "skills": [],

            "batch_id": "",

            "skipped": 0

        }

    }

    await create_user(document)

    return {

        "message": "Registration successful."

    }


@router.post("/login")
async def login(
    request: LoginRequest
):

    user = await find_user_by_email(
        request.email
    )

    if not user:

        raise HTTPException(
            status_code=401,
            detail="Invalid credentials."
        )

    if not verify_password(
        request.password,
        user["password_hash"]
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid credentials."
        )

    token = create_access_token(
        str(user["_id"]),
        user["email"]
    )

    # warm this user's own session (loaded from THEIR data in MongoDB)
    await sessions.get(str(user["_id"]), user["email"])

    return {

        "access_token": token,

        "token_type": "bearer",

        "user": {

            "email": user["email"]

        }

    }


@router.post("/logout")
async def logout(
    credentials: HTTPAuthorizationCredentials = Depends(optional_bearer)
):
    """Saves and frees THIS user's in-memory data (other users are not touched)."""

    payload = verify_token(credentials.credentials) if credentials else None

    if payload:

        uid = payload["sub"]
        session = sessions.peek(uid)

        if session is not None:

            try:
                await persist_session(session)
            except Exception:
                pass

            # original files contain contact details -> freed now
            file_store.clear(prefix=user_prefix(uid))
            clear_user(uid)

            busy = session.status.processing or await queue_jobs.job_queue.has_active(uid)

            if not busy:
                sessions.drop(uid)

    return {

        "message": "Logged out."

    }
