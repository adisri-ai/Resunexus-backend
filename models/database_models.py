from typing import List
from pydantic import BaseModel, Field
from datetime import datetime


class ResumeResultDB(BaseModel):
    """Legacy: results used to be embedded in the user document (read only, for migration)."""

    cv_name: str

    scores: List[float]

    total_score: float

    cv_text: str = ""


class UserSessionDB(BaseModel):
    """Small per-user session record stored in the user's own document.

    Resumes are NOT stored here any more (one MongoDB document is limited to
    16 MB): each resume is its own document in the `resumes` collection.
    """

    jd_name: str = ""

    jd_text: str = ""

    skills: List[str] = Field(default_factory=list)

    batch_id: str = ""

    skipped: int = 0

    # legacy fields, only read to migrate old sessions
    results: List[ResumeResultDB] = Field(default_factory=list)

    processed_files: List[str] = Field(default_factory=list)


class RefreshTokenDB(BaseModel):

    token: str

    created_at: datetime

    expires_at: datetime
