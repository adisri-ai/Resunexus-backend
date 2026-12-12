"""
What happens to one resume before / instead of the LLM:

  cleaned resume text
     |-- education criterion ("Bachelors/Masters degree from premier institute")
     |       -> scored LOCALLY (education.py + institutes.py) when the parse is confident
     |       -> otherwise the LLM judges it from the full text, exactly as before
     '-- every other criterion -> LLM, sent the resume WITHOUT its Education section
             (unless one of them is itself about education: e.g. "Master's degree in Computer Science")

Scores come back in the original criteria order, so everything downstream is unchanged.
The score cache stays correct because it is keyed on the exact text the LLM saw.
"""

import threading
from dataclasses import dataclass, field
from typing import List, Optional

from  grading.education import (
    EduResult, grade_education, is_education_related, is_generic_education_criterion, split_education,
)

# ---- counters (shown at GET /queue) so you can see how often the local path is used
_lock = threading.Lock()
STATS = {
    "resumes": 0, "education_scored_locally": 0, "education_sent_to_llm": 0, "education_removed_from_prompt": 0,
    "chars_cleanup_saved": 0, "chars_education_removed": 0, "chars_sent_to_llm": 0, "fallback_reasons": {},
}


def _bump(**kw):
    with _lock:
        for k, v in kw.items():
            STATS[k] += v


def record_cleanup(raw_len: int, cleaned_len: int):
    _bump(chars_cleanup_saved=max(raw_len - cleaned_len, 0))


def snapshot() -> dict:
    with _lock:
        s = dict(STATS, fallback_reasons=dict(STATS["fallback_reasons"]))
    s["approx_tokens_saved"] = int((s["chars_cleanup_saved"] + s["chars_education_removed"]) / 3.5)
    return s


@dataclass
class Graded:
    scores: List[float]
    total: float
    edu_note: str = ""
    edu_local: bool = False


def _llm():
    import llm_service.llm as llm_module            # looked up at call time (tests replace functions on it)
    return llm_module


def _edu_index(skills: List[str]) -> Optional[int]:
    return next((i for i, s in enumerate(skills) if is_generic_education_criterion(s)), None)


def grade_resume(cv_text: str, skills: List[str], scope: str = "") -> Graded:

    edu_idx = _edu_index(skills)
    sp = split_education(cv_text)
    edu: Optional[EduResult] = grade_education(cv_text, sp) if edu_idx is not None else None
    local = edu is not None and edu.score is not None

    remaining = [i for i in range(len(skills)) if not (local and i == edu_idx)]
    needs_education_text = any(is_education_related(skills[i]) for i in remaining)

    # the Education section only leaves the prompt when no remaining criterion needs it
    strip = sp.valid and not needs_education_text
    llm_text = sp.text_without if strip else cv_text

    llm_scores: List[float] = []
    if remaining:
        llm_scores, _ = _llm().score_cv_against_skills(llm_text, [skills[i] for i in remaining], scope)

    scores, it = [], iter(llm_scores)
    for i in range(len(skills)):
        scores.append(edu.score if (local and i == edu_idx) else next(it))

    reason = edu.reason if (edu is not None and not local) else ""
    with _lock:
        STATS["resumes"] += 1
        STATS["chars_sent_to_llm"] += len(llm_text)
        if local:
            STATS["education_scored_locally"] += 1
        elif edu_idx is not None:
            STATS["education_sent_to_llm"] += 1
            key = reason.split(":")[0] or "unknown"
            STATS["fallback_reasons"][key] = STATS["fallback_reasons"].get(key, 0) + 1
        if strip:
            STATS["education_removed_from_prompt"] += 1
            STATS["chars_education_removed"] += len(cv_text) - len(sp.text_without)

    total = sum(scores) / len(scores) if scores else 0.0
    return Graded(scores, total, edu.note if local else "", local)


def education_note(cv_text: str, skills: List[str]) -> str:
    """The explanation of the local education score ('' if the criterion is absent or the LLM judged it)."""
    if _edu_index(skills) is None:
        return ""
    r = grade_education(cv_text)
    return r.note if r.score is not None else ""


def _texts_for(cv_text: str, criterion: str):
    """Texts the LLM may have seen for this criterion, most likely first."""
    sp = split_education(cv_text)
    if is_education_related(criterion) or not sp.valid:
        return [cv_text]
    return [sp.text_without, cv_text]               # bulk grading used one of the two


def lookup_criterion(cv_text: str, criterion: str, scope: str = "") -> Optional[float]:
    """A score that needs no LLM call: the local education score, or a cached LLM score."""

    if is_generic_education_criterion(criterion):
        r = grade_education(cv_text)
        if r.score is not None:
            return r.score

    for text in _texts_for(cv_text, criterion):
        hit = _llm().lookup_cached_score(text, criterion, scope=scope)
        if hit is not None:
            return hit

    return None


def score_criterion(cv_text: str, criterion: str, scope: str = "") -> float:
    """Score ONE criterion for one resume (local education score, cache, or an LLM call)."""

    hit = lookup_criterion(cv_text, criterion, scope)
    if hit is not None:
        return hit

    return _llm().score_cv_for_criterion(_texts_for(cv_text, criterion)[0], criterion, scope)
