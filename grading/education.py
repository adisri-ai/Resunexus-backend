"""
Local education grading: find the Education section, read degrees / institutes / years / grades,
score the "Bachelors/Masters degree from premier institute" criterion with a transparent rubric,
and hand back the resume text WITHOUT the education section (fewer tokens for the LLM).

Safety first - if anything is unclear the answer is None and the LLM judges that resume as before:
  * no Education heading, or a section that is too long / too large a share of the resume
  * no bachelor / master / PhD entry found
  * ANY such entry whose institute is not in the tier list (we never guess)
"""

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

from  grading.institutes import Match, match_institute
from  processing.sections import heading_of

EDUCATION_CRITERION = "Bachelors/Masters degree from premier institute"

# ---- rubric (edit to taste). score = tier base + degree-level bonus + grade bonus, clamped to 0..10
TIER_BASE = {1: 8.0, 2: 6.5, 3: 5.0}
LEVEL_BONUS = {"bachelor": 0.0, "master": 1.0, "phd": 1.5}
ALLOW_UNKNOWN_ENTRIES = os.getenv("EDU_ALLOW_UNKNOWN", "0") == "1"

MAX_SECTION_CHARS = 1500
MAX_SECTION_LINES = 30
MAX_SECTION_FRACTION = 0.60
MAX_WORKLIKE_LINES = 2

# ----------------------------------------------------------------------------- criterion helpers
_DEGREE_WORDS = r"(degree|bachelor|master|b\.?\s?tech|m\.?\s?tech|phd|doctorate|mba|diploma|graduat|post[- ]?graduat|undergraduat)"
_RELATED = re.compile(rf"{_DEGREE_WORDS}|education|qualification|academic|universit|college|institut|cgpa|gpa|school of", re.I)
_PREMIER = re.compile(r"premier|reputed|top[- ]?(tier|ranked)?|tier[- ]?1|prestigious|leading|renowned|best", re.I)
_FIELD_OR_SPECIFIC = re.compile(r"\b(in|of)\s+(?!premier|reputed|top|prestigious|leading|renowned|best)\w+|b\.?\s?tech|m\.?\s?tech|\bmba\b|\bphd\b|computer|engineering|science", re.I)


def is_generic_education_criterion(text: str) -> bool:
    """The plain 'degree from a premier institute' criterion (no field / specific degree attached)."""
    t = text or ""
    if t.strip().casefold() == EDUCATION_CRITERION.casefold():
        return True
    return bool(re.search(r"degree|bachelor|master|graduat", t, re.I) and _PREMIER.search(t)
                and re.search(r"institut|universit|college|school", t, re.I) and not _FIELD_OR_SPECIFIC.search(
                    re.sub(r"degree from|degree at|from (a |an |the )?", "", t, flags=re.I)))


def is_education_related(text: str) -> bool:
    return bool(_RELATED.search(text or ""))


def ensure_education_criterion(skills: List[str]) -> List[str]:
    """Make sure the criteria contain EXACTLY the canonical education criterion (the code scores it
    locally, so its wording must be stable), without changing the number of criteria."""

    out = list(skills)

    for i, s in enumerate(out):
        if is_generic_education_criterion(s):
            out[i] = EDUCATION_CRITERION
            return _dedupe(out)

    if len(out) >= 10:                                  # replace a criterion that is neither the company one nor education-related
        for i in range(len(out) - 1, -1, -1):
            if not re.search(r"premier company|work experience", out[i], re.I) and not is_education_related(out[i]):
                out[i] = EDUCATION_CRITERION
                return out
    out.append(EDUCATION_CRITERION)                     # never drop something the JD asked for
    return out


def _dedupe(skills):
    seen, res = set(), []
    for s in skills:
        if s.casefold() not in seen:
            seen.add(s.casefold())
            res.append(s)
    return res


# ----------------------------------------------------------------------------- section split
_WORKLIKE = re.compile(r"^[-•]\s*(\w+ed|led|built|ran|drove|wrote|made|managed|developed|designed|implemented|responsible)\b", re.I)


def _worklike_lines(lines) -> int:
    """Lines that read like job duties - they mean an unrecognised heading made the 'education
    section' swallow other parts of the resume."""
    return sum(1 for l in lines if _WORKLIKE.match(l.strip()) or len(l) > 200)


@dataclass
class Split:
    found: bool = False
    valid: bool = False
    section: str = ""
    text_without: str = ""        # the resume without the education section(s)
    reason: str = ""


def split_education(text: str) -> Split:
    lines = (text or "").split("\n")
    keep, section_lines, i, found = [], [], 0, False

    while i < len(lines):
        if heading_of(lines[i]) == "education":
            found = True
            j = i + 1
            while j < len(lines) and heading_of(lines[j]) is None:
                j += 1
            section_lines += lines[i + 1:j]
            i = j
        else:
            keep.append(lines[i])
            i += 1

    if not found:
        return Split(reason="no education heading")

    section = "\n".join(section_lines).strip()
    total = max(len(text), 1)

    if len(section) < 15:
        return Split(found=True, section=section, reason="education section is empty")
    if len(section) > MAX_SECTION_CHARS or len(section_lines) > MAX_SECTION_LINES or len(section) > MAX_SECTION_FRACTION * total:
        return Split(found=True, section=section, reason="education section looks too large (layout unclear)")

    if _worklike_lines(section_lines) > MAX_WORKLIKE_LINES:
        return Split(found=True, section=section, reason="education section contains job-like text (layout unclear)")

    return Split(found=True, valid=True, section=section, text_without="\n".join(keep).strip())


# ----------------------------------------------------------------------------- entry parsing
_PHD = re.compile(r"\bph\.?\s?d\b|doctor of philosophy|doctorate", re.I)
_MASTER_I = re.compile(r"\bm\.?\s?tech\b|\bmaster(?:'?s)?\b|\bm\.?\s?sc\b|\bmba\b|\bmca\b|\bm\.?\s?com\b|\bpgdm\b|\bpgp\b|post[- ]?graduate|\bm\.?\s?arch\b|\bm\.?\s?phil\b|\bm\.?\s?des\b", re.I)
_MASTER_C = re.compile(r"\b(?:M\.?\s?E\.?|M\.?\s?S\.?|M\.?\s?A\.?)(?=[\s,.(/\-]|$)")
_BACHELOR_I = re.compile(r"\bb\.?\s?tech\b|\bbachelor(?:'?s)?\b|\bb\.?\s?sc\b|\bbca\b|\bbba\b|\bb\.?\s?com\b|\bb\.?\s?arch\b|\bb\.?\s?des\b|\bundergraduate\b", re.I)
_BACHELOR_C = re.compile(r"\b(?:B\.?\s?E\.?|B\.?\s?A\.?)(?=[\s,.(/\-]|$)")
_OTHER = re.compile(r"diploma|higher secondary|senior secondary|secondary school|\bhsc\b|\bssc\b|\b1[02]th\b|class\s*(x|xii|10|12)\b|intermediate|\bcbse\b|\bicse\b|\bgcse\b|a[- ]levels?", re.I)
_YEAR = re.compile(r"(?<!\d)(19[89]\d|20[0-3]\d)(?!\d)")
_GRADE_PATTERNS = [
    (re.compile(r"(?:cgpa|c\.g\.p\.a|sgpa|gpa|cpi)\s*[:\-–]?\s*(\d+(?:\.\d+)?)\s*(?:/|out of)?\s*(10|4(?:\.0+)?|5)?", re.I), "gpa"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*(?:/|out of)\s*(10|4(?:\.0+)?)\b", re.I), "frac"),
    (re.compile(r"(?:percentage|aggregate|marks|score)\s*[:\-–]?\s*(\d{2}(?:\.\d+)?)\s*%?", re.I), "pct"),
    (re.compile(r"(\d{2}(?:\.\d+)?)\s*%", re.I), "pct"),
]
_SPLIT = re.compile(r"\s*[,|•·;@]\s*|\s+[–—-]\s+|\s*\(|\)\s*|\s+(?:at|from)\s+", re.I)
_INSTITUTE_WORD = re.compile(r"universit|institut|college|\biit\b|\biim\b|\bnit\b|\biiit\b|iisc|\bbits\b|polytechnic|academy|vidyapeeth|vishwavidyalaya|\bschool\b", re.I)


@dataclass
class Entry:
    level: str
    label: str
    year: Optional[int] = None
    grade: Optional[float] = None          # 0..1
    grade_text: str = ""
    institute_raw: str = ""
    match: Optional[Match] = None


def degree_level(line: str):
    """(level, label) of the highest degree named in the line, or None. Ignores school-level qualifications."""
    for level, rxs in (("phd", [_PHD]), ("master", [_MASTER_I, _MASTER_C]), ("bachelor", [_BACHELOR_I, _BACHELOR_C])):
        for rx in rxs:
            m = rx.search(line)
            if m:
                return level, m.group(0).strip(" .,-")
    return None


def _grade_fraction(line: str):
    for rx, kind in _GRADE_PATTERNS:
        m = rx.search(line)
        if not m:
            continue
        v = float(m.group(1))
        if kind == "pct":
            return (v / 100.0, f"{v:g}%") if 0 < v <= 100 else None
        scale = float(m.group(2)) if m.lastindex and m.lastindex >= 2 and m.group(2) else None
        if scale is None:
            scale = 10.0 if v > 4.3 else 4.0
        if 0 < v <= scale:
            return v / scale, f"{v:g}/{scale:g}"
    return None


def _segments(line: str, label: str) -> List[str]:
    cleaned = line
    cleaned = re.sub(r"(?i)\b(b\.?\s?tech|m\.?\s?tech|bachelor(?:'?s)?|master(?:'?s)?|ph\.?\s?d|mba|mca|bca|bba|b\.?\s?sc|m\.?\s?sc)\b[^,|;]*?(?=\s+(?:at|from)\s|[,|;(]|$)", " ", cleaned)
    cleaned = _YEAR.sub(" ", cleaned)
    for rx, _ in _GRADE_PATTERNS:
        cleaned = rx.sub(" ", cleaned)
    parts = [p.strip(" .-–—:") for p in _SPLIT.split(cleaned)]
    return [p for p in parts if len(p) >= 3 and not re.fullmatch(r"[\d\W]+", p)]


def parse_entries(section: str) -> List[Entry]:
    lines = [l for l in section.split("\n") if l.strip()]
    deg = {}
    for i, l in enumerate(lines):
        d = degree_level(l)
        if d:
            deg[i] = d

    if not deg:
        return []

    # each non-degree line belongs to the nearest degree line (ties -> the earlier one)
    owned = {i: [] for i in deg}
    for i in range(len(lines)):
        if i in deg:
            continue
        nearest = min(deg, key=lambda d: (abs(d - i), d))
        if abs(nearest - i) <= 3:
            owned[nearest].append(i)

    entries = []
    for d, (level, label) in deg.items():
        block = [d] + sorted(owned[d], key=lambda i: abs(i - d))
        texts = [lines[i] for i in block]
        e = Entry(level=level, label=label)
        years = [int(y) for t in texts for y in _YEAR.findall(t)]
        e.year = max(years) if years else None
        for t in texts:
            g = _grade_fraction(t)
            if g:
                e.grade, e.grade_text = g
                break
        # institute: first segment (own line first, then neighbours) that the registry recognises
        candidates = [s for t in texts for s in _segments(t, label)]
        for seg in candidates:
            m = match_institute(seg)
            if m:
                e.match, e.institute_raw = m, seg
                break
        if not e.match:
            e.institute_raw = next((s for s in candidates if _INSTITUTE_WORD.search(s)), "")
        entries.append(e)
    return entries


# ----------------------------------------------------------------------------- rubric
def grade_bonus(g: Optional[float]) -> float:
    if g is None: return 0.0
    if g >= 0.90: return 1.0
    if g >= 0.80: return 0.5
    if g >= 0.70: return 0.0
    if g >= 0.60: return -0.5
    return -1.0


def score_entry(e: Entry) -> float:
    base = TIER_BASE[e.match.tier]
    return max(0.0, min(10.0, round(base + LEVEL_BONUS[e.level] + grade_bonus(e.grade), 1)))


@dataclass
class EduResult:
    score: Optional[float]             # None -> let the LLM judge
    note: str = ""
    reason: str = ""                   # why we fell back (for logs / stats)
    text_without: str = ""
    entries: List[Entry] = field(default_factory=list)


def grade_education(text: str, sp: Optional[Split] = None) -> EduResult:
    sp = sp or split_education(text)
    if not sp.valid:
        return EduResult(None, reason=sp.reason)

    entries = parse_entries(sp.section)
    graded = [e for e in entries if e.level in LEVEL_BONUS]

    if not graded:
        return EduResult(None, reason="no bachelor/master/PhD entry recognised", entries=entries)

    unknown = [e for e in graded if not e.match]
    if unknown and not ALLOW_UNKNOWN_ENTRIES:
        return EduResult(None, reason=f"institute not in the tier list: {unknown[0].institute_raw or 'not found'}", entries=entries)

    scored = [(score_entry(e), e) for e in graded if e.match]
    score, best = max(scored, key=lambda x: x[0])

    note = (f"{best.match.name} (tier {best.match.tier}) - {best.label}"
            + (f" {best.year}" if best.year else "") + (f", {best.grade_text}" if best.grade_text else ", no grade")
            + f" -> {score:g}/10 [local]")

    return EduResult(score, note=note, text_without=sp.text_without, entries=entries)
