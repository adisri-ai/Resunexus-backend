"""
Static (rule-based) resume cleanup: fewer tokens to the LLM, nothing important lost.
No model, a few milliseconds per resume.

Removes:
  * extra spaces/tabs, blank lines, bullet glyphs -> a plain "- "
  * separator lines (-----, _____, =====), page markers ("Page 2 of 3"), stray page numbers
  * lines left over after contact masking (only "XXX" and separators)
  * header/footer lines that repeat 3+ times (keeps the first)
  * personal-detail lines (date of birth, marital status, nationality, address ...)
    - they cost tokens and must not influence a ranking
  * whole sections that never matter for scoring: Declaration, References,
    Hobbies/Interests, Personal Details (never if that would remove >25% of the text)

Never touches Education, Experience, Projects, Skills, Certifications ...
"""

import re

from  processing.sections import heading_of

DROP_SECTIONS = {"interests", "references", "declaration", "personal"}

# Safety limits so a mis-detected heading can never swallow real content: such a section
# is normally a few lines long.
MAX_SECTION_CHARS = 700
MAX_SECTION_FRACTION = 0.35
MAX_TOTAL_FRACTION = 0.50

_BULLETS = re.compile(r"^[\s]*[•·▪■◆►»●○◦▫‣⁃–—*]+\s+")
_SEPARATOR = re.compile(r"^[\s\-_=*#~.•·|/\\+]+$")
_PAGE_MARK = re.compile(r"^(page\s*)?\d{1,3}\s*(of|/)\s*\d{1,3}$|^page\s*\d{1,3}$", re.I)
_LONE_NUMBER = re.compile(r"^\d{1,3}$")
_ONLY_MASK = re.compile(r"^[\sXx|,;:/\\()\-–—•·]*$")
_CONTACT_LABEL = re.compile(
    r"\b(linkedin|github|gitlab|portfolio|website|web|e-?mail|phone|mobile|mob|tel|telephone|contact( no\.?| number)?|"
    r"whatsapp|skype|twitter|url|link)\b[:\s]*", re.I)
_PERSONAL_LINE = re.compile(
    r"^(date of birth|d\.?\s?o\.?\s?b\.?|birth ?date|marital status|nationality|gender|sex|religion|caste|"
    r"father'?s?( name)?|mother'?s?( name)?|passport( no\.?| number)?|permanent address|current address|"
    r"present address|residential address|address|visa status|blood group)\s*[:\-–—]", re.I)
_DECLARATION = re.compile(r"^i\s+hereby\s+(declare|certify|affirm)", re.I)
_SIGNATURE = re.compile(r"^(place|date|signature|signed)\s*[:\-–—]", re.I)


def _norm_line(line: str) -> str:
    line = line.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "").replace("\t", " ")
    line = _BULLETS.sub("- ", line)
    return re.sub(r" {2,}", " ", line).strip()


def clean_resume_text(text: str) -> str:
    """Return the resume text with the noise above removed (see module docstring)."""

    if not text:
        return text

    raw = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n").split("\n")
    lines = []

    for line in raw:
        line = _norm_line(line)

        if (not line or _SEPARATOR.match(line) or _PAGE_MARK.match(line) or _LONE_NUMBER.match(line)
                or "XXX" in line and _ONLY_MASK.match(_CONTACT_LABEL.sub("", line))
                or _PERSONAL_LINE.match(line) or _DECLARATION.match(line) or _SIGNATURE.match(line)):
            continue

        lines.append(line)

    # header/footer lines repeated 3+ times: keep the first occurrence only
    counts = {}
    for line in lines:
        key = line.casefold()
        counts[key] = counts.get(key, 0) + 1

    seen, deduped = set(), []
    for line in lines:
        key = line.casefold()
        if counts[key] >= 3 and len(line) >= 15 and not heading_of(line):
            if key in seen:
                continue
            seen.add(key)
        deduped.append(line)
    lines = deduped

    # drop whole low-value sections (guarded: never more than a quarter of the text)
    total = sum(len(l) + 1 for l in lines)
    kept, dropped, i = [], 0, 0

    while i < len(lines):
        section = heading_of(lines[i])
        if section in DROP_SECTIONS:
            j = i + 1
            while j < len(lines) and heading_of(lines[j]) is None:
                j += 1
            size = sum(len(l) + 1 for l in lines[i:j])
            if (size <= MAX_SECTION_CHARS and size <= MAX_SECTION_FRACTION * max(total, 1)
                    and dropped + size <= MAX_TOTAL_FRACTION * max(total, 1)):
                dropped += size
                i = j
                continue
        kept.append(lines[i])
        i += 1

    return "\n".join(kept).strip()
