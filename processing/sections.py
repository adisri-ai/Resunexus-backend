"""
Recognises resume section headings ("Education", "Work Experience", "Hobbies" ...).
Shared by the static cleanup and the local education grader.
"""

import re

# canonical section -> heading phrases (matched against the WHOLE line, case-insensitive)
HEADINGS = {
    "education": [
        r"education", r"educational (qualifications?|background|details|profile)",
        r"academic (qualifications?|background|details|record|profile)", r"academics",
        r"education (and|&) (training|qualifications?|certifications?)", r"scholastic (record|profile)",
        r"qualifications? (and|&) education",
    ],
    "experience": [
        r"(work |professional |relevant |industry )?experience", r"employment( history| details)?",
        r"work history", r"career history", r"professional background", r"internships?",
        r"work experience (and|&) internships?",
    ],
    "projects": [r"(academic |personal |key |major |technical |selected )?projects?", r"project (work|experience)"],
    "skills": [
        r"(technical |key |core |it |professional )?skills?( (and|&) (tools|technologies|competenc(y|ies)))?",
        r"core competenc(y|ies)", r"technologies", r"tools (and|&) technologies", r"skills? summary",
        r"areas of expertise",
    ],
    "summary": [
        r"(professional |career |executive )?summary", r"(career |professional )?objective",
        r"profile", r"about me", r"professional profile",
    ],
    "certifications": [
        r"(licenses? (and|&) )?certifications?( (and|&) (licenses?|courses|training))?",
        r"courses?( completed)?", r"trainings?", r"certificates?",
    ],
    "achievements": [
        r"achievements?", r"awards?( (and|&) (honou?rs|achievements|recognition))?", r"accomplishments?",
        r"honou?rs", r"scholarships?",
    ],
    "publications": [r"publications?", r"research( experience| papers?)?", r"patents?"],
    "activities": [
        r"extra[- ]?curricular( activities)?", r"positions? of responsibility", r"co[- ]?curricular( activities)?",
        r"volunteer(ing)?( experience| work)?", r"leadership( (and|&) activities)?", r"activities",
    ],
    "languages": [r"languages?( known)?"],
    # ---- sections the static cleanup removes
    "interests": [r"hobbies( (and|&) interests)?", r"interests?( (and|&) hobbies)?", r"personal interests?", r"hobbies"],
    "references": [r"references?", r"referees?"],
    "declaration": [r"declaration", r"self[- ]declaration"],
    "personal": [r"personal (details?|information|particulars|data)", r"personal profile details?"],
}

_COMPILED = [(name, re.compile(rf"^(?:{'|'.join(pats)})$", re.I)) for name, pats in HEADINGS.items()]

_DECOR = re.compile(r"^[\s\-_=*#|•·▪■◆►»:.\d)(]+|[\s\-_=*#|•·▪■◆►«:.]+$")


def heading_of(line: str):
    """The canonical section name if this line is a heading, else None."""

    s = (line or "").strip()

    if not s or len(s) > 45:
        return None

    core = _DECOR.sub("", s)
    core = re.sub(r"\s+", " ", core).strip()

    if not core or len(core.split()) > 6:
        return None

    for name, rx in _COMPILED:
        if rx.match(core):
            return name

    return None
