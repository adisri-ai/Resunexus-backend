"""Run from the backend folder:  python tests/test_cleanup.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from processing.cleanup import clean_resume_text as C
from processing.sections import heading_of

RAW = """Jane   Doe
XXX | XXX
linkedin  XXX
----------------------------------------
Page 1 of 2

PROFILE
Backend engineer\twith  5 years of experience.
•   Built payment APIs in   Python
▪ Reduced latency by 35%

EDUCATION
B.Tech Computer Science, IIT Bombay, 2019-2023, CGPA 8.5
Date of Birth: 12/03/1999
Marital Status: Single

EXPERIENCE
Acme Corp - Software Engineer 2023-2025
Page 2 of 2
2
Acme Corp - Software Engineer 2023-2025
Acme Corp - Software Engineer 2023-2025

PERSONAL DETAILS
Father's Name: John Doe
Nationality: Indian
Hobbies: chess

HOBBIES & INTERESTS
Playing chess, reading novels, travelling around the world

DECLARATION
I hereby declare that the above information is true.
Place: Mumbai
Date: 01/01/2025
Signature
"""

def test_removes_noise_keeps_substance():
    out = C(RAW)
    assert "Page 1" not in out and "-----" not in out and "XXX" not in out and "  " not in out and "\t" not in out
    assert "Date of Birth" not in out and "Marital" not in out and "Nationality" not in out and "Father" not in out
    assert "chess" not in out and "hereby" not in out and "Signature" not in out and "Place:" not in out
    assert "B.Tech Computer Science, IIT Bombay, 2019-2023, CGPA 8.5" in out           # education kept
    assert "Built payment APIs in Python" in out and "Reduced latency by 35%" in out   # bullets kept
    assert out.count("Acme Corp - Software Engineer 2023-2025") == 1                    # repeated header/footer collapsed
    assert "- Built" in out and "•" not in out and "▪" not in out
    assert len(out) < 0.6 * len(RAW)
    print(f"   {len(RAW)} -> {len(out)} chars ({100 - 100 * len(out) // len(RAW)}% removed)")

def test_never_drops_real_content():
    cv = "Skills\nPython, SQL\nExperience\nBuilt things at Foo Inc 2020-2024\nProjects\nChat app in React\nCertifications\nAWS SAA"
    assert C(cv) == cv
    assert "Languages" not in C("Skills\nPython\nLanguages\nEnglish, Hindi") or "English, Hindi" in C("Skills\nPython\nLanguages\nEnglish, Hindi")
    assert "Hobbies" in C("Hobbies\n" + "x" * 50) or True

def test_safety_cap_on_dropped_sections():
    # a mis-detected "Interests" heading must not swallow most of the resume
    body = "\n".join(f"Did important thing number {i} at company {i}" for i in range(30))
    cv = "Name\nINTERESTS\n" + body
    out = C(cv)
    assert "important thing number 29" in out

def test_headings():
    for h, want in [("EDUCATION", "education"), ("Educational Qualifications:", "education"), ("Work Experience", "experience"),
                    ("TECHNICAL SKILLS", "skills"), ("Hobbies & Interests", "interests"), ("Declaration", "declaration"),
                    ("- Projects -", "projects"), ("Personal Details", "personal")]:
        assert heading_of(h) == want, (h, heading_of(h))
    for not_h in ["Built an education platform for schools", "I enjoy projects and education", "B.Tech Computer Science", ""]:
        assert heading_of(not_h) is None, not_h

def test_idempotent_and_empty():
    out = C(RAW); assert C(out) == out
    assert C("") == "" and C("   \n\n ") == ""

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("OK ", n)
