"""Run from the backend folder:  python tests/test_education.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from grading import institutes as I
from grading.education import (grade_education, split_education, parse_entries, ensure_education_criterion,
                               is_generic_education_criterion as generic, is_education_related as related, EDUCATION_CRITERION as EC)
# no model download in tests: exact / alias / family / typo matching only
I._registry = I.InstituteRegistry(embedder="off")

EXPERIENCE = ("EXPERIENCE\nAcme Corp - Software Engineer 2023-2025\n- Built payment APIs in Python serving 2M users\n"
              "- Reduced p99 latency by 35% through caching and query tuning\n- Led a team of four engineers\nSKILLS\nPython, SQL, Docker, Kubernetes, AWS")

def cv(education, before="Jane Doe\nBackend engineer", after=EXPERIENCE):
    return f"{before}\n{education}\n{after}"

A = "EDUCATION\nB.Tech in Computer Science and Engineering, Indian Institute of Technology Bombay, 2019-2023, CGPA: 8.5/10\nHigher Secondary, Delhi Public School, 2018, 94%"
B = ("Education\nIndian Institute of Technology Madras\nM.Tech Data Science | 2021 - 2023\nCGPA 9.2 / 10\n"
     "National Institute of Technology Trichy\nB.Tech Electronics | 2017 - 2021 | 8.1 CGPA")
C = "EDUCATION:\nBachelor of Engineering in Electronics\nAnna University, Chennai\n2014 - 2018, 78%"

def test_layout_degree_and_institute_on_one_line():
    r = grade_education(cv(A))
    assert r.score == 8.5, r.note
    assert "tier 1" in r.note and "2023" in r.note and "8.5/10" in r.note and r.note.endswith("[local]")

def test_layout_institute_first_two_degrees_best_one_wins():
    r = grade_education(cv(B))
    levels = {(e.level, e.match.tier) for e in r.entries}
    assert levels == {("master", 1), ("bachelor", 2)}, levels              # each degree got ITS OWN institute
    assert r.score == 10.0                                                  # 8 + 1 (master) + 1 (9.2/10), clamped

def test_layout_degree_then_institute_then_details():
    r = grade_education(cv(C))
    assert r.score == 6.5 and r.entries[0].match.name == "Anna University" and r.entries[0].year == 2018

def test_grade_formats():
    gpa = grade_education(cv("Education\nM.S. Computer Science, Stanford University, 2020-2022, GPA: 3.8/4.0"))
    assert gpa.score == 10.0                                               # 8 + 1 + 1
    pct = grade_education(cv("EDUCATION\nB.E. (CSE), Vellore Institute of Technology, 2018, 82%"))
    assert pct.score == 7.0                                                # 6.5 + 0.5
    none = grade_education(cv("EDUCATION\nB.Tech Mechanical Engineering, NIT Warangal, 2016-2020"))
    assert none.score == 6.5 and "no grade" in none.note                    # tier 2, nothing added
    low = grade_education(cv("EDUCATION\nB.Tech, IIT Kanpur, 2010-2014, CGPA 5.9/10"))
    assert low.score == 7.0                                                # 8 - 1

def test_education_text_is_removed_and_the_rest_kept():
    r = grade_education(cv(A))
    t = r.text_without
    assert "Indian Institute of Technology" not in t and "EDUCATION" not in t and "Higher Secondary" not in t
    assert "Acme Corp" in t and "Built payment APIs" in t and "Python, SQL, Docker" in t and "Jane Doe" in t
    mid = "Jane\nSKILLS\nPython\n" + A + "\nPROJECTS\nChat app in React\n" + EXPERIENCE
    t2 = grade_education(mid).text_without
    assert "React" in t2 and "Python" in t2 and "Bachelor" not in t2 and "Indian Institute" not in t2

def test_fallback_when_unsure_the_llm_decides():
    cases = {
        "unknown institute": cv("EDUCATION\nB.Sc Physics, Sunrise College of Science, 2020, 70%"),
        "no heading": "Jane Doe\nB.Tech IIT Bombay 2023\nExperience\nAcme",
        "only school": cv("EDUCATION\nHigher Secondary, Delhi Public School, 2018, 94%\nSecondary, DPS, 2016, 96%"),
        "known bachelor + unknown master": cv("EDUCATION\nB.Tech, IIT Delhi, 2015-2019, 8/10\nM.Tech, Obscure Engineering Institute, 2019-2021"),
        "empty": cv("EDUCATION\n"),
        "too long": cv("EDUCATION\n" + "\n".join(f"Course module {i} with a long description of what was studied in detail" for i in range(40))),
    }
    for name, text in cases.items():
        r = grade_education(text)
        assert r.score is None and r.text_without == "" and r.reason, (name, r)
    assert "not in the tier list" in grade_education(cases["unknown institute"]).reason

def test_unrecognised_next_heading_must_not_swallow_the_experience():
    swallowed = ("EDUCATION\nB.Tech, IIT Bombay, 2019-2023, 8.5/10\nWORK HISTORY & ACHIEVEMENTS\n"                  # heading not recognised
                 "Acme Corp 2023-2025\n- Built payment APIs in Python\n- Reduced latency by 35%\n- Led a team of four engineers\n- Migrated billing to Kubernetes")
    for text in (swallowed, ("Jane Doe, backend engineer. " + "Summary line about skills and interests. " * 40 + "\n") + swallowed):
        r = grade_education(text)
        assert r.score is None and r.text_without == "" and ("job-like" in r.reason or "too large" in r.reason), r.reason    # nothing removed, the LLM sees everything
    assert "job-like" in grade_education(("Jane Doe, backend engineer. " + "Summary line about skills and interests. " * 40 + "\n") + swallowed).reason

def test_short_resume_still_grades():
    r = grade_education("Jane\nEDUCATION\nB.Tech CSE, IIT Bombay, 2019-2023, 8.5/10\nSKILLS\nPython")
    assert r.score == 8.5

def test_ambiguous_names_are_not_graded_locally():
    for inst in ["Bombay Institute of Technology", "Stanford Public School", "MIT"]:
        assert grade_education(cv(f"EDUCATION\nB.Tech Computer Science, {inst}, 2020")).score is None, inst

def test_criterion_helpers():
    assert generic(EC) and generic("Degree from a reputed university") and generic("Bachelors or Masters degree from a premier institute")
    assert not generic("Master's degree in Computer Science") and not generic("B.Tech in Electronics") and not generic("Python programming")
    assert related("Master's degree in Computer Science") and related(EC) and related("CGPA above 8")
    assert not related("Python programming") and not related("Work experience in premier company in decent job role")
    base = ["Python", "SQL", "Docker", "Kubernetes", "AWS", "Git", "Testing", "APIs", "Work experience in premier company in decent job role"]
    out = ensure_education_criterion(base + ["Degree from a reputed university"])
    assert EC in out and len(out) == 10 and "Degree from a reputed university" not in out
    assert ensure_education_criterion(base + [EC]) == base + [EC]
    out = ensure_education_criterion(base)                                    # absent: appended (9 -> 10)
    assert out[-1] == EC and len(out) == 10
    full = base + ["Leadership"]                                              # 10 criteria, none about education: one is replaced
    out = ensure_education_criterion(full)
    assert EC in out and len(out) == 10 and "Work experience in premier company in decent job role" in out
    keep = ensure_education_criterion(base + ["Master's degree in Computer Science"])
    assert "Master's degree in Computer Science" in keep and EC in keep       # a specific requirement is kept, canonical added/replaced elsewhere

def test_split_flags():
    assert split_education("no sections here at all").reason == "no education heading"
    assert split_education(cv(A)).valid

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("OK ", n)
