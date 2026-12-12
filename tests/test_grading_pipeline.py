"""Quick end-to-end check of the new path (fake LLM):  python tests/test_grading_pipeline.py"""
import os, sys
os.environ.update(EDU_EMBEDDER="hash", EMBEDDING_BACKEND="hash")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import types
sys.modules["langchain_core"] = types.ModuleType("langchain_core")
m = types.ModuleType("langchain_core.messages"); m.SystemMessage = m.HumanMessage = type("M", (), {"__init__": lambda s, content: setattr(s, "content", content)}); sys.modules["langchain_core.messages"] = m
g = types.ModuleType("langchain_groq"); g.ChatGroq = lambda **k: types.SimpleNamespace(bind=lambda **kw: None); sys.modules["langchain_groq"] = g
from grading import pipeline as P
from grading.education import EDUCATION_CRITERION as EC
from processing.cleanup import clean_resume_text

sent = []                                                   # what the "LLM" is asked: (text, criteria)
import llm_service.llm as L
def fake_score(text, skills, scope=""): sent.append((text, list(skills))); return [7.0] * len(skills), 7.0
L.score_cv_against_skills = fake_score
L.lookup_cached_score = lambda *a, **k: None
L.score_cv_for_criterion = lambda text, c, scope="": (sent.append((text, [c])), 6.0)[1]

SKILLS = ["Python", "SQL", EC, "Work experience in premier company in decent job role"]
RAW = ("Jane Doe\nXXX | XXX\nDate of Birth: 01/01/1999\n\nEDUCATION\nB.Tech in CSE, Indian Institute of Technology Bombay, 2019-2023, CGPA 8.5/10\n\n"
       "EXPERIENCE\nAcme Corp - Software Engineer 2023-2025\n- Built payment APIs in Python serving 2M users\n- Led a team of four engineers\n\n"
       "SKILLS\nPython, SQL, Docker\n\nHOBBIES\nChess")
CV = clean_resume_text(RAW)

# 1. confident education -> scored locally, section removed from the prompt, scores merged in order
g = P.grade_resume(CV, SKILLS, "u")
text, crit = sent[-1]
assert crit == ["Python", "SQL", "Work experience in premier company in decent job role"] and EC not in crit
assert "Indian Institute of Technology" not in text and "EDUCATION" not in text and "Acme Corp" in text and "Chess" not in text and "Date of Birth" not in text
assert g.scores == [7.0, 7.0, 8.5, 7.0] and g.edu_local and "IIT" in g.edu_note and g.total == sum(g.scores) / 4
print("OK  local education score 8.5; prompt had", len(text), "of", len(RAW), "chars and 3 of 4 criteria")

# 2. unknown institute -> falls back: the LLM gets the education section and all criteria
CV2 = clean_resume_text(RAW.replace("Indian Institute of Technology Bombay", "Sunrise College of Science"))
g2 = P.grade_resume(CV2, SKILLS, "u"); text2, crit2 = sent[-1]
assert crit2 == SKILLS and "Sunrise College of Science" in text2 and not g2.edu_local and g2.scores == [7.0] * 4
print("OK  unknown institute -> LLM judges education from the full text")

# 3. a JD-specific education requirement keeps the education text in the prompt (the generic one is still local)
S3 = SKILLS + ["Master's degree in Computer Science"]
g3 = P.grade_resume(CV, S3, "u"); text3, crit3 = sent[-1]
assert "Indian Institute of Technology" in text3 and EC not in crit3 and "Master's degree in Computer Science" in crit3 and g3.scores[2] == 8.5
print("OK  JD-specific education criterion: LLM keeps seeing the education text")

# 4. no education criterion at all -> the education section is simply left out of the prompt
g4 = P.grade_resume(CV, ["Python", "SQL"], "u"); assert "Indian Institute" not in sent[-1][0] and g4.scores == [7.0, 7.0]
print("OK  no education criterion -> education text left out")

# 5. re-adding the education criterion later needs no LLM call; others go through the same text rules
n = len(sent)
assert P.lookup_criterion(CV, EC, "u") == 8.5 and P.score_criterion(CV, EC, "u") == 8.5 and len(sent) == n
assert P.score_criterion(CV, "Docker", "u") == 6.0 and "Indian Institute" not in sent[-1][0]
print("OK  criteria endpoint path: local education score without an LLM call")
s = P.snapshot(); assert s["education_scored_locally"] >= 2 and s["approx_tokens_saved"] > 0
print("   stats:", {k: v for k, v in s.items() if k != "fallback_reasons"}, s["fallback_reasons"])
