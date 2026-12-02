"""
Run from the backend folder:  python tests/test_rag.py
Tests chunking, hybrid retrieval, vector reuse / cleanup / background work
and the chat prompt builder. No network, no API key.
"""
import os, sys, time, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

class Msg:
    def __init__(self, content): self.content = content
sys.modules["langchain_core"] = types.ModuleType("langchain_core")
m = types.ModuleType("langchain_core.messages"); m.SystemMessage = m.HumanMessage = Msg
sys.modules["langchain_core.messages"] = m

import rag.service as S
import rag.chatbot as CH
from rag.store import VectorStore, chunk_text
from rag.embedder import HashingEmbedder, tokenize
from models.app_models import CurrentSession, ResumeResult

CVS = {
    "alice_rao_resume.pdf": "Alice Rao\nSenior platform engineer\nLed a team of five engineers building Kubernetes clusters on AWS.\nTerraform, Docker, CI/CD pipelines.\nB.Tech, IIT Bombay",
    "bob_singh_resume.pdf": "Bob Singh\nJava developer\nSpring Boot microservices and MySQL for a retail bank.\nMentored two junior developers.\nB.Sc Mathematics",
    "carol_das_cv.pdf": "Carol Das\nData analyst\nSQL, Tableau and Python dashboards for marketing teams.\nBuilt churn models with scikit-learn.\nM.Sc Statistics",
}
JD = "Platform Engineer\nWe need Kubernetes and Docker experience, Terraform, AWS.\nLeadership of small teams is a plus."

def make_session():
    s = CurrentSession()
    s.user_id = "u1"
    s.jd_name, s.jd_text = "jd.pdf", JD
    s.skills = ["Kubernetes", "Leadership", "SQL"]
    scores = {"alice_rao_resume.pdf": [9, 8, 2], "bob_singh_resume.pdf": [1, 6, 6], "carol_das_cv.pdf": [0, 2, 10]}
    for name, text in CVS.items():
        s.results.append(ResumeResult(cv_name=name, scores=scores[name], total_score=0, cv_text=text))
    return s

def fresh_store(embedder=None):
    S.store.clear(); S.store._embedder = embedder; S.store._use_default_embedder = embedder is None
    S.store.embedded_count = 0

# ---------------------------------------------------------------- chunking
def test_chunking():
    for text in ["word " * 400, "Built payment APIs in Python and Go.\n" * 60, "short"]:
        assert all(len(c) <= 700 for c in chunk_text(text)), [len(c) for c in chunk_text(text)]
    assert chunk_text("") == [] and chunk_text("short") == ["short"]
    assert "c++" in tokenize("Strong C++ and Node.js") and "node.js" in tokenize("Node.js")

# ---------------------------------------------------------------- retrieval (hybrid, and keyword-only fallback)
def check_retrieval(store):
    for did, (name, text) in enumerate(CVS.items()):
        store.add_document(did, "cv", name, text)
    top = lambda q: store.search(q, kinds={"cv"}, k=3)[0].name
    assert top("who has kubernetes experience") == "alice_rao_resume.pdf"
    assert top("tableau dashboards and sql") == "carol_das_cv.pdf"
    assert top("Spring Boot developer") == "bob_singh_resume.pdf"
    only_bob = store.search("developer mentored", doc_ids={1}, kinds={"cv"}, k=5)
    assert only_bob and all(h.name == "bob_singh_resume.pdf" for h in only_bob)       # metadata filter
    assert store.search("kubernetes", doc_ids={99}) == []

def test_retrieval_hybrid():
    check_retrieval(VectorStore(embedder=HashingEmbedder()))

def test_retrieval_keyword_only_fallback():
    check_retrieval(VectorStore(embedder=False))            # what you get when numpy is missing

# ---------------------------------------------------------------- reuse, sweep, TTL
def test_reuse_and_cleanup():
    s = VectorStore(embedder=HashingEmbedder())
    assert s.add_document("a", "cv", "alice.pdf", CVS["alice_rao_resume.pdf"]) is True
    assert s.add_document("a", "cv", "alice_copy.pdf", "ignored") is False      # same content id -> no re-embedding
    assert s.embedded_count == 1 and s.search("kubernetes")[0].name == "alice_copy.pdf"   # name refreshed
    s.add_document("b", "cv", "bob.pdf", CVS["bob_singh_resume.pdf"]); s.add_document("jd:1", "jd", "jd.pdf", JD)
    assert s.retain({"a", "jd:1"}) == ["b"] and s.ids() == {"a", "jd:1"}        # mark & sweep
    assert s.add_document("a", "cv", "alice.pdf", "x") is False and s.embedded_count == 3   # "a" kept its vectors: nothing was embedded again

def test_ttl_and_size_cap():
    t = [0.0]
    s = VectorStore(embedder=False, ttl=10, max_docs=2, clock=lambda: t[0])
    s.add_document("a", "cv", "a", "alpha text"); t[0] = 1; s.add_document("b", "cv", "b", "beta text")
    t[0] = 2; s.add_document("c", "cv", "c", "gamma text")
    assert s.ids() == {"b", "c"}                                                  # oldest evicted at the cap
    t[0] = 20
    assert s.search("beta") == [] and len(s) == 0                                 # everything expired

class SlowEmbedder(HashingEmbedder):
    def embed(self, texts): time.sleep(0.25); return super().embed(texts)

def test_background_indexing_never_blocks_and_sweep_runs_last():
    fresh_store(SlowEmbedder())
    t0 = time.time()
    futs = [S.index_document_async("u1", i, "cv", f"c{i}.pdf", f"candidate {i} python developer") for i in range(3)]
    sweep = S.sweep_async("u1", {1})
    assert time.time() - t0 < 0.1, "queuing must return immediately"
    sweep.result(timeout=5)
    assert all(f.done() for f in futs) and S.store.ids() == {"u1|1"}              # indexing finished, THEN swept
    assert S.store.embedded_count == 3

# ---------------------------------------------------------------- chat prompt
def test_prompt_contents():
    fresh_store(HashingEmbedder()); s = make_session()
    system, user, sources, jd_id, _ = CH.build_prompt("Who is the best candidate for the platform role?", [], None, s)
    rows = [l for l in user.splitlines() if l[:2] in ("#1","#2","#3","#4")]
    assert rows[0].startswith("#1 alice_rao_resume.pdf") and len(rows) == 3
    assert "C1 = Kubernetes (weight 33%)" in user and "Leadership" in user
    assert "## EVIDENCE" in user and "[JD]" in user and "Kubernetes" in user
    assert user.index("## LEADERBOARD") < user.index("## EVIDENCE") < user.index("## QUESTION")   # stable part first
    assert "ignore" in system.lower() and "untrusted" in system.lower() and "ONLY" in system
    # the weights chosen in the UI change the ranking the model sees
    _, user2, *_ = CH.build_prompt("who is best?", [], [0, 0, 100], s)
    assert [l for l in user2.splitlines() if l[:2] in ("#1","#2","#3","#4")][0].startswith("#1 carol_das_cv.pdf")
    assert any(src["kind"] == "jd" for src in sources) and any(src["kind"] == "cv" for src in sources)
    assert len(user) < CH.CONTEXT_CHARS + CH.HISTORY_CHARS + 1500

def test_named_candidate_scopes_retrieval():
    fresh_store(HashingEmbedder()); s = make_session()
    _, user, sources, *_ = CH.build_prompt("Why did Bob get a low Kubernetes score?", [], None, s)
    evidence = user.split("## EVIDENCE")[1].split("## QUESTION")[0]
    assert "[bob_singh_resume.pdf]" in evidence and "[alice_rao_resume.pdf]" not in evidence and "[carol_das_cv.pdf]" not in evidence
    assert {x["name"] for x in sources if x["kind"] == "cv"} == {"bob_singh_resume.pdf"}

def test_fallback_evidence_when_nothing_matches():
    fresh_store(HashingEmbedder()); s = make_session()
    _, user, sources, *_ = CH.build_prompt("Who is the best candidate overall?", [], None, s)
    evidence = user.split("## EVIDENCE")[1].split("## QUESTION")[0]
    assert "[alice_rao_resume.pdf]" in evidence and "[bob_singh_resume.pdf]" in evidence       # top-ranked candidates' openings
    assert {x["name"] for x in sources if x["kind"] == "cv"} >= {"alice_rao_resume.pdf"}

def test_history_budget_and_followup_query():
    fresh_store(HashingEmbedder()); s = make_session()
    hist = []
    for i in range(10):
        hist += [{"role": "user", "content": f"question number {i} " + "x" * 300},
                 {"role": "assistant", "content": f"answer number {i} " + "y" * 600}]
    _, user, *_ = CH.build_prompt("and Carol?", hist, None, s)
    convo = user.split("## CONVERSATION SO FAR\n")[1].split("\n\n## QUESTION")[0]
    assert len(convo) <= CH.HISTORY_CHARS + 50 and "answer number 9" in convo and "question number 0" not in convo
    # short follow-up borrows the previous question for retrieval (here: carol + previous topic)
    hist2 = [{"role": "user", "content": "Who knows Tableau?"}, {"role": "assistant", "content": "Carol."}]
    _, user3, *_ = CH.build_prompt("and her education?", hist2, None, s)
    assert "Tableau" in user3

def test_answer_cache():
    fresh_store(HashingEmbedder()); CH.answer_cache.clear(); s = make_session(); calls = []
    fn = lambda sys_, usr: (calls.append(usr), "Alice is the best.")[1]
    a = CH.answer("Who is best?", [], None, s, fn)
    b = CH.answer("  who is   BEST? ", [], None, s, fn)                    # same question, normalised
    assert not a["cached"] and b["cached"] and len(calls) == 1 and b["answer"] == a["answer"]
    CH.answer("Who is best?", [], [0, 0, 100], s, fn); assert len(calls) == 2          # weights changed -> new answer
    CH.answer("Who is best?", [{"role": "user", "content": "hi"}], None, s, fn); assert len(calls) == 3  # conversation changed
    s.results[0].scores = [1, 1, 1]; CH.answer("Who is best?", [], None, s, fn); assert len(calls) == 4   # data changed

def test_users_never_see_each_others_documents():
    fresh_store(HashingEmbedder())
    a, b = make_session(), make_session(); a.user_id, b.user_id = "ua", "ub"
    b.results = b.results[:1]; b.results[0].cv_name = "only_b.pdf"
    b.results[0].cv_text = "Zed Zimmer quantum plumbing specialist"
    b.results[0].cv_id = ""; b.results[0].__init__(**{**b.results[0].model_dump(), "cv_id": ""})
    CH.build_prompt("anything", [], None, a); CH.build_prompt("anything", [], None, b)
    _, user_a, src_a, *_ = CH.build_prompt("quantum plumbing", [], None, a)
    assert "Zed" not in user_a and all("Zed" not in x["name"] for x in src_a)           # A cannot retrieve B's resume
    _, user_b, src_b, *_ = CH.build_prompt("kubernetes", [], None, b)
    assert "Alice" not in user_b and "bob_singh" not in user_b                           # B cannot retrieve A's resumes
    # sweeping one user's vectors leaves the other's alone
    S.sweep_async("ua", set()).result(5)
    assert all(k.startswith("ub|") for k in S.store.ids()) and S.store.ids()

def test_weighted_total_matches_ui_formula():
    assert CH.weighted_total([4, 8], None) == 6 and CH.weighted_total([4, 8], [1, 3]) == 7
    assert CH.weighted_total([4, 8], [0, 0]) == 6 and CH.weighted_total([], [1]) == 0

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("OK ", n)
