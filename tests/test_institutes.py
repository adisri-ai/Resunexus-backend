"""Run from the backend folder:  python tests/test_institutes.py
MiniLM itself cannot be downloaded in the test sandbox, so the semantic step is tested with the
hashing embedder and with a stand-in sentence model. The guard logic is the same either way."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from grading.institutes import InstituteRegistry, normalize, _guard

OFF  = InstituteRegistry(embedder="off")
HASH = InstituteRegistry(embedder="hash")

def get(reg, s):
    r = reg.match(s); return (r.tier, r.method) if r else None

def test_listed_names_and_aliases():
    assert get(OFF, "Indian Institute of Science, Bangalore") == (1, "exact")
    assert get(OFF, "Stanford University") == (1, "exact")
    assert get(OFF, "Georgia Tech") == (2, "exact")
    assert get(OFF, "Massachusetts Inst. of Technology") == (1, "exact")            # Inst. -> Institute
    assert get(OFF, "BITS Pilani, Rajasthan") == (2, "alias")
    assert get(OFF, "Vellore Institute of Technology (VIT)") == (2, "alias")
    assert get(OFF, "University of Mumbai, Mumbai") == (3, "alias")

def test_families_cover_every_campus():
    for text, tier in [("IIT Bombay", 1), ("Indian Institute of Technology Dharwad", 1), ("IIT Tirupati", 1), ("IIM Lucknow", 1),
                       ("National Institute of Technology Rourkela", 2), ("NIT Surathkal", 2), ("IIIT Allahabad", 2)]:
        assert get(OFF, text) == (tier, "family"), text

def test_short_and_single_word_aliases_cannot_hide_inside_other_names():
    assert get(OFF, "Manipal Institute of Technology (MIT)") == (2, "alias")
    assert OFF.match("Manipal Institute of Technology (MIT)").name == "Manipal Institute of Technology"
    assert get(OFF, "XYZ Institute of Technology (MIT)") is None                   # an unknown college must not become MIT
    assert get(OFF, "MIT") is None                                                 # ambiguous on its own -> LLM decides
    assert get(OFF, "Sunrise College of Commerce, DU Road") is None
    for fake in ["Stanford Public School", "Cambridge School Kolkata", "Oxford College of Engineering",
                 "Imperial College of Engineering and Technology Chennai"]:
        for reg in (OFF, HASH): assert reg.match(fake) is None, fake

def test_lookalikes_and_unknown_institutes_are_not_guessed():
    for fake in ["Bombay Institute of Technology", "Delhi Institute of Technology and Management", "Sunrise Engineering College",
                 "Global University of Applied Studies", "Pune Institute of Computer Technology", "Lausanne Institute of Hotel Management"]:
        for reg in (OFF, HASH): assert reg.match(fake) is None, fake

def test_guard():
    N = normalize
    assert _guard(N("Indian Institute of Technology Bombay"), N("Indian Institute of Technology Powai Bombay"))
    assert not _guard(N("Indian Institute of Technology Bombay"), N("Bombay Institute of Technology"))
    assert not _guard(N("Indian Institute of Technology Bombay"), N("Indian Institute of Technology Delhi"))
    assert not _guard(N("Stanford University"), N("Stanford Public School"))
    assert _guard(N("Jadavpur University"), N("Jadavpur Univ"))

def test_typos_are_repaired_then_matched_strictly():
    assert get(OFF, "Jadavpur Universty, Kolkata") == (2, "fuzzy")
    assert get(OFF, "Carnegie Melon University") == (1, "fuzzy")
    assert get(OFF, "Indain Institute of Technolgy Bombay") == (1, "fuzzy")
    assert get(OFF, "National Institute of Technolgy Warangal") == (2, "fuzzy")
    assert get(OFF, "Indian Instutute of Science") == (1, "fuzzy")
    assert OFF.match("Bombay Institut of Technolgy") is None                       # typos do not turn a lookalike into IIT

def test_semantic_step_with_hashing_vectors():
    r = HASH.match("University of Texas, Austin campus")
    assert r and (r.tier, r.method) == (2, "semantic")
    assert OFF.match("University of Texas, Austin campus") is None                  # without vectors: falls back to the LLM

class FakeSentenceModel:
    """Behaves like a sentence model for the guard test: similar word sets -> close vectors (no download)."""
    def __init__(self): self.vocab = {}
    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(256, dtype=np.float32)
            for w in t.split(): v[self.vocab.setdefault(w, len(self.vocab) % 256)] += 1
            out.append(v / (np.linalg.norm(v) or 1))
        return np.array(out)

def test_semantic_matches_still_need_the_guard():
    reg = InstituteRegistry(embedder=FakeSentenceModel(), threshold=0.5)
    assert reg.match("Institute of Technology Zurich") is None                      # similar vector, but 'eth' words are missing
    r = reg.match("University of Texas Austin"); assert r and r.tier == 2 and r.method == "semantic"

def test_embedder_failure_degrades_gracefully():
    import rag.embedder as E                           # simulate "model cannot be downloaded / fastembed missing"
    def boom(*a, **k): raise RuntimeError("no model")
    original, E.FastEmbedder = E.FastEmbedder, boom
    try:
        reg = InstituteRegistry(embedder="minilm")      # -> hashing vectors, never a crash
        assert get(reg, "IIT Madras") == (1, "family") and reg.match("totally unknown place") is None
        assert reg._get_embedder().name == "hash-v1"
    finally:
        E.FastEmbedder = original
    return
    assert get(reg, "IIT Madras") == (1, "family") and reg.match("totally unknown place") is None

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("OK ", n)
