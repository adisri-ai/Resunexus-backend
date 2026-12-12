"""
Institute -> tier (1 = elite, 2 = strong, 3 = well-known), decided locally.

Where the knowledge comes from: grading/institutes.json (editable starter list).
An embedding model cannot know which institutes are prestigious; MiniLM is used here
to RECOGNISE NAME VARIANTS of listed institutes ("Inst. of Technology, Bombay",
typos, word order) and is only trusted behind a strict guard. Anything not recognised
returns None - the caller then lets the LLM judge that resume, so we never guess.

Match order (first hit wins):
  1. exact name / alias              "IIT Bombay", "iitb"
  2. alias contained in the text     "B.Tech, IIT Bombay, Mumbai"  (aliases of <=4 letters never: "MIT")
  3. family rule                     any "IIT <place>", "NIT <place>", "IIIT <place>" ...
  4. typo repair, then 1-3 again     "Indain Institute of Technolgy Bombay"
  5. MiniLM similarity               variants, only if the distinctive words also agree
"""

import difflib
import json
import logging
import os
import re
import threading
import unicodedata
from dataclasses import dataclass

DATA_FILE = os.getenv("EDU_INSTITUTES_FILE", os.path.join(os.path.dirname(__file__), "institutes.json"))
MATCH_THRESHOLD = float(os.getenv("EDU_MATCH_THRESHOLD", "0.75"))
TYPO_CUTOFF = 0.82          # a word this similar to a known word is treated as a typo of it
MIN_COVERAGE = 0.5          # a matched alias must make up at least half of the text
STOP = frozenset("of the and at in for a".split())
MINILM_MODEL = os.getenv("EDU_MINILM_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# words that appear in many institute names; they cannot identify one on their own
GENERIC = frozenset(
    "of the and for in at a an institute institutes technology technological university college school engineering "
    "science sciences studies management education research academy centre center deemed autonomous campus "
    "department dept faculty state tech polytechnic higher learning".split()
)
_ABBREV = {"univ": "university", "uni": "university", "inst": "institute", "tech": "technology",
           "engg": "engineering", "eng": "engineering", "coll": "college", "dept": "department"}


@dataclass
class Match:
    name: str
    tier: int
    method: str          # exact | alias | family | fuzzy | semantic
    confidence: float


def normalize(raw: str) -> str:
    s = unicodedata.normalize("NFKD", raw or "").encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(_ABBREV.get(w, w) for w in s.split())


def _distinctive(norm: str):
    return [w for w in norm.split() if w not in GENERIC and not w.isdigit()]


def _ratio(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def _guard(anchor_norm: str, query_norm: str) -> bool:
    """Every distinctive word of the listed institute must appear (allowing typos) in the text,
    and the text may add at most one more. 'Bombay Institute of Technology' therefore never
    becomes 'Indian Institute of Technology Bombay'."""

    a, q = _distinctive(anchor_norm), _distinctive(query_norm)

    if not a:
        return False

    max_extra = 0 if len(a) == 1 else 1      # "Stanford Public School" is not Stanford

    used = set()
    for t in a:
        hit = next((i for i, w in enumerate(q) if i not in used and (_ratio(t, w) >= 0.85 or (len(w) >= 3 and t.startswith(w)))), None)
        if hit is None:
            return False
        used.add(hit)

    return len(q) - len(used) <= max_extra


class InstituteRegistry:

    def __init__(self, data_file=DATA_FILE, embedder="auto", threshold=MATCH_THRESHOLD):
        data = json.load(open(data_file, encoding="utf-8"))
        self.threshold = threshold
        self._embedder_choice = embedder          # "auto" | "minilm" | "hash" | "off" | an embedder object
        self._embedder = None
        self._embedder_ready = False
        self._lock = threading.Lock()
        self.entries = data["institutes"]
        self.families = [(f["name"], f["tier"], re.compile(f["pattern"])) for f in data.get("families", [])]

        self.exact, self.contains = {}, []
        self.anchor_norms, self.anchor_entry = [], []

        for e in self.entries:
            for label in [e["name"]] + e.get("aliases", []):
                n = normalize(label)
                if not n:
                    continue
                self.exact.setdefault(n, e)
                if len(n.replace(" ", "")) > 4:
                    self.anchor_norms.append(n)
                    self.anchor_entry.append(e)
                    # Only multi-word names may match INSIDE longer text. Short or single-word aliases
                    # (MIT, VIT, DU, Stanford, Cambridge) must be the whole text, otherwise
                    # "Cambridge School Kolkata" would become the University of Cambridge.
                    if " " in n:
                        self.contains.append((n, e))

        self.contains.sort(key=lambda x: -len(x[0]))            # longest first: "manipal institute of technology" before "mit"
        self._anchor_matrix = None

        # vocabulary used to repair typos ("indain" -> "indian")
        words = {w for n in self.anchor_norms for w in n.split() if len(w) >= 5}
        words |= {"indian", "institute", "institutes", "technology", "national", "management", "information",
                  "university", "science", "education", "research", "engineering", "college"}
        self.vocab = sorted(words)

    # ------------------------------------------------------------------ embedder (MiniLM)
    def _get_embedder(self):
        with self._lock:
            if self._embedder_ready:
                return self._embedder

            choice, emb = self._embedder_choice, None

            if choice == "auto":
                choice = os.getenv("EDU_EMBEDDER", "auto").lower()

            if not isinstance(choice, str):
                emb = choice
            elif choice != "off":
                try:
                    from rag.embedder import FastEmbedder, HashingEmbedder, np
                    if np is None:
                        raise RuntimeError("numpy not installed")
                    if choice in ("auto", "minilm"):
                        try:
                            emb = FastEmbedder(MINILM_MODEL)
                            logging.info("Education matching embedder: %s", emb.name)
                        except Exception as exc:
                            logging.warning("MiniLM unavailable (%s) - using hashing vectors for institute matching", exc)
                    if emb is None:
                        emb = HashingEmbedder()
                except Exception as exc:
                    logging.warning("No embedder for institute matching (%s): exact/alias/fuzzy only", exc)

            self._embedder, self._embedder_ready = emb, True
            return emb

    def warmup(self):
        """Load the model and embed the listed institutes now (so the first resume is not slow)."""
        self._ensure_anchors()

    def _ensure_anchors(self):
        emb = self._get_embedder()
        if emb is None:
            return None
        with self._lock:
            if self._anchor_matrix is None:
                self._anchor_matrix = emb.embed(self.anchor_norms)
        return self._anchor_matrix

    # ------------------------------------------------------------------ matching
    def _fix_typos(self, q: str) -> str:
        out = []
        for w in q.split():
            if len(w) >= 5 and w not in self.vocab:
                cand = difflib.get_close_matches(w, self.vocab, n=1, cutoff=TYPO_CUTOFF)
                w = cand[0] if cand else w
            out.append(w)
        return " ".join(out)

    def _lookup(self, q: str, raw: str, fuzzy: bool):
        """Stages 1-3 on an already normalised text."""

        tag = (lambda m: "fuzzy" if fuzzy else m)

        # 1. exact name / alias
        if q in self.exact:
            e = self.exact[q]
            return Match(e["name"], e["tier"], tag("exact"), 0.9 if fuzzy else 1.0)

        # 2. a multi-word alias inside the text, covering at least half of it
        q_tokens = [w for w in q.split() if w not in STOP]
        for n, e in self.contains:
            if re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", q):
                covered = len([w for w in n.split() if w not in STOP])
                if q_tokens and covered / len(q_tokens) >= MIN_COVERAGE:
                    return Match(e["name"], e["tier"], tag("alias"), 0.85 if fuzzy else 0.98)

        # 3. families: any IIT / NIT / IIIT / IIM ...
        for name, tier, rx in self.families:
            if rx.search(q):
                return Match(f"{name} ({raw.strip()[:60]})", tier, tag("family"), 0.85 if fuzzy else 0.95)

        return None

    def match(self, raw: str):
        q = normalize(raw)

        if len(q.replace(" ", "")) < 2:
            return None

        hit = self._lookup(q, raw, fuzzy=False)
        if hit:
            return hit

        # 4. typos: repair words that are one slip away from a known word, then try again
        fixed = self._fix_typos(q)
        if fixed != q:
            hit = self._lookup(fixed, raw, fuzzy=True)
            if hit:
                return hit

        # 5. MiniLM similarity, accepted only behind the guard
        matrix = self._ensure_anchors()
        if matrix is not None:
            import numpy as np
            v = self._get_embedder().embed([fixed])[0]
            sims = matrix @ v
            for i in np.argsort(-sims)[:5]:
                if sims[i] < self.threshold:
                    break
                if _guard(self.anchor_norms[i], fixed):
                    e = self.anchor_entry[i]
                    return Match(e["name"], e["tier"], "semantic", round(float(sims[i]), 3))

        return None


_registry = None
_registry_lock = threading.Lock()


def get_registry() -> InstituteRegistry:
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = InstituteRegistry()
        return _registry


def match_institute(raw: str):
    return get_registry().match(raw)


def warmup():
    try:
        get_registry().warmup()
    except Exception:
        logging.exception("Institute matcher warm-up failed (continuing)")
