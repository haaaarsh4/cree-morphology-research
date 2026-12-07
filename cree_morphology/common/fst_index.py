"""One FST access layer shared by the derived analyses (gold cache, morph vocabulary).

`fst_reanalysis.py` keeps its own copy so that the E6 artifact stays reproducible
byte-for-byte. New code imports from here instead.

The analyser is built for circumflex SRO; the corpus mixes macrons. The mapping is
one character to one character, so character offsets (and therefore boundary
offsets) are preserved.

An analysis is accepted only if

1. it is not marked `+Err/` (the analyser's error-tolerant fallback), and
2. the border generator reproduces the surface string exactly from the analysis.

Anything else counts as *unverifiable*, never as evidence that the form is not a
word.
"""
from __future__ import annotations

import collections
import re
from pathlib import Path

import hfst

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FST = DATA / "fst"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

TAG = re.compile(r"@[^@]*@")
CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
NORM = str.maketrans({"ā": "â", "ē": "ê", "ī": "î", "ō": "ô", "ū": "û", "ý": "y"})
CHARS = {chr(c) for c in range(97, 123)} | set("âêîôûāēīōū'-")


def normalise(word: str) -> str:
    return word.translate(NORM)


def words_of(text: str) -> list[str]:
    return [w for w in (CLEAN.sub("", x).lower() for x in text.split()) if len(w) > 1]


POS_TAGS = {"N", "V", "Ipc", "Pron", "Num", "Adv", "Interj", "Prt", "Conj",
            "Det", "Post", "CC", "Deg", "A", "Po"}


def pos_of(analysis: str) -> str:
    """First field that is a part-of-speech tag.

    A preverb analysis is `PV/e+onapemiw+V+AI+...`, so the POS is not always the
    second field; scanning for a known tag is robust to the preverb prefix.
    """
    for part in analysis.split("+"):
        if part in POS_TAGS:
            return part
    return "?"


def lemma_of(analysis: str) -> str:
    """The field immediately before the POS tag (handles preverb analyses)."""
    parts = analysis.split("+")
    for i, part in enumerate(parts):
        if part in POS_TAGS:
            return parts[i - 1] if i else part
    return parts[0]


class FSTIndex:
    def __init__(self) -> None:
        self.analyser = hfst.HfstInputStream(str(FST / "analyser-gt-desc.hfstol")).read()
        self.generator = hfst.HfstInputStream(
            str(FST / "generator-gt-desc.borders.hfstol")).read()
        self.cache: dict[str, dict | None] = {}
        self.stats = collections.Counter()
        self.stats = collections.Counter()

    def analyse(self, word: str) -> dict | None:
        """Return {analysis, segmented, lemma, morphs} or None."""
        if word in self.cache:
            return self.cache[word]
        target = normalise(word)
        found = None
        self.stats["lookups"] += 1
        analyses = self.analyser.lookup(target)
        if not analyses:
            self.stats["no_analysis"] += 1
        for analysis, _w in analyses[:6]:
            if "Err/" in analysis:
                self.stats["refused_error_only"] += 1
                continue
            simple = TAG.sub("", analysis)
            for generated, _g in self.generator.lookup(simple):
                marked = TAG.sub("", generated).replace("<", "|").replace(">", "|")
                marked = re.sub(r"\|{2,}", "|", marked).strip("|")
                if marked.replace("|", "") != target:
                    continue
                if not marked:
                    continue
                found = {
                    "analysis": simple,
                    "segmented": marked,
                    "lemma": lemma_of(simple),
                    "morphs": [m for m in marked.split("|") if m],
                }
                break
            if found:
                break
        if found:
            self.stats["gold"] += 1
        else:
            self.stats["unverifiable"] += 1
        self.cache[word] = found
        return found


def boundary_offsets(segmented: str) -> set[int]:
    """Character offsets of morpheme boundaries, excluding 0 and len(word)."""
    out, pos = set(), 0
    for part in segmented.split("|"):
        if not part:
            continue
        pos += len(part)
        out.add(pos)
    out.discard(pos)
    return out


def tokenize(word: str, pieces: set[str], maxlen: int) -> list[str]:
    """Greedy longest-match; always succeeds because the alphabet is in `pieces`."""
    out, i = [], 0
    while i < len(word):
        for size in range(min(maxlen, len(word) - i), 0, -1):
            cand = word[i:i + size]
            if cand in pieces:
                out.append(cand)
                i += size
                break
        else:
            out.append(word[i])
            i += 1
    return out


def boundaries(pieces: list[str]) -> set[int]:
    out, pos = set(), 0
    for p in pieces:
        pos += len(p)
        out.add(pos)
    out.discard(pos)
    return out


def prf(tp: float, fp: float, fn: float) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
