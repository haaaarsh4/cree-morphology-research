"""Build a Plains Cree word-splitting dataset from open, human-authored sources.

Every row in `data/human_key/cree_splits.csv` is a word that a human author
printed with a morpheme break, or a form in a paradigm table whose affix the
author isolates.  Nothing here calls the GiellaLT transducer: this file is meant
to be the independent check *on* that transducer, so using it as a builder would
make the check circular.

Sources are parsed from `data/human_key/text/*.txt`, which `cree_morphology/common/pdf_text.py`
produces from the PDFs in `data/human_key/raw/`.  The parsers are deliberately
conservative: a candidate is accepted only when the printed pieces concatenate
back to the printed word.  Anything that needs an unprinted morphophonemic step
is dropped rather than guessed, and the count of dropped candidates is reported
in `results/human_key_stats.json`.

    python cree_morphology/datasets/build_human_key.py

Outputs
-------
data/human_key/cree_splits.csv     word,split,gloss,word_class,source_id,
                                   page_or_table,split_type,dialect,confidence,orig_form
data/human_key/unsplit_forms.csv   word,gloss,word_class,source_id,page_or_table,
                                   dialect,orig_form,note
data/human_key/fst_lineage.csv     rows from itwêwina, kept out of the key
results/human_key_stats.json       counts by source, split_type and dialect
"""
from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT = ROOT / "data" / "human_key" / "text"
OUT = ROOT / "data" / "human_key"
RESULTS = ROOT / "results"

# Sources written by the team that built the GiellaLT transducer (itwêwina and
# the ALTLab papers) or by scholars working directly with it.  Rows from these
# sources are kept, but flagged, so that the evaluation can be repeated on the
# rows that owe nothing to the transducer.  Wolfart & Carroll 1981 (Meet Cree)
# predates it by four decades; the Oxford chapter quotes Wolfart 1973 and
# Dahlstrom 1991, neither of which was written with the transducer in view.
LINEAGE_SOURCES = {
    "OKIMASIS_TEXT", "OKIMASIS_WORKBOOK", "SNOEK2014", "HARRIGAN2017",
    "SCHMIRLER2020", "ARPPE2019",
}

# Same fold as the FST pipeline (`cree_morphology/common/fst_index.py`): macron -> circumflex,
# one character to one character so boundary offsets survive.
FOLD = str.maketrans({
    "ā": "â", "ē": "ê", "ī": "î", "ō": "ô", "ū": "û",
    "Ā": "Â", "Ē": "Ê", "Ī": "Î", "Ō": "Ô", "Ū": "Û",
})
VOWELS = "aeiouâêîôû"
DIACRITIC = re.compile(r"[âêîôû]")
WORD_RE = re.compile(r"^[a-zâêîôûāēīōū']+$")
# One-character morphemes do occur (ê-, -k, -m, -w), so a piece may be one
# letter, but only from the Cree inventory.
SINGLE_OK = set("aeiouâêîôûktmns wpych".replace(" ", "")) | {"∅"}
# SRO letters used by Plains and Woods Cree.  Anything else means the token is
# English, a tag, or OCR debris rather than a Cree word.
CREE_ALPHABET = set("acdehikmnopstwyâêîôûāēīōūý'")
NOISE_PARTS = {"occurrences", "particle", "dialect", "suffix", "prefix"}

# Function words that also occur in Cree; used only to reject English compounds
# during hyphen harvesting, never to alter a Cree form.
ENGLISH_PARTS = {
    "pre", "post", "co", "in", "law", "stem", "final", "initial", "medial",
    "dialect", "sg", "pl", "r", "you", "me", "left", "right", "hand",
    "twenty", "one", "two", "self", "word", "based", "non", "and", "the",
    "of", "a", "an", "or", "to", "is", "are", "be", "by", "for", "with",
    "first", "second", "third", "person", "number", "form", "verb", "noun",
    "plural", "singular", "animate", "inanimate", "type", "token", "free",
    "bound", "root", "affix", "prefix", "suffix", "list", "line", "page",
}
# A short list of preverbs/grammatical morphemes: a hyphenated token is kept
# even without a diacritic only if one of its parts is one of these.
CREE_PREVERBS = {
    "ni", "ki", "o", "ê", "kâ", "kî", "ka", "ta", "wî", "pê", "isi", "miyo",
    "misi", "misti", "mahki", "kihci", "kêkā", "kēkā", "nēhiyaw", "nehiyaw",
    "kêc", "kēc", "kêt", "kēt", "ati", "mâci", "pôni", "nitawi", "kakwê",
    "nihtâ", "nôhte", "wîci", "pî", "ohci", "kîwê", "sipwê", "niska",
    "paskwâwi", "maskwa", "asinî", "sâkahikan", "mîci", "pimohtê",
}


def norm(word: str) -> str:
    return word.translate(FOLD).lower()


def is_cree_token(tok: str) -> bool:
    return bool(tok) and bool(WORD_RE.match(tok)) and len(tok) > 1


def is_piece(tok: str) -> bool:
    if tok in SINGLE_OK:
        return True
    if not is_cree_token(tok):
        return False
    return set(tok) <= CREE_ALPHABET


class Doc:
    """A page-marked text dump: `pages[n]` is the list of lines on page n."""

    PAGE = re.compile(r"^\f=== page (\d+) ===$")

    def __init__(self, path: Path):
        self.path = path
        self.pages: list[tuple[int, list[str]]] = []
        page, buf = 0, []
        for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
            m = self.PAGE.match(line)
            if m:
                if buf:
                    self.pages.append((page, buf))
                page, buf = int(m.group(1)), []
            else:
                buf.append(line)
        if buf:
            self.pages.append((page, buf))
        self.lines = [(p, ln) for p, buf in self.pages for ln in buf]

    def flat(self) -> str:
        return re.sub(r"\s+", " ", "\n".join(ln for _, ln in self.lines))

    def page_of(self, needle: str) -> int:
        for page, buf in self.pages:
            if any(needle in ln for ln in buf):
                return page
        return 0


ROWS: list[dict] = []
DROPPED: collections.Counter = collections.Counter()


def add(word: str, parts: list[str], *, gloss: str = "", word_class: str = "",
        source: str, place: str, split_type: str, dialect: str,
        confidence: str = "high") -> None:
    """Add one row after checking that the pieces reproduce the printed word."""
    if len(parts) < 2:
        return
    if "".join(parts) != word:
        DROPPED[f"{source}:pieces_do_not_concatenate"] += 1
        return
    if not all(is_piece(p) for p in parts):
        DROPPED[f"{source}:bad_piece"] += 1
        return
    ROWS.append({
        "word": norm(word),
        "split": "|".join(norm(p) for p in parts),
        "gloss": re.sub(r"\s+", " ", gloss).strip(),
        "word_class": word_class,
        "source_id": source,
        "page_or_table": place,
        "split_type": split_type,
        "dialect": dialect,
        "confidence": confidence,
        "orig_form": word,
        "lineage": ("fst_team" if source in LINEAGE_SOURCES else "independent"),
    })


# generic: hyphenated tokens in running text (human_explicit)

def harvest_hyphens(doc: Doc, *, source: str, dialect: str, place: str,
                    min_part: int = 1, max_parts: int = 8,
                    require_diacritic: bool = True,
                    need_surface: bool = False) -> None:
    """Hyphenated tokens from running text or tables.

    `need_surface=True` is for papers whose hyphenated line is an *analysis* of a
    word printed on an adjacent line.  The de-hyphenated string is then accepted
    only if it also occurs as a standalone token in the same document, which
    rejects underlying forms such as Snoek's `ni-atimw-isis` for `nicēmisis`.
    """
    text = "\n".join(ln for _, ln in doc.lines).replace("ˆ", "").replace("ˈ", "")
    words = set(re.findall(r"[a-zâêîôûāēīōūý']+", text.lower()))
    seen: set[tuple[str, str]] = set()
    for m in re.finditer(r"(?<![a-zâêîôû'-])([a-zâêîôûāēīōū'-]{4,})", text):
        tok = m.group(1)
        if tok.startswith("-") or tok.endswith("-") or "--" in tok:
            continue
        parts = tok.split("-")
        if len(parts) < 2 or len(parts) > max_parts:
            continue
        if any(len(p) < min_part for p in parts):
            continue
        if not all(is_piece(p) for p in parts):
            continue
        # single letters are Cree morphemes (a-, i-, -k, -w), never evidence
        # of an English compound, so the stoplists apply to longer parts only
        if any(len(p) > 1 and (p in ENGLISH_PARTS or p in NOISE_PARTS)
               for p in parts):
            continue
        flat = "".join(parts)
        if need_surface and flat not in words:
            DROPPED[f"{source}:no_surface_match"] += 1
            continue
        if require_diacritic and not DIACRITIC.search(flat):
            if not any(p in CREE_PREVERBS for p in parts):
                continue
        key = (flat, "-".join(parts))
        if key in seen:
            continue
        seen.add(key)
        page = doc.page_of(tok)
        add(flat, parts, source=source, place=f"{place}, p.{page}",
            split_type="human_explicit", dialect=dialect)


# source 2: Okimāsis, Cree: Language of the Plains (textbook + workbook)

_AFFIX = re.compile(r"-\s?([a-zâêîôûāēīōū]{1,7})")
_EQ = re.compile(
    r"([a-zâêîôûāēīōū'-]+)\s*(?:\(([^)]*)\))?\s*\+\s*"
    r"([a-zâêîôûāēīōū'-]+)\s*(?:\(([^)]*)\))?\s*=\s*"
    r"([a-zâêîôûāēīōū'-]+)")


def okimasis_equations(doc: Doc, source: str) -> None:
    """`base (gloss) + -affix = derived (gloss)` - the author's own equation."""
    flat = doc.flat()
    seen = set()
    for m in _EQ.finditer(flat):
        base, bgloss, affix, _agloss, derived = m.groups()
        b, a = base.rstrip("-"), affix.lstrip("-")
        if not (b + a == derived):
            continue
        if not DIACRITIC.search(derived):  # keeps English "love+able" out
            continue
        if (derived, b, a) in seen:
            continue
        seen.add((derived, b, a))
        page = doc.page_of(derived)
        add(derived, [b, a], gloss=bgloss or "", source=source,
            place=f"derivation table, p.{page}", split_type="human_paradigm",
            dialect="Plains Cree", confidence="high")


def okimasis_paradigms(doc: Doc, source: str) -> None:
    """Singular/plural, noun/locative and diminutive tables.

    The affix is the one the author states in the rule line above the table
    ("Add "-k" when ...").  A pair is accepted only if the plural is the
    singular plus that affix, or the singular minus its final vowel plus the
    affix (the "drop the vowel and add -a" rules).  The weaker case is marked
    medium, because the deleted vowel is the author's rule rather than a
    printed character.
    """
    current: list[str] = []
    seen: set[tuple[str, str]] = set()
    for page, buf in doc.pages:
        for line in buf:
            low = line.lower()
            if ("add" in low or "suffix" in low or "ending is" in low) and "-" in line:
                found = _AFFIX.findall(line)
                if found:
                    current = sorted(set(found), key=len, reverse=True)
            if line.count("=") < 2:
                continue
            cells = re.split(r"\s{2,}", line.strip())
            pairs = [c.split("=", 1) for c in cells if c.count("=") == 1]
            if len(pairs) < 2:
                continue
            (sing, sgloss), (plur, plgloss) = pairs[0], pairs[1]
            sing, plur = sing.strip(), plur.strip()
            if not (is_cree_token(sing) and is_cree_token(plur)) or sing == plur:
                continue
            for affix in current:
                if plur == sing + affix:
                    conf, parts = "high", [sing, affix]
                elif plur == sing[:-1] + affix:
                    conf, parts = "medium", [sing[:-1], affix]
                else:
                    continue
                if len(parts[0]) < 2:
                    continue
                if (plur, "|".join(parts)) in seen:
                    break
                seen.add((plur, "|".join(parts)))
                add(plur, parts, gloss=plgloss, source=source,
                    place=f"paradigm table, p.{page}", split_type="human_paradigm",
                    dialect="Plains Cree", confidence=conf)
                break


def okimasis_word_gloss_lists(doc: Doc, source: str) -> None:
    """Vocabulary lists shaped `creeform  english gloss` (no boundary printed)."""
    started = False
    for page, buf in doc.pages:
        for line in buf:
            low = line.lower()
            if "examples of the many" in low or \
               "stems which can be conjugated" in low or \
               "examples of verb stems that do not require any change" in low or \
               ("are:" in low and "stems ending" in low):
                started = True
                continue
            if not started:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            m = re.match(r"^([a-zâêîôûāēīōū'-]{3,})\s+([a-z][a-z ,'/()-]{2,})$",
                         stripped)
            if not m:
                if stripped[:1].isupper() or stripped.startswith("Note"):
                    started = False
                continue
            word, gloss = m.groups()
            if not is_cree_token(word):
                continue
            UNSPLIT.append({
                "word": norm(word), "gloss": gloss.strip(), "word_class": "VAI",
                "source_id": source, "page_or_table": f"stem list, p.{page}",
                "dialect": "Plains Cree", "orig_form": word,
                "note": "vocabulary list; no boundary printed",
            })


# Verb charts
#
# Every chapter prints a slot chart and then a worked example:
#
# vti-1 - Independent Mode
# 1s ni______ēn.  1s   I _______ it.
# ...
# Example: vti-1 “wāpahta - see it”
# 1s niwāpahtēn.  1s   I see it.
#
# The chart states which prefix and suffix belong to each person; the example
# supplies the printed word.  A row is emitted only where those affixes sit at
# the edges of the printed form, so the break is the author's, not inferred.

_CLASS = r"(vai|vii(?:-\d)?|vti(?:-\d)?|vta(?:-\d)?)"
_CHART_HEAD = re.compile(rf"^{_CLASS}\b[^\n]*$", re.I)
# Many charts are headed the other way round: "Independent Mode - VAI".
_CHART_TAIL = re.compile(rf"^[^–—-]*[–—-]\s*{_CLASS}\b", re.I)
_EX_HEAD = re.compile(rf"^Example:[^“”\"]*?\b{_CLASS}\b", re.I)
_PERSON = re.compile(r"^(1s|2s|3s|1p|21|2p|3p|3[’']s|3[’']p)\b")


def _person(label: str) -> str:
    return label.replace("’", "'").replace("‘", "'")


def _template(text: str) -> tuple[str, str] | None:
    """`ni______ēn` -> ('ni', 'ēn'); `______am` -> ('', 'am')."""
    body = text.rstrip(".;,. ")
    if "_" not in body:
        return None
    left, _, right = body.partition("_")
    left = left.strip().strip("_").strip()
    right = right.strip().strip("_").strip()
    if not re.fullmatch(r"[a-zâêîôûāēīōū'\-]*", left.lower()):
        return None
    if not re.fullmatch(r"[a-zâêîôûāēīōū'\-]*", right.lower()):
        return None
    return left.lower(), right.lower()


def okimasis_verb_paradigms(doc: Doc, source: str) -> None:
    charts: dict[str, dict[str, tuple[str, str]]] = {}
    current: str | None = None
    in_chart = False
    for page, buf in doc.pages:
        for line in buf:
            stripped = line.strip()
            if not stripped:
                continue
            head = _CHART_HEAD.match(stripped)
            if (head or _CHART_TAIL.match(stripped)) and len(stripped) < 90:
                current = (head.group(1) if head
                           else _CHART_TAIL.match(stripped).group(1)).lower()
                charts.setdefault(current, {})
                in_chart = True
                continue
            ex = _EX_HEAD.match(stripped)
            if ex:
                current = ex.group(1).lower()
                in_chart = False
                continue
            if not current:
                continue
            pm = _PERSON.match(stripped)
            if not pm:
                # "Plural object (...)" introduces the next chart, not prose.
                if stripped.lower().startswith(("singular object", "plural object")):
                    in_chart = True
                elif in_chart:
                    in_chart = False
                continue
            label = re.escape(pm.group(1))
            row = re.match(rf"^{label}\s+(.+?)\s+{label}\b\s*(.*)$", stripped)
            rest = stripped[pm.end():].strip()
            if in_chart:
                cell = row.group(1) if row else (rest.split()[0] if rest else "")
                if "_" in cell:
                    tpl = _template(cell)
                    if tpl:
                        charts[current][_person(pm.group(1))] = tpl
                        continue
                in_chart = False
            if row:
                first, tail = row.group(1).strip(), row.group(2).strip()
            else:
                bits = rest.split(None, 1)
                first, tail = (bits[0] if bits else ""), (bits[1] if len(bits) > 1 else "")
            form = first.rstrip(".,;: ").strip()
            gloss = tail or ""
            if " " in form or not is_cree_token(form.replace("'", "")):
                continue
            tpl = charts.get(current, {}).get(_person(pm.group(1)))
            if not tpl:
                continue
            pre, suf = tpl
            low = form.lower()
            if pre and not low.startswith(pre):
                continue
            if suf and not low.endswith(suf):
                continue
            middle = low[len(pre):len(low) - len(suf)] if suf else low[len(pre):]
            if len(middle) < 2 or not is_piece(middle):
                continue
            parts = [p for p in (pre, middle, suf) if p]
            wclass = current.split("-")[0].upper()
            add(form, parts, gloss=gloss, word_class=wclass, source=source,
                place=f"{current} chart, p.{page}",
                split_type="human_paradigm", dialect="Plains Cree",
                confidence="high")


def harvest_okimasis(name: str, source: str) -> None:
    doc = Doc(TEXT / f"{name}.txt")
    okimasis_equations(doc, source)
    okimasis_paradigms(doc, source)
    okimasis_verb_paradigms(doc, source)
    harvest_hyphens(doc, source=source, dialect="Plains Cree",
                    place="running text")
    okimasis_word_gloss_lists(doc, source)


# source 3: Schmirler et al. 2020, derivational morphology (root/medial/final)

def harvest_schmirler() -> None:
    doc = Doc(TEXT / "schmirler2020_pac48.txt")
    harvest_hyphens(doc, source="SCHMIRLER2020", dialect="Plains Cree",
                    place="examples (1), (2)")
    # Table 2/3 lay the word out above a morpheme row.  The text dump loses the
    # column alignment, so the only recoverable rows are words built directly
    # from the slash-marked morphemes printed under them.  We reconstruct each
    # candidate and keep it only when the pieces concatenate exactly.
    flat = doc.flat()
    for stem, gloss in re.findall(r"\b([a-zâêîôû-]{6,})-\s*'([^']{2,40})'", flat):
        if "-" in stem:
            continue
        parts = STEM_SPLITS.get(norm(stem))
        if parts and "".join(parts) == norm(stem):
            add(stem, parts, gloss=gloss, source="SCHMIRLER2020",
                place="Tables 2-3 (secondary derivation)",
                split_type="human_lexical", dialect="Plains Cree")
    # Table 3's three stems are readable directly from the morpheme row.
    for word, parts in (
        ("kanawêyim", ["kanaw", "êyi", "m"]),
        ("kanawêyimiskwêwê", ["kanaw", "êyi", "m", "iskwêw", "ê"]),
        ("kanawêyimiskwêwêski", ["kanaw", "êyi", "m", "iskwêw", "ê", "ski"]),
        ("pimipayi", ["pim", "payi"]),
        ("pimipayihtâ", ["pim", "payi", "htâ"]),
    ):
        add(word, parts, source="SCHMIRLER2020",
            place="Tables 2-3 (root/medial/final)",
            split_type="human_lexical", dialect="Plains Cree")


STEM_SPLITS = {
    "waskawîstamâso": ["waskaw", "î", "st", "amaw", "iso"],
    "pimipayihcikêstamâso": ["pim", "payi", "htâ", "kê", "stamaw", "iso"],
}


# source 4/5/7: ALTLab papers with hyphenated analyses

def harvest_hyphen_paper(name: str, source: str, place: str,
                         need_surface: bool = False) -> None:
    doc = Doc(TEXT / f"{name}.txt")
    harvest_hyphens(doc, source=source, dialect="Plains Cree", place=place,
                    need_surface=need_surface)


# source 8: Dacanay 2024, Woods Cree (interlinear morpheme lines)

_EXNUM = re.compile(r"^\s*(\d{2,3})\)")
_SMALLCAPS = re.compile(r"[\u1d00-\u1d7f\u0280\u0262\u0299\u029f]")
_GLOSS = re.compile(r"[‘']([^’']{2,200})[’']")


def harvest_dacanay() -> None:
    doc = Doc(TEXT / "dacanay_thesis.txt")
    text = "\n".join(ln for _, ln in doc.lines)
    blocks = re.split(r"(?=^\s*\d{2,3}\))", text, flags=re.M)
    for block in blocks:
        if not _EXNUM.match(block):
            continue
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        # The gloss line is the one carrying ‘...’.
        gloss = ""
        for ln in lines:
            m = _GLOSS.search(ln)
            if m and not _SMALLCAPS.search(ln) and len(m.group(1)) >= 2:
                gloss = m.group(1)  # the last quoted line is the sentence gloss
        # Morpheme tokens: hyphenated, lower-case Cree, from lines that are not
        # the surface line itself.
        anal: dict[str, str] = {}
        for ln in lines[1:]:
            if _SMALLCAPS.search(ln):
                continue
            for tok in ln.split():
                tok = tok.strip(".,;:()")
                if "-" not in tok or not re.search(r"[a-zâêîôû]", tok):
                    continue
                surface = tok.replace("-", "").replace("∅", "")
                if surface and all(is_cree_token(p) for p in tok.replace("∅", "").split("-")):
                    anal.setdefault(surface, tok)
        if not anal:
            continue
        wclass = ""
        for ln in lines[:3]:
            m = re.search(r"\b(VTA|VTI|VAI|VII)\b", ln)
            if m:
                wclass = m.group(1)
                break
        page = doc.page_of(lines[0][:40])
        for surface, marked in anal.items():
            parts = [p for p in marked.split("-") if p and p != "∅"]
            if len(parts) < 2:
                continue
            conf = "high" if "".join(parts) == surface else "medium"
            add(surface, parts, gloss=gloss, word_class=wclass,
                source="DACANAY2024", place=f"interlinear example, p.{page}",
                split_type="human_explicit", dialect="Woods Cree",
                confidence=conf)
    # Hyphenated forms printed in prose and tables (e.g. preverb sequences).
    harvest_hyphens(doc, source="DACANAY2024", dialect="Woods Cree",
                    place="running text", min_part=2)


# source 9: Bloomfield 1934, Plains Cree Texts -> unsplit only

BLOOM = TEXT.parent / "raw" / "bloomfield_djvu.txt"
_NUM = re.compile(r"^\s*\((\d{1,3})\)\s*(.*)$")
# Bloomfield's transcription has no length marks and uses u for the long back
# vowel, so the SRO alphabet check does not apply; this one does.
BLOOM_ALPHABET = set("acehikmnopstuwy'")


def bloom_ok(word: str) -> bool:
    if not set(word) <= BLOOM_ALPHABET:
        return False
    # Cree has no geminate consonant letters; a doubled letter is an English
    # word that survived OCR ("suppose", "little").
    return not re.search(r"(.)\1", word)


# The Cree texts occupy the first half of the volume and their English
# translations the second.  Sentence numbers restart with every text, so they
# cannot be used as keys; the two halves are paired by position instead, and a
# sentence is called English when it carries several English function words.
_ENGLISH_HINT = re.compile(
    r"\b(the|and|he|she|they|his|her|him|was|were|is|are|of|that|with|to|it)\b",
    re.I)
_ENGLISH_TOKENS = {
    "the", "and", "he", "she", "they", "his", "her", "him", "was", "were",
    "is", "are", "of", "that", "with", "to", "it", "a", "an", "in", "on",
    "for", "you", "i", "we", "me", "my", "not", "but", "as", "at", "by",
    "from", "this", "these", "those", "there", "then", "when", "what",
}


def harvest_bloomfield() -> None:
    """Word forms only: the volume prints no morpheme breaks.

    Sentences are numbered afresh in each text, so they are grouped per text and
    the English half is joined by number within its own text, never by global
    position.  A Cree word still gets only the translation of its sentence; the
    source prints no word gloss, and the note says so.
    """
    if not BLOOM.exists():
        return
    texts: list[dict[str, dict[int, str]]] = []
    current = {"cree": {}, "eng": {}}
    last = 0
    for line in BLOOM.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _NUM.match(line)
        if not m:
            continue
        n, body = int(m.group(1)), m.group(2).strip()
        if not body:
            continue
        if n == 1 and last > 1:
            texts.append(current)
            current = {"cree": {}, "eng": {}}
        last = n
        if len(_ENGLISH_HINT.findall(body)) >= 2:
            current["eng"].setdefault(n, body)
        else:
            current["cree"].setdefault(n, body)
    texts.append(current)

    for group in texts:
        for n, sentence in sorted(group["cree"].items()):
            gloss = group["eng"].get(n, "")
            seen: set[str] = set()
            for tok in re.findall(r"[A-Za-zāēīōū']+", sentence):
                tok = tok.strip("'")
                w = tok.lower()
                if (len(w) < 3 or w in _ENGLISH_TOKENS or w in seen
                        or not bloom_ok(w)):
                    continue
                seen.add(w)
                UNSPLIT.append({
                    "word": w, "gloss": gloss, "word_class": "",
                    "source_id": "BLOOMFIELD1934",
                    "page_or_table": f"text sentence ({n})",
                    "dialect": "Plains Cree", "orig_form": tok,
                    "note": ("Bloomfield's own transcription, not SRO; no morpheme "
                             "break printed; English is the translation of the "
                             "sentence, not a word gloss"),
                })


# source 11: itwêwina (FST lineage, kept out of the key)

# source 12: Wolfart & Carroll 1981, Meet Cree (page-checked transcription)

MEETCREE = TEXT / "meetcree_checked.tsv"


def harvest_meetcree() -> None:
    """Rows from `meetcree_checked.tsv`, which was read off the page images.

    The archive.org text layer is tesseract output that loses h, î and every
    long-vowel mark (`nimöbkomân` for nimôhkomân, `sfsip` for sîsîp), so it
    cannot be parsed for words.  Each transcribed line records the affixes the
    book prints beside the form ("ni-", "-inân"); this function puts the affix
    at the edge of the printed word and makes the remainder the stem.  Nothing
    is split that the book does not print, and a row whose affix is not at the
    edge is counted as dropped rather than repaired.
    """
    if not MEETCREE.exists():
        return
    for line in MEETCREE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 4:
            continue
        page, word, affixes, gloss = fields[:4]
        page_text = fields[4] if len(fields) > 4 else ""
        word = word.strip()
        affixes = [a.strip() for a in affixes.split(";") if a.strip()]
        parts: list[str] = []
        stem = word
        ok = True
        for affix in affixes:
            if affix.endswith("-") and not affix.startswith("-"):
                piece = affix.rstrip("-")
                if not stem.startswith(piece):
                    ok = False
                    break
                parts.append(piece)
                stem = stem[len(piece):]
        if not ok:
            DROPPED["MEETCREE1981:affix_not_at_edge"] += 1
            continue
        tail: list[str] = []
        for affix in reversed(affixes):
            if affix.startswith("-") and not affix.endswith("-"):
                piece = affix.lstrip("-")
                if not stem.endswith(piece):
                    ok = False
                    break
                tail.insert(0, piece)
                stem = stem[:-len(piece)]
        if not ok:
            DROPPED["MEETCREE1981:affix_not_at_edge"] += 1
            continue
        if not stem:
            DROPPED["MEETCREE1981:empty_stem"] += 1
            continue
        before = len(ROWS)
        add(word, parts + [stem] + tail, gloss=gloss, source="MEETCREE1981",
            place=f"p.{page} ({page_text})" if page_text else f"p.{page}",
            split_type="human_paradigm", dialect="Plains Cree")
        if len(ROWS) == before:
            DROPPED["MEETCREE1981:not_added"] += 1


# source 13: Oxford, "Algonquian" (printed hyphenated examples)

OXFORD = TEXT / "oxford_checked.tsv"


def harvest_oxford() -> None:
    """Printed hyphenated Cree examples from the Oxford handbook chapter.

    Only the lines transcribed in `oxford_checked.tsv` are used: the chapter
    also prints Meskwaki, Passamoquoddy, Ojibwe and Oji-Cree, and a blanket
    hyphen harvester would file those as Cree.  The split is the printed
    hyphenation, nothing else.
    """
    if not OXFORD.exists():
        return
    for line in OXFORD.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 4:
            continue
        page, marked, gloss, dialect = fields[:4]
        page_text = fields[4] if len(fields) > 4 else ""
        parts = [p for p in marked.strip().split("-") if p]
        add("".join(parts), parts, gloss=gloss, source="OXFORD2019",
            place=f"p.{page} ({page_text})" if page_text else f"p.{page}",
            split_type="human_explicit", dialect=dialect.strip())


def harvest_itwewina() -> None:
    path = TEXT.parent / "raw" / "itwewina_wapamew.html"
    if not path.exists():
        return
    import html
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", raw, flags=re.S)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    seen = set()
    for tok in re.findall(r"[a-zâêîôûêîôâ'-]{6,}", text):
        if "-" not in tok or tok.startswith("-") or tok.endswith("-"):
            continue
        parts = tok.split("-")
        if len(parts) < 2 or any(len(p) < 1 for p in parts):
            continue
        if "".join(parts) in seen:
            continue
        seen.add("".join(parts))
        FSTROWS.append({
            "word": norm("".join(parts)), "split": "|".join(norm(p) for p in parts),
            "gloss": "", "word_class": "", "source_id": "ITWEWINA",
            "page_or_table": "entry wâpamêw, preverb hyphenation",
            "split_type": "fst_lineage", "dialect": "Plains Cree",
            "confidence": "fst_lineage", "orig_form": tok,
        })


TYPE_PRIORITY = {"human_explicit": 3, "human_lexical": 2, "human_paradigm": 1}


def merge(rows: list[dict]) -> tuple[list[dict], dict]:
    groups: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        key = (row["word"], row["split"], row["dialect"])
        if key not in groups:
            groups[key] = dict(row, sources=[row["source_id"]],
                               places=[row["page_or_table"]],
                               types=[row["split_type"]])
            continue
        g = groups[key]
        g["sources"].append(row["source_id"])
        g["places"].append(row["page_or_table"])
        g["types"].append(row["split_type"])
        if row["lineage"] == "independent":
            g["lineage"] = "independent"
        if not g["gloss"] and row["gloss"]:
            g["gloss"] = row["gloss"]
        if not g["word_class"] and row["word_class"]:
            g["word_class"] = row["word_class"]
    # conflicts: same word and dialect, different split
    by_word: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for (word, split, dialect) in groups:
        by_word[(word, dialect)].add(split)
    conflicts = 0
    out = []
    for (word, split, dialect), g in groups.items():
        g["source_id"] = ";".join(dict.fromkeys(g.pop("sources")))
        g["page_or_table"] = ";".join(dict.fromkeys(g.pop("places")))
        g["split_type"] = max(dict.fromkeys(g.pop("types")),
                              key=lambda t: TYPE_PRIORITY.get(t, 0))
        if len(by_word[(word, dialect)]) > 1:
            g["confidence"] = "conflict"
            conflicts += 1
        out.append(g)
    out.sort(key=lambda r: (r["dialect"], r["word"], r["split"], r["source_id"]))
    return out, {"conflict_rows": conflicts,
                 "conflict_words": sum(1 for v in by_word.values() if len(v) > 1)}



UNSPLIT: list[dict] = []
FSTROWS: list[dict] = []

FIELDS = ["word", "split", "gloss", "word_class", "source_id",
          "page_or_table", "split_type", "dialect", "confidence", "orig_form",
          "lineage"]
UNSPLIT_FIELDS = ["word", "gloss", "word_class", "source_id", "page_or_table",
                  "dialect", "orig_form", "note"]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    harvest_okimasis("okimasis_textbook", "OKIMASIS_TEXT")
    harvest_okimasis("okimasis_workbook", "OKIMASIS_WORKBOOK")
    harvest_schmirler()
    harvest_hyphen_paper("snoek2014", "SNOEK2014", "examples (1)-(2), (9)",
                         need_surface=True)
    harvest_hyphen_paper("harrigan_springer", "HARRIGAN2017",
                         "Table 1, example (20)")
    harvest_hyphen_paper("arppe2019_pac49", "ARPPE2019", "example (1)")
    harvest_meetcree()
    harvest_oxford()
    harvest_dacanay()
    harvest_bloomfield()
    harvest_itwewina()

    rows, merge_stats = merge(ROWS)

    # unsplit: dedupe by (word, source) keeping the first gloss
    seen: set[tuple[str, str]] = set()
    unsplit = []
    for row in UNSPLIT:
        key = (row["word"], row["source_id"])
        if key in seen:
            continue
        seen.add(key)
        unsplit.append(row)
    unsplit.sort(key=lambda r: (r["source_id"], r["word"]))

    write_csv(OUT / "cree_splits.csv", rows, FIELDS)
    write_csv(OUT / "unsplit_forms.csv", unsplit, UNSPLIT_FIELDS)
    write_csv(OUT / "fst_lineage.csv", FSTROWS, FIELDS)

    by_source = collections.Counter()
    for row in rows:
        for s in row["source_id"].split(";"):
            by_source[s] += 1
    # A word is "inside a paradigm" when some printed table isolates one of its
    # affixes (human_paradigm).  The pre-merge rows are used so that a word is
    # not demoted when the same split is also printed in running text.
    paradigm_words = {r["word"] for r in ROWS if r["split_type"] == "human_paradigm"}
    by_dialect_words = collections.defaultdict(set)
    for row in rows:
        by_dialect_words[row["dialect"]].add(row["word"])
    outside = {d: len(ws - paradigm_words) for d, ws in by_dialect_words.items()}
    stats = {
        "generated_by": "cree_morphology/datasets/build_human_key.py",
        "rows": len(rows),
        "unique_words": len({r["word"] for r in rows}),
        "unique_words_plains": len({r["word"] for r in rows
                                    if r["dialect"] == "Plains Cree"}),
        "by_source": dict(by_source.most_common()),
        "by_split_type": dict(collections.Counter(r["split_type"] for r in rows)),
        "by_dialect": dict(collections.Counter(r["dialect"] for r in rows)),
        "by_confidence": dict(collections.Counter(r["confidence"] for r in rows)),
        "by_word_class": dict(collections.Counter(r["word_class"] or "(none)"
                                                  for r in rows)),
        "multi_morpheme_segments": dict(sorted(collections.Counter(
            r["split"].count("|") + 1 for r in rows).items())),
        "unsplit_rows": len(unsplit),
        "unsplit_by_source": dict(collections.Counter(
            r["source_id"] for r in unsplit).most_common()),
        "fst_lineage_rows": len(FSTROWS),
        "by_lineage": dict(collections.Counter(r["lineage"] for r in rows)),
        "paradigm_words": len(paradigm_words),
        "words_outside_paradigms": outside,
        "dropped_candidates": dict(DROPPED.most_common()),
        **merge_stats,
    }
    (RESULTS / "human_key_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
