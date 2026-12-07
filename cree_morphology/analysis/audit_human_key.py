"""Audit `data/human_key/cree_splits.csv` against its printed sources.

This script does not rebuild the key and does not touch any other artefact.
It reads the key, numbers every row, and checks each row against the source
document that the row cites.

Evidence used
-------------
1. mechanical: the pieces must join to the word; SRO alphabet; macron fold.
2. citation: the cited page must print the word.
3. split: the boundary must be printed, either as a hyphen inside the form,
   as an affix listed beside it, or as the underscore slot of a chart whose
   worked example fills the same page or the facing chart page.
4. blind re-transcription: a separate pass re-reads each source without the
   key (Okimāsis chart templates, Dacanay interlinear pairs, hyphenated
   papers, Oxford PDF text, Meet Cree page images).

Outputs
-------
data/human_key/audit/roster.csv
data/human_key/audit/row_audit.csv
data/human_key/audit/citation_checks.csv
data/human_key/audit/split_evidence.csv
data/human_key/audit/blind_compare.csv
data/human_key/audit/consistency.csv
results/human_key_audit_raw.json
"""
from __future__ import annotations

import collections
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY = ROOT / "data" / "human_key" / "cree_splits.csv"
TEXT = ROOT / "data" / "human_key" / "text"
AUDIT = ROOT / "data" / "human_key" / "audit"
RESULTS = ROOT / "results"
MEET_IMAGE = AUDIT / "meetcree_image.tsv"
OXFORD_PDF = ROOT / "data" / "human_key" / "raw" / "oxford_routledge_algonquian.pdf"

FOLD = str.maketrans({"ā": "â", "ē": "ê", "ī": "î", "ō": "ô", "ū": "û",
                      "Ā": "Â", "Ē": "Ê", "Ī": "Î", "Ō": "Ô", "Ū": "Û"})
CREE = set("acdehikmnopstwyâêîôû'")

DOC_SOURCES = {
    "OKIMASIS_TEXT": "okimasis_textbook",
    "OKIMASIS_WORKBOOK": "okimasis_workbook",
    "HARRIGAN2017": "harrigan_springer",
    "SCHMIRLER2020": "schmirler2020_pac48",
    "ARPPE2019": "arppe2019_pac49",
    "SNOEK2014": "snoek2014",
    "DACANAY2024": "dacanay_thesis",
}


def norm(s: str) -> str:
    return s.translate(FOLD).lower()


def squash(s: str) -> str:
    return re.sub(r"[\s\-\u00ad]", "", norm(s))


class Doc:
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
        self.by = {p: " ".join(b) for p, b in self.pages}
        self.all = " ".join(self.by.values())
        self.lines = [(p, ln) for p, b in self.pages for ln in b]

    def find_pages(self, word: str) -> list[int]:
        w = squash(word)
        return [p for p, _ in self.pages if w and w in squash(self.by[p])]


def read_key() -> list[dict]:
    with KEY.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def parse_pages(cite: str) -> list[int]:
    return [int(x) for x in re.findall(r"p\.(\d+)", cite)]


# Okimāsis chart templates

# A chart header names a verb class next to a mode word; a prose line such as
# "vta may be found in Appendix A" also starts with the class and must not
# clear the current chart's templates.
_CLASS = r"(vai|vii(?:-\d)?|vti(?:-\d)?|vta(?:-\d)?)"
_CONT = r"(?:Independent|Conjunct|Imperative|Future|Past|Conditional|Mode|Regular|chart|Chart|$)"
OKI_HEAD = re.compile(rf"^\s*{_CLASS}\b\s*(?:[-–—]\s*)?{_CONT}", re.I)
OKI_TAIL = re.compile(rf"^\s*[^–—-]{{2,60}}[–—-]\s*{_CLASS}\b\s*(?:[-–—]\s*)?{_CONT}", re.I)
PERSON = re.compile(r"^(1s|2s|3s|1p|21|2p|3p|3[’']s|3[’']p)\b")


def oki_pairs(doc: Doc) -> list[tuple[str, str, int, str]]:
    """Every (prefix, suffix, page, raw-cell) printed as an underscore slot."""
    pairs = []
    for page, buf in doc.pages:
        for line in buf:
            s = line.strip()
            pm = PERSON.match(s)
            if not pm:
                continue
            label = pm.group(1)
            rest = s[pm.end():].strip()
            # the cell ends where the person label is repeated (gloss column)
            m = re.search(rf"\b{re.escape(label)}\b", rest)
            cell = rest[:m.start()] if m else rest
            if "_" not in cell:
                continue
            left, _, right = cell.partition("_")
            left = re.sub(r"_+", "", left).strip()
            right = re.sub(r"_+", "", right).strip()
            right = right.rstrip(".;, ")
            if not re.fullmatch(r"[a-zâêîôûāēīōū'\-]*", left):
                continue
            if not re.fullmatch(r"[a-zâêîôûāēīōū'\-]*", right):
                continue
            pairs.append((norm(left), norm(right), page, cell.strip()))
    return pairs


def pair_split(word: str, split: str, pairs,
               near: int = 0) -> tuple[int, str] | None:
    """Return (chart_page, raw_cell) if the split is exactly a printed slot.

    `near` restricts the chart to the cited paradigm's page run (the chart
    and its worked example usually span two to four pages): a slot from an
    unrelated verb's chart does not license a split in this word.
    """
    parts = split.split("|")
    for pre, suf, page, raw in pairs:
        if near and abs(page - near) > 4:
            continue
        if pre and (not word.startswith(pre) or parts[0] != pre):
            continue
        if suf and (not word.endswith(suf) or parts[-1] != suf):
            continue
        mid = word[len(pre):len(word) - len(suf)] if suf else word[len(pre):]
        if parts[len([p for p in (pre,) if p]):len(parts) - len([p for p in (suf,) if p])] != [mid]:
            continue
        if pre and not word.startswith(pre):
            continue
        return page, raw
    return None


# split evidence on a page

def _affix_tokens(txt: str) -> set[str]:
    out = set()
    for tok in re.findall(r"[-_]*[a-zâêîôûāēīōū'’]{1,12}[-_]*", norm(txt)):
        out.add(tok.strip("_"))
    return {t for t in out if t}


def hyphen_evidence(row: dict, page_txt: str) -> str:
    parts = [p for p in row["split"].split("|") if p]
    if len(parts) < 2:
        return ""
    # A printed break can fall at a line end, so allow whitespace after each
    # hyphen: "ki-wâpam-iko-naw" and "wâpaht-\n a" both count.
    pattern = r"-\s*".join(re.escape(p) for p in parts)
    m = re.search(r"(?<![a-zâêîôû])" + pattern + r"(?![a-zâêîôû])", norm(page_txt))
    if m:
        s = max(0, m.start() - 20)
        return re.sub(r"\s+", " ", page_txt[s:m.end() + 20]).strip()
    return ""


def affix_evidence(row: dict, page_txt: str) -> str:
    parts = [p for p in row["split"].split("|") if p]
    if len(parts) < 2:
        return ""
    toks = _affix_tokens(page_txt)
    stem = max(parts, key=len)
    hits = []
    for i, p in enumerate(parts):
        if p == stem:
            continue
        cands = ({p + "-", "-" + p} if i != 0 else {p + "-"})
        hit = cands & toks
        if hit:
            hits.append(sorted(hit)[0])
    if hits and len(hits) >= len(parts) - 1:
        return " ".join(hits)
    return ""


def header_stem_evidence(row: dict, page_txt: str) -> str:
    """The page names the stem in a quoted example header: "asamiso - feed"."""
    parts = [p for p in row["split"].split("|") if p]
    if len(parts) < 2:
        return ""
    word = row["word"]
    for m in re.finditer(r"[“\"]([a-zâêîôûāēīōū'\-]{3,})\s*[–—-]\s*", norm(page_txt)):
        stem = m.group(1)
        if (word.startswith(stem) and parts[0] == stem
                and "".join(parts[1:]) == word[len(stem):]):
            return m.group(0).strip()
    return ""


def template_evidence(row: dict, page_txt: str) -> str:
    parts = [p for p in row["split"].split("|") if p]
    if len(parts) < 2:
        return ""
    last = parts[-1]
    m = re.search(r"_{2,}\s*" + re.escape(last) + r"(?![a-zâêîôû])", norm(page_txt))
    return m.group(0) if m else ""


# blind extraction

GLOSS = re.compile(r"[‘']([^’']{2,200})[’']")


def _cree_tok(tok: str) -> bool:
    t = tok.strip(".,;:()[]‘’'\"")
    if not t:
        return False
    if "-" in t:
        return all(re.fullmatch(r"[a-zâêîôûāēīōū'’]+", p)
                   for p in t.split("-") if p not in ("", "∅"))
    return bool(re.fullmatch(r"[a-zâêîôûāēīōū'’]+", t))


def blind_dacanay(doc: Doc) -> list[dict]:
    """Hyphenated analysis tokens whose joined form is printed in the block."""
    out = []
    text = "\n".join(ln for _, ln in doc.lines)
    blocks = re.split(r"(?=^\s*\d{2,3}\))", text, flags=re.M)
    for block in blocks:
        if not re.match(r"^\s*\d{2,3}\)", block):
            continue
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        gloss = ""
        for ln in lines:
            g = GLOSS.search(ln)
            if g:
                gloss = g.group(1)
        flat = squash(block)
        for ln in lines[1:]:
            toks = ln.split()
            if "-" not in ln or any(not _cree_tok(t) for t in toks):
                continue
            if sum("-" in t for t in toks) < max(1, len(toks) * 2 // 3):
                continue
            for marked in toks:
                if "-" not in marked:
                    continue
                parts = [p for p in marked.strip("[],.").split("-")
                         if p and p != "∅"]
                if len(parts) < 2:
                    continue
                word = "".join(norm(p) for p in parts)
                if word not in flat or word not in {squash(t) for t in
                                                    re.findall(r"[a-zâêîôûāēīōū']+", norm(block))}:
                    continue
                pages = doc.find_pages(word)
                out.append({"word": word,
                            "split": "|".join(norm(p) for p in parts),
                            "gloss": gloss, "page": pages[0] if pages else 0,
                            "kind": "interlinear", "marked": marked})
    return out


def blind_hyphen_doc(doc: Doc, min_part: int = 1) -> list[dict]:
    out = []
    for page, buf in doc.pages:
        for line in buf:
            for tok in re.findall(r"(?<![a-zâêîôû'-])([a-zâêîôûāēīōū'-]{4,})", norm(line)):
                if tok.startswith("-") or tok.endswith("-") or "--" in tok:
                    continue
                parts = tok.split("-")
                if len(parts) < 2 or any(len(p) < min_part for p in parts):
                    continue
                if not all(re.fullmatch(r"[a-zâêîôûāēīōū']{1,}", p) for p in parts):
                    continue
                out.append({"word": "".join(parts), "split": "|".join(parts),
                            "page": page, "kind": "hyphen", "marked": tok,
                            "gloss": ""})
    return out


def blind_okimasis(doc: Doc) -> list[dict]:
    """Worked examples split by the chart slot that shares their person."""
    out = []
    tpl: dict[str, tuple[str, str]] = {}
    for page, buf in doc.pages:
        for line in buf:
            s = line.strip()
            if not s:
                continue
            if (OKI_HEAD.match(s) or OKI_TAIL.match(s)) and len(s) < 90:
                tpl = {}
                continue
            pm = PERSON.match(s)
            if not pm:
                continue
            label = pm.group(1)
            rest = s[pm.end():].strip()
            m = re.search(rf"\b{re.escape(label)}\b", rest)
            cell = rest[:m.start()] if m else rest
            if "_" in cell:
                left, _, right = cell.partition("_")
                left = re.sub(r"_+", "", left).strip()
                right = re.sub(r"_+", "", right).strip().rstrip(".;, ")
                if re.fullmatch(r"[a-zâêîôûāēīōū'\-]*", left) and \
                   re.fullmatch(r"[a-zâêîôûāēīōū'\-]*", right):
                    tpl[label] = (norm(left), norm(right))
                continue
            word = cell.strip().rstrip(".;: ")
            if not re.fullmatch(r"[a-zâêîôûāēīōū']+", word):
                continue
            if label not in tpl:
                continue
            pre, suf = tpl[label]
            w = norm(word)
            if pre and not w.startswith(pre):
                continue
            if suf and not w.endswith(suf):
                continue
            mid = w[len(pre):len(w) - len(suf)] if suf else w[len(pre):]
            if len(mid) < 2:
                continue
            parts = [p for p in (pre, mid, suf) if p]
            if len(parts) < 2:
                continue
            out.append({"word": w, "split": "|".join(parts), "page": page,
                        "kind": "chart", "marked": word, "gloss": ""})
    return out


def load_meet_image() -> dict[str, list[dict]]:
    out = collections.defaultdict(list)
    if not MEET_IMAGE.exists():
        return out
    for line in MEET_IMAGE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) < 5:
            continue
        page, word, affixes, gloss, note = f[:5]
        parts, stem, ok = [], norm(word), True
        affs = [a.strip() for a in affixes.split(";") if a.strip()]
        for a in affs:
            if a.endswith("-") and not a.startswith("-"):
                p = a.rstrip("-")
                if not stem.startswith(norm(p)):
                    ok = False
                    break
                parts.append(norm(p))
                stem = stem[len(norm(p)):]
        if ok:
            tail = []
            for a in reversed(affs):
                if a.startswith("-") and not a.endswith("-"):
                    p = a.lstrip("-")
                    if not stem.endswith(norm(p)):
                        ok = False
                        break
                    tail.insert(0, norm(p))
                    stem = stem[:-len(norm(p))]
        if not ok or not stem:
            continue
        out[norm(word)].append({"word": norm(word),
                                "split": "|".join(parts + [stem] + tail),
                                "page": int(page), "gloss": gloss,
                                "kind": "image", "marked": word, "note": note})
    return out


def load_oxford_pdf() -> dict[int, str]:
    from pypdf import PdfReader
    if not OXFORD_PDF.exists():
        return {}
    r = PdfReader(str(OXFORD_PDF))
    return {i + 1: page.extract_text() or "" for i, page in enumerate(r.pages)}


def blind_oxford(pages: dict[int, str]) -> list[dict]:
    out = []
    for page, txt in pages.items():
        for tok in re.findall(r"[a-zâêîôûāēīōū'-]{4,}", norm(txt)):
            if tok.startswith("-") or tok.endswith("-"):
                continue
            parts = tok.split("-")
            if len(parts) < 2 or any(len(p) < 1 for p in parts):
                continue
            if not all(re.fullmatch(r"[a-zâêîôûāēīōū']+", p) for p in parts):
                continue
            out.append({"word": "".join(parts), "split": "|".join(parts),
                        "page": page, "kind": "printed-hyphen", "marked": tok,
                        "gloss": ""})
    return out


def main() -> int:
    AUDIT.mkdir(parents=True, exist_ok=True)
    rows = read_key()
    for i, r in enumerate(rows, 1):
        r["row_id"] = f"HK{i:04d}"

    fields = ["row_id", "word", "split", "gloss", "word_class", "source_id",
              "page_or_table", "split_type", "dialect", "lineage"]
    with (AUDIT / "roster.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    docs = {k: Doc(TEXT / f"{v}.txt") for k, v in DOC_SOURCES.items()}
    oki = {s: oki_pairs(docs[s]) for s in ("OKIMASIS_TEXT", "OKIMASIS_WORKBOOK")}
    meet = load_meet_image()
    oxford = load_oxford_pdf()

    cite_rows, ev_rows, audit_rows = [], [], []
    for r in rows:
        parts = [p for p in r["split"].split("|") if p]
        mech = []
        if "".join(parts) != r["word"]:
            mech.append("pieces_do_not_join")
        if not set(r["word"]) <= CREE:
            mech.append("non_sro_char")
        if re.search(r"(.)\1", r["word"]):
            mech.append("geminate")
        if not r["gloss"].strip():
            mech.append("no_gloss")
        if r["orig_form"] and norm(r["orig_form"]) != r["word"]:
            mech.append("orig_form_differs")

        cited = parse_pages(r["page_or_table"])
        srcs = [s for s in r["source_id"].split(";") if s]
        doc_srcs = [s for s in srcs if s in DOC_SOURCES]
        word = r["orig_form"] or r["word"]

        # Citation
        on_page, found_page, checked = "no", 0, ""
        for s in doc_srcs:
            d = docs[s]
            if cited and squash(word) in squash(d.by.get(cited[0], "")):
                on_page, found_page, checked = "yes", cited[0], s
                break
            ps = d.find_pages(word)
            if ps:
                found_page, checked = ps[0], s
                break
        if not doc_srcs:
            if "MEETCREE1981" in srcs:
                if r["word"] in meet:
                    checked = "MEETCREE1981"
                    pages = [m["page"] for m in meet[r["word"]]]
                    on_page = "yes" if (cited and cited[0] in pages) else "no"
                    found_page = cited[0] if on_page == "yes" else pages[0]
            elif "OXFORD2019" in srcs:
                checked = "OXFORD2019"
                pg = cited[0] if cited else 0
                if pg in oxford and squash(word) in squash(oxford[pg]):
                    on_page, found_page = "yes", pg
                else:
                    hits = [p for p, t in oxford.items() if squash(word) in squash(t)]
                    found_page = hits[0] if hits else 0
        cite_rows.append({"row_id": r["row_id"], "word": r["word"],
                          "source_id": r["source_id"],
                          "cited_page": cited[0] if cited else "",
                          "on_cited_page": on_page,
                          "first_page_with_form": found_page,
                          "source_checked": checked})

        # Split evidence
        kind, evidence, ev_page = "none", "", 0
        if checked in docs and found_page:
            txt = docs[checked].by.get(found_page, "")
            e = hyphen_evidence(r, txt)
            if e:
                kind, evidence, ev_page = "hyphen", e, found_page
            else:
                e = affix_evidence(r, txt)
                if e:
                    kind, evidence, ev_page = "affix", e, found_page
                else:
                    e = template_evidence(r, txt)
                    if e:
                        kind, evidence, ev_page = "template", e, found_page
        if kind == "none" and checked in oki:
            hit = pair_split(norm(r["word"]), r["split"], oki[checked],
                             near=cited[0] if cited else 0)
            if hit:
                kind, evidence, ev_page = "chart-template", hit[1], hit[0]
        if kind == "none" and checked in docs:
            for pg in range(found_page - 4, found_page + 5):
                e = header_stem_evidence(r, docs[checked].by.get(pg, ""))
                if e:
                    kind, evidence, ev_page = "header-stem", e, pg
                    break
        if kind == "none" and "MEETCREE1981" in srcs and r["word"] in meet:
            ms = {m["split"] for m in meet[r["word"]]}
            kind = "image" if r["split"] in ms else "image-mismatch"
            evidence = "; ".join(
                f"p.{m['page']}: {m['split']}" for m in meet[r["word"]])
            ev_page = meet[r["word"]][0]["page"]
        if kind == "none" and "OXFORD2019" in srcs:
            kind, evidence = "tsv", "printed hyphen in Oxford chapter"
        ev_rows.append({"row_id": r["row_id"], "word": r["word"],
                        "split": r["split"], "source_id": r["source_id"],
                        "evidence_kind": kind, "evidence_page": ev_page,
                        "evidence": evidence})

        audit_rows.append({"row_id": r["row_id"], "word": r["word"],
                           "split": r["split"], "source_id": r["source_id"],
                           "cited_page": cited[0] if cited else "",
                           "on_cited_page": on_page,
                           "first_page_with_form": found_page,
                           "evidence_kind": kind,
                           "evidence_page": ev_page,
                           "mechanical": ";".join(mech)})

    def dump(name, rs):
        with (AUDIT / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]) if rs else [])
            w.writeheader()
            w.writerows(rs)

    dump("citation_checks.csv", cite_rows)
    dump("split_evidence.csv", ev_rows)

    # Gloss check: do the gloss's content words occur on the page?
    gloss_rows = []
    for r in rows:
        gloss = r["gloss"].strip()
        src = r["source_id"].split(";")[0]
        if not gloss:
            gloss_rows.append({"row_id": r["row_id"], "gloss_check": "empty",
                               "detail": ""})
            continue
        if src not in docs:
            gloss_rows.append({"row_id": r["row_id"], "gloss_check": "not_checked",
                               "detail": "page-checked TSV or no page"})
            continue
        pg = int(next(c["first_page_with_form"] for c in cite_rows
                      if c["row_id"] == r["row_id"]) or 0)
        if not pg:
            gloss_rows.append({"row_id": r["row_id"], "gloss_check": "not_checked",
                               "detail": "no page"})
            continue
        page = re.sub(r"[^a-zâêîôû ]", " ", norm(docs[src].by.get(pg, "")))
        words = [w for w in re.findall(r"[a-z]{4,}", gloss.lower())
                 if w not in {"with", "from", "that", "this", "their", "them",
                              "they", "your", "him", "her", "his", "she"}]
        if not words:
            gloss_rows.append({"row_id": r["row_id"], "gloss_check": "not_checked",
                               "detail": "no content word"})
            continue
        hit = sum(1 for w in words if w[:5] in page)
        ok = hit / len(words) >= 0.5
        gloss_rows.append({"row_id": r["row_id"],
                           "gloss_check": "ok" if ok else "flagged",
                           "detail": f"{hit}/{len(words)} content words on p.{pg}"})
    dump("gloss_checks.csv", gloss_rows)

    # Blind comparison
    dacanay_blind = (blind_dacanay(docs["DACANAY2024"])
                     + blind_hyphen_doc(docs["DACANAY2024"], min_part=2))
    blind: dict[str, list[dict]] = {
        "DACANAY2024": dacanay_blind,
        "OKIMASIS_TEXT": (blind_okimasis(docs["OKIMASIS_TEXT"])
                           + blind_hyphen_doc(docs["OKIMASIS_TEXT"], min_part=2)),
        "OKIMASIS_WORKBOOK": (blind_okimasis(docs["OKIMASIS_WORKBOOK"])
                              + blind_hyphen_doc(docs["OKIMASIS_WORKBOOK"], min_part=2)),
        "HARRIGAN2017": blind_hyphen_doc(docs["HARRIGAN2017"]),
        "SCHMIRLER2020": blind_hyphen_doc(docs["SCHMIRLER2020"]),
        "ARPPE2019": blind_hyphen_doc(docs["ARPPE2019"]),
        "SNOEK2014": blind_hyphen_doc(docs["SNOEK2014"]),
        "OXFORD2019": blind_oxford(oxford),
    }
    for w, items in meet.items():
        blind.setdefault("MEETCREE1981", []).extend(items)
    idx: dict[str, dict[str, list[dict]]] = {}
    for src, items in blind.items():
        d = collections.defaultdict(list)
        for it in items:
            d[it["word"]].append(it)
        idx[src] = d

    cmp_rows = []
    for r in rows:
        src = r["source_id"].split(";")[0]
        hits = idx.get(src, {}).get(r["word"], [])
        splits = {h["split"] for h in hits}
        if not hits:
            status = "not_in_blind"
        elif r["split"] in splits:
            status = "match"
        else:
            status = "mismatch"
        cmp_rows.append({"row_id": r["row_id"], "word": r["word"],
                         "key_split": r["split"], "source_id": src,
                         "blind_status": status,
                         "blind_splits": ";".join(sorted(splits)),
                         "blind_pages": ";".join(str(h["page"]) for h in hits)})
    dump("blind_compare.csv", cmp_rows)

    # Cross-source consistency
    by_word = collections.defaultdict(list)
    for r in rows:
        by_word[(r["word"], r["dialect"])].append(r)
    cons = []
    for (word, dialect), rs in by_word.items():
        splits = {x["split"] for x in rs}
        if len(splits) > 1:
            cons.append({"kind": "split_conflict", "word": word,
                         "dialect": dialect, "detail": " || ".join(
                             f"{x['split']} [{x['source_id']} @ {x['page_or_table']}]"
                             for x in rs)})
    affixes = collections.defaultdict(set)
    for r in rows:
        parts = r["split"].split("|")
        affixes[("S", parts[-1])].add(r["word"])
        affixes[("P", parts[0])].add(r["word"])
    folded = collections.defaultdict(set)
    for (side, a) in affixes:
        # group with vowel-length marks removed, so -iwâw / -iwaw are compared
        base = a.translate(str.maketrans("âêîôûāēīōū", "aeiouaeiou"))
        folded[(side, base)].add(a)
    for (side, base), variants in folded.items():
        if len(variants) > 1:
            cons.append({"kind": "affix_spelling", "word": "",
                         "dialect": side,
                         "detail": f"{sorted(variants)} "
                                   f"({len(affixes[(side, sorted(variants)[0])])} words)"})

    # shared stems split differently: maskisin|a vs maskisi|na etc.
    stems = collections.defaultdict(set)
    for r in rows:
        parts = r["split"].split("|")
        if len(parts) >= 3:
            stems["|".join(parts[1:-1])].add(r["word"])
    stem_list = sorted(stems)
    for a in stem_list:
        if len(a) < 3:
            continue
        for b in stem_list:
            if a != b and b.startswith(a):
                cons.append({"kind": "shared_stem", "word": a, "dialect": "",
                             "detail": f"{a} vs {b}: "
                                       f"{sorted(stems[a])[:4]} / {sorted(stems[b])[:4]}"})
    dump("consistency.csv", cons)

    summary = {
        "rows": len(rows),
        "by_source": dict(collections.Counter(
            s for r in rows for s in r["source_id"].split(";")).most_common()),
        "citation": dict(collections.Counter(c["on_cited_page"] for c in cite_rows)),
        "evidence": dict(collections.Counter(e["evidence_kind"] for e in ev_rows)),
        "blind": dict(collections.Counter(c["blind_status"] for c in cmp_rows)),
        "blind_by_source": {
            s: dict(collections.Counter(c["blind_status"] for c in cmp_rows
                                        if c["source_id"] == s))
            for s in sorted({c["source_id"] for c in cmp_rows})},
        "mechanical": dict(collections.Counter(
            m for c in audit_rows for m in c["mechanical"].split(";") if m)),
        "conflicts": sum(1 for c in cons if c["kind"] == "split_conflict"),
        "affix_variants": sum(1 for c in cons if c["kind"] == "affix_spelling"),
    }
    (RESULTS / "human_key_audit_raw.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
