"""Apply the audit verdicts: keep v1, write v2 and the changelog.

Rules
-----
* v1 is a byte-for-byte copy of the key as audited.
* v2 keeps every row.  A row is never dropped; rows that cannot be verified
  are labelled `unverified` and stay in the file.
* Every field change is written to AUDIT_CHANGELOG.csv with the old value,
  the new value, a reason and the printed evidence.
* No split is invented.  Where the source prints no boundary, the row is
  marked `unsupported_split` and its split is left as it was.

    python cree_morphology/datasets/apply_audit.py
"""
from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "human_key"
KEY = DATA / "cree_splits.csv"
V1 = DATA / "cree_splits_v1.csv"
V2 = DATA / "cree_splits_v2.csv"
CHANGELOG = DATA / "AUDIT_CHANGELOG.csv"
AUDIT = DATA / "audit"

# Hyphenated tokens the harvester picked up from English prose or CMO spelling
# rules. None is a Cree form in SRO.
NOT_CREE = {
    "HK0495": ("de-emphasis", "English compound in running prose"),
    "HK0665": ("mid-sentence", "English compound in running prose"),
    "HK0791": ("non-dependent", "English compound in running prose"),
    "HK0795": ("non-speech", "English compound in running prose"),
    "HK0819": ("past-tense", "English compound in running prose"),
    "HK0825": ("post-hoc", "English compound in running prose"),
    "HK0836": ("semi-independent", "English compound in running prose"),
    "HK0837": ("site-wide", "English compound in running prose"),
    "HK0870": ("tense-tense", "English compound in running prose"),
    "HK0873": ("two-week", "English compound in running prose"),
    "HK0881": ("west-to-east", "English compound in running prose"),
}

# Word/split corrections
CORRECTIONS = {
    "HK0320": {
        "word": "omaskisiniwâwa",
        "split": "o|maskisin|iwâw|a",
        "page_or_table": "example (1), p.2 (o-maskisin-iwˆaw-a)",
        "note": ("source prints omaskisiniwˆawa and analyses o-maskisin-iwˆaw-a; "
                 "the circumflex on w is the length mark of the following â"),
        "evidence": "Snoek 2014, example (1), p.2: o-maskisin-iwˆaw-a 'their shoes'",
    },
    "HK0444": {
        "word": "mâcinêhiyawêwin",
        "split": "mâci|nêhiyawêwin",
        "note": ("harvester dropped the capital M of the title Mâci-nêhiyawêwin, "
                 "producing a non-word; the hyphen is printed"),
        "evidence": "Harrigan et al. 2017, references: Mâci-nêhiyawêwin = Beginning Cree",
    },
    "HK0896": {
        "word": "mâcinêhiyawêwin",
        "split": "mâci|nêhiyawêwin",
        "note": "same title, harvested without its initial m",
        "evidence": "Dacanay 2024, p.28: mâci-nêhiyawêwin:",
    },
    "HK0496": {
        "word": "îmîcisot",
        "split": "î|mîcisot",
        "page_or_table": "orthography rule, p.163 (- ee-meetchisot > î-mîcisot)",
        "note": ("ee-meetchisot is CMO input to a conversion rule, not an SRO "
                 "word; the rule prints the SRO output î-mîcisot"),
        "evidence": "Dacanay 2024, p.163: - ee-meetchisot > î-mîcisot",
    },
    "HK0497": {
        "word": "îmîcisot",
        "split": "î|mîcisot",
        "page_or_table": "orthography rule, p.163 (- ee-meetsisot > î-mîcisot)",
        "note": "second CMO spelling of the same SRO form; duplicate after correction",
        "evidence": "Dacanay 2024, p.163: - ee-meetsisot > î-mîcisot",
    },
    "HK0502": {
        "page_or_table": "interlinear example, p.94;interlinear example, p.109",
        "note": "printed analysis ithiniw-ak is on p.94, not p.93",
        "evidence": "Dacanay 2024, p.94: ithiniw-ak kâ-wîkihito-cik",
    },
    "HK0410": {
        "page_or_table": "Table 1, example (20), p.7",
        "note": "wâpaht-a is printed on p.7, not p.6",
        "evidence": "Harrigan et al. 2017, p.7: b. wâpaht-a 'See it (inanimate)!'",
    },
    "HK0494": {
        "note": ("printed as *cîmaninân, an ungrammatical form used to show that "
                 "the possessive prefix is required; split cîman-inân is printed"),
    },
}

UNSUPPORTED = {
    "HK0001": ("amiyici is a suffix listed in a chart column; the chart prints "
               "no boundary inside it, so ami|yici is not a printed split"),
    "HK0002": ("amâtwâwi is a suffix listed in a chart column; amâ|twâwi is not "
               "printed"),
    "HK0903": ("the printed surface is î-wâpamâyîkwâw, analysed "
               "î-wâpam-[âyîkw-wâw]; âyîkwwâw is a morphophonemic reconstruction "
               "and is not printed"),
}

UNVERIFIED = {
    "HK0329": "p.51 prints only otêmiwâwa for 3p; otêmiwâw is not printed",
    "HK0330": "p.51 prints only otêmiwâwa for 3p; otêmiwâwak is not printed",
    "HK0772": ("the only occurrence is a figure caption in the list of figures "
               "(p.12); the split nit|astotin is not printed on the cited page"),
}

RECONSTRUCTED = {
    "HK0035": "Table 2-3 morpheme rows are printed separately; the contiguous word is reconstructed",
    "HK0036": "Table 2-3 morpheme rows are printed separately; the contiguous word is reconstructed",
    "HK0037": "Table 2-3 morpheme rows are printed separately; the contiguous word is reconstructed",
}

DUPLICATE = {"HK0497"}

FIELDS = ["word", "split", "gloss", "word_class", "source_id", "page_or_table",
          "split_type", "dialect", "confidence", "orig_form", "lineage"]
V2_FIELDS = FIELDS + ["row_id", "audit_status", "audit_note",
                      "evidence_kind", "evidence_page", "cited_page_original",
                      "gloss_check"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if not V1.exists():
        shutil.copyfile(KEY, V1)
    rows = list(csv.DictReader(V1.open(encoding="utf-8", newline="")))
    for i, r in enumerate(rows, 1):
        r["row_id"] = f"HK{i:04d}"

    cite = {r["row_id"]: r for r in csv.DictReader(
        (AUDIT / "citation_checks.csv").open(encoding="utf-8"))}
    ev = {r["row_id"]: r for r in csv.DictReader(
        (AUDIT / "split_evidence.csv").open(encoding="utf-8"))}
    gloss = {r["row_id"]: r for r in csv.DictReader(
        (AUDIT / "gloss_checks.csv").open(encoding="utf-8"))}

    changes = []
    out = []
    for r in rows:
        rid = r["row_id"]
        old = dict(r)
        note = ""
        status = "verified_exact"

        if rid in NOT_CREE:
            status = "not_cree"
            note = f"English source token {NOT_CREE[rid][0]!r}; {NOT_CREE[rid][1]}"
        elif rid in UNSUPPORTED:
            status = "unsupported_split"
            note = UNSUPPORTED[rid]
        elif rid in UNVERIFIED:
            status = "unverified"
            note = UNVERIFIED[rid]
        elif rid in RECONSTRUCTED:
            status = "reconstructed_from_table"
            note = RECONSTRUCTED[rid]
        elif rid in DUPLICATE:
            status = "duplicate"
            note = "same word and split as HK0496 after correction"
        elif rid == "HK0494":
            status = "starred_ungrammatical"
            note = CORRECTIONS["HK0494"]["note"]
        elif rid in CORRECTIONS:
            status = "corrected"
            note = CORRECTIONS[rid].get("note", "")

        if rid in CORRECTIONS:
            for field in ("word", "split", "page_or_table"):
                if field in CORRECTIONS[rid] and CORRECTIONS[rid][field] != old[field]:
                    changes.append({
                        "row_id": rid, "field": field,
                        "old_value": old[field],
                        "new_value": CORRECTIONS[rid][field],
                        "reason": CORRECTIONS[rid].get("note", ""),
                        "evidence": CORRECTIONS[rid].get("evidence", ""),
                    })
                    r[field] = CORRECTIONS[rid][field]

        # automatic citation repair for rows whose form is printed elsewhere
        if (cite[rid]["on_cited_page"] == "no"
                and cite[rid]["first_page_with_form"]
                and rid not in NOT_CREE and rid not in UNSUPPORTED
                and rid not in UNVERIFIED and rid not in RECONSTRUCTED
                and rid not in CORRECTIONS):
            first = cite[rid]["cited_page"]
            found = cite[rid]["first_page_with_form"]
            if first and found and first != found:
                new_place = r["page_or_table"].replace(f"p.{first}", f"p.{found}", 1)
                changes.append({
                    "row_id": rid, "field": "page_or_table",
                    "old_value": old["page_or_table"], "new_value": new_place,
                    "reason": f"form is printed on p.{found}, not p.{first}",
                    "evidence": ev[rid]["evidence"] or f"p.{found} contains the form",
                })
                r["page_or_table"] = new_place
                if status == "verified_exact":
                    status = "citation_corrected"

        r["audit_status"] = status
        r["audit_note"] = note
        r["evidence_kind"] = ev[rid]["evidence_kind"]
        r["evidence_page"] = ev[rid]["evidence_page"]
        r["cited_page_original"] = cite[rid]["cited_page"]
        r["gloss_check"] = gloss[rid]["gloss_check"]
        out.append(r)

    with CHANGELOG.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["row_id", "field", "old_value",
                                           "new_value", "reason", "evidence"])
        w.writeheader()
        w.writerows(changes)
    with V2.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=V2_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)

    counts = {}
    for r in out:
        counts[r["audit_status"]] = counts.get(r["audit_status"], 0) + 1
    print("v1 sha256", sha(V1))
    print("rows", len(out), "changes", len(changes))
    print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
