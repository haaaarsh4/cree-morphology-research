"""Compute the audit report numbers from the audit CSVs and v1/v2.

    python cree_morphology/analysis/audit_stats.py

Outputs results/human_key_audit.json and prints the sections the report needs.
"""
from __future__ import annotations

import collections
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "human_key"
AUDIT = DATA / "audit"
V1 = DATA / "cree_splits_v1.csv"
V2 = DATA / "cree_splits_v2.csv"
RESULTS = ROOT / "results"

FOLD = str.maketrans({"ā": "â", "ē": "ê", "ī": "î", "ō": "ô", "ū": "û"})
DOC_SOURCES = {
    "OKIMASIS_TEXT": "okimasis_textbook",
    "OKIMASIS_WORKBOOK": "okimasis_workbook",
    "HARRIGAN2017": "harrigan_springer",
    "SCHMIRLER2020": "schmirler2020_pac48",
    "ARPPE2019": "arppe2019_pac49",
    "SNOEK2014": "snoek2014",
    "DACANAY2024": "dacanay_thesis",
}
PAGE = re.compile(r"^\f=== page (\d+) ===$")


def norm(s: str) -> str:
    return s.translate(FOLD).lower()


class Doc:
    def __init__(self, path: Path):
        self.pages, page, buf = [], 0, []
        for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
            m = PAGE.match(line)
            if m:
                if buf:
                    self.pages.append((page, buf))
                page, buf = int(m.group(1)), []
            else:
                buf.append(line)
        if buf:
            self.pages.append((page, buf))
        self.by = {p: " ".join(b) for p, b in self.pages}
        self.lines = [(p, ln) for p, b in self.pages for ln in b]


def boundaries(split: str) -> set[int]:
    out, n = set(), 0
    for p in split.split("|")[:-1]:
        n += len(p)
        out.add(n)
    return out


def read(path):
    return list(csv.DictReader(path.open(encoding="utf-8", newline="")))


def gloss_check(rows, docs, cite):
    flagged = []
    for r in rows:
        gloss = r["gloss"].strip()
        if not gloss:
            continue
        src = r["source_id"].split(";")[0]
        if src not in docs:
            continue
        pg = int(cite[r["row_id"]]["first_page_with_form"] or 0)
        if not pg:
            continue
        page = re.sub(r"[^a-zâêîôû ]", " ", norm(docs[src].by.get(pg, "")))
        words = [w for w in re.findall(r"[a-z]{4,}", gloss.lower())
                 if w not in {"with", "from", "that", "this", "their", "them",
                              "they", "your", "him", "her", "his", "she"}]
        if not words:
            continue
        hit = sum(1 for w in words if w[:5] in page)
        if hit / len(words) < 0.5:
            flagged.append({"row_id": r["row_id"], "word": r["word"],
                            "gloss": gloss, "page": pg,
                            "hit": f"{hit}/{len(words)}",
                            "source": r["source_id"]})
    return flagged


def main() -> int:
    v1 = read(V1)
    v2 = {r["row_id"]: r for r in read(V2)}

    roster = read(AUDIT / "roster.csv")
    roster.sort(key=lambda r: (r["source_id"], r["dialect"], r["word"], r["split"]))
    with (AUDIT / "roster_by_source.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(roster[0]))
        w.writeheader()
        w.writerows(roster)
    cite = {r["row_id"]: r for r in read(AUDIT / "citation_checks.csv")}
    ev = {r["row_id"]: r for r in read(AUDIT / "split_evidence.csv")}
    for i, r in enumerate(v1, 1):
        r["row_id"] = f"HK{i:04d}"
    docs = {k: Doc(DATA / "text" / f"{v}.txt") for k, v in DOC_SOURCES.items()}

    changes = collections.Counter()
    pairs = collections.Counter()
    for r in v1:
        o, w = r["orig_form"], r["word"]
        if o != w:
            pairs[(o, w)] += 1
            for a, b in zip(o, norm(o)):
                if a != b:
                    changes[f"{a}->{b}"] += 1
    norm_table = {
        "rows_with_orig_form_change": sum(pairs.values()),
        "distinct_pairs": len(pairs),
        "char_map": dict(changes.most_common()),
        "examples": [{"orig": o, "key": w} for (o, w) in list(pairs)[:12]],
    }

    # Oxford's chapter quotes Swampy Cree examples (Russell & Reinholtz); its
    # TSV carries the dialect, so those rows are not Plains by construction.
    oxford_dialect = {}
    tsv = DATA / "text" / "oxford_checked.tsv"
    if tsv.exists():
        for line in tsv.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) >= 4:
                oxford_dialect[f[1]] = f[3].strip()
    dialect_bad = []
    for r in v1:
        src = r["source_id"].split(";")[0]
        if src == "DACANAY2024":
            expect = "Woods Cree"
        elif src == "OXFORD2019":
            expect = oxford_dialect.get(r["orig_form"], r["dialect"])
        else:
            expect = "Plains Cree"
        if r["dialect"] != expect:
            dialect_bad.append({"row_id": r["row_id"], "word": r["word"],
                                "dialect": r["dialect"], "expected": expect,
                                "source": src})

    groups = collections.defaultdict(list)
    for r in v1:
        groups[(r["word"], r["dialect"])].append(r)
    conflicts = []
    for (word, dialect), rs in groups.items():
        splits = {x["split"] for x in rs}
        if len(splits) < 2:
            continue
        srcs = {x["source_id"].split(";")[0] for x in rs}
        bs = [boundaries(s) for s in splits]
        subset = any(a < b or b < a for i, a in enumerate(bs) for b in bs[i + 1:])
        if any(ev[x["row_id"]]["evidence_kind"] in ("none",) for x in rs):
            kind = "transcription_error_or_unsupported"
        elif len(srcs) == 1:
            kind = "convention_within_source"
        elif subset:
            kind = "convention_granularity"
        else:
            kind = "real_conflict"
        conflicts.append({
            "word": word, "dialect": dialect, "kind": kind,
            "splits": [{"split": x["split"], "source": x["source_id"],
                        "page": x["page_or_table"],
                        "evidence": ev[x["row_id"]]["evidence_kind"]} for x in rs],
        })
    conflict_counts = collections.Counter(c["kind"] for c in conflicts)

    # Affix spelling: same affix, different length marks, same word set
    variants_by_base = collections.defaultdict(set)
    words_by_surface = collections.defaultdict(set)
    for r in v2.values():
        parts = r["split"].split("|")
        for side, a in (("S", parts[-1]), ("P", parts[0])):
            base = a.translate(str.maketrans("âêîôûāēīōū", "aeiouaeiou"))
            variants_by_base[(side, base)].add(a)
            words_by_surface[(side, a)].add(r["word"])
    affix_flags = []
    for (side, base), variants in variants_by_base.items():
        if len(variants) < 2:
            continue
        # only a genuine inconsistency when the same word uses both spellings
        for a in sorted(variants):
            for b in sorted(variants):
                if a < b:
                    shared = words_by_surface[(side, a)] & words_by_surface[(side, b)]
                    if shared:
                        affix_flags.append({"side": side, "variants": [a, b],
                                            "shared_words": sorted(shared)[:5]})

    # Shared stems split inconsistently
    # If word B is word A plus material, the boundary pattern inside A's span
    # should be the same in both.  maskisin|a vs maskis|in is the model case.
    by_word = collections.defaultdict(list)
    for r in v2.values():
        by_word[r["word"]].append(r)
    stem_flags = []
    words_sorted = sorted(by_word)
    for i, a in enumerate(words_sorted):
        for b in words_sorted[i + 1:]:
            if not b.startswith(a):
                continue
            for ra in by_word[a]:
                for rb in by_word[b]:
                    if ra["dialect"] != rb["dialect"]:
                        continue
                    ba = {x for x in boundaries(ra["split"]) if 0 < x < len(a)}
                    bb = {x for x in boundaries(rb["split"]) if 0 < x < len(a)}
                    if ba != bb:
                        stem_flags.append({"short": a, "long": b,
                                           "short_split": ra["split"],
                                           "long_split": rb["split"],
                                           "dialect": ra["dialect"]})
    stem_flags = [dict(t) for t in {tuple(sorted(d.items())) for d in stem_flags}]

    affix_top = {
        "suffix": collections.Counter(
            r["split"].split("|")[-1] for r in v2.values()).most_common(12),
        "prefix": collections.Counter(
            r["split"].split("|")[0] for r in v2.values()).most_common(12),
    }

    # Cross-dialect / cross-source spelling variants (class i)
    def loose(w: str) -> str:
        # Woods th ~ Plains y, and ê/î are the same long vowel in the two
        # dialects; everything else, including length, is kept.
        return w.replace("th", "y").replace("î", "ê").replace("ī", "ē")

    spelling_groups = collections.defaultdict(set)
    for r in v2.values():
        spelling_groups[loose(r["word"])].add(r["word"])
    spelling_variants = []
    for base, ws in spelling_groups.items():
        if len(ws) < 2:
            continue
        detail = []
        for w in sorted(ws):
            rs = [r for r in v2.values() if r["word"] == w]
            detail.append({"word": w, "dialect": rs[0]["dialect"],
                           "splits": sorted({r["split"] for r in rs}),
                           "sources": sorted({r["source_id"] for r in rs})})
        spelling_variants.append({"loose": base, "forms": detail})

    inv = collections.defaultdict(set)
    for r in v2.values():
        parts = r["split"].split("|")
        inv[("suffix", parts[-1])].add(r["word"])
        inv[("prefix", parts[0])].add(r["word"])
    with (AUDIT / "affixes.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["side", "affix", "count", "words"])
        for (side, affix), words in sorted(inv.items(), key=lambda x: -len(x[1])):
            w.writerow([side, affix, len(words), " ".join(sorted(words))])

    gloss_flags = gloss_check(v1, docs, cite)

    by_source = collections.defaultdict(collections.Counter)
    by_type = collections.defaultdict(collections.Counter)
    for r in v1:
        st = v2[r["row_id"]]["audit_status"]
        src = r["source_id"].split(";")[0]
        by_source[src][st] += 1
        by_type[r["split_type"]][st] += 1
    content_bad = {"corrected", "not_cree", "unsupported_split", "unverified",
                   "reconstructed_from_table", "starred_ungrammatical", "duplicate"}
    rates = {}
    for src, c in by_source.items():
        n = sum(c.values())
        bad = sum(c[k] for k in content_bad)
        rates[src] = {"rows": n, "content_errors": bad,
                      "citation_only": c["citation_corrected"],
                      "verified": c["verified_exact"],
                      "content_error_rate": round(bad / n, 4),
                      "any_change_rate": round((bad + c["citation_corrected"]) / n, 4)}
    type_rates = {}
    for t, c in by_type.items():
        n = sum(c.values())
        bad = sum(c[k] for k in content_bad)
        type_rates[t] = {"rows": n, "content_errors": bad,
                         "content_error_rate": round(bad / n, 4)}

    # Second pass: 100 rows, seed 11, excluding rows already changed
    changed = {r["row_id"] for r in read(DATA / "AUDIT_CHANGELOG.csv")}
    pool = sorted(r["row_id"] for r in v1 if r["row_id"] not in changed)
    sample = random.Random(11).sample(pool, min(100, len(pool)))
    idx = {r["row_id"]: r for r in v1}
    second = []
    for rid in sample:
        r = idx[rid]
        src = r["source_id"].split(";")[0]
        pg = int(cite[rid]["first_page_with_form"] or 0)
        status, snippet = "no_page", ""
        if rid.startswith("HK") and src in docs and pg:
            txt = docs[src].by.get(pg, "")
            parts = r["split"].split("|")
            pat = r"-\s*".join(re.escape(p) for p in parts)
            m = re.search(r"(?<![a-zâêîôû])" + pat + r"(?![a-zâêîôû])", norm(txt))
            if m:
                status, snippet = "pass_hyphen", m.group(0)
            else:
                last = parts[-1]
                m = re.search(r"_{2,}\s*" + re.escape(last), norm(txt))
                if m:
                    status, snippet = "pass_slot", m.group(0)
        second.append({"row_id": rid, "word": r["word"], "split": r["split"],
                       "source": src, "page": pg, "status": status,
                       "snippet": snippet})
    second_counts = collections.Counter(x["status"] for x in second)

    payload = {
        "rows": len(v1),
        "v1_sha256": __import__("hashlib").sha256(V1.read_bytes()).hexdigest(),
        "status": dict(collections.Counter(r["audit_status"] for r in v2.values())),
        "evidence": dict(collections.Counter(r["evidence_kind"] for r in v2.values())),
        "normalisation": norm_table,
        "dialect_mismatches": dialect_bad,
        "conflicts": conflict_counts,
        "conflict_rows": conflicts,
        "affix_flags": affix_flags,
        "affix_top": affix_top,
        "stem_flags": stem_flags,
        "spelling_variants": spelling_variants,
        "gloss_flags": gloss_flags,
        "gloss_check_counts": dict(collections.Counter(
            r["gloss_check"] for r in v2.values())),
        "gloss_flag_rate": round(len(gloss_flags) / max(1, sum(
            1 for r in v1 if r["gloss"].strip())), 4),
        "by_source": rates,
        "by_split_type": type_rates,
        "second_pass": {"seed": 11, "n": len(second), "counts": dict(second_counts),
                        "rows": second},
    }
    (RESULTS / "human_key_audit.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("status", "evidence", "normalisation", "dialect_mismatches",
                       "conflicts", "affix_flags", "by_source", "by_split_type",
                       "second_pass")}, indent=2, ensure_ascii=False)[:6000])
    print("gloss flags", len(gloss_flags))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
