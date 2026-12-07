"""E15 -- allomorph-aware vocabulary selection (candidate clusters + measurement).

`morphvocab` takes the 600 most frequent FST morph *surfaces*.  Cree has heavy
allomorphy: the same morpheme appears as ``ni-``/``nit-``, ``o-``/``ot-``,
``-ihk``/``-ohk`` and so on.  Frequency-ranked surfaces therefore spend several
of the 600 slots on variants of one morpheme and drop other morphemes entirely.
This script tests whether spending the budget on *morph classes* instead raises
coverage and improves segmentation.

Cluster construction (explicitly a candidate set, not a linguistic claim):

1. Every morph in every verified training type gets a slot label from its
   position relative to the longest morph of the word (prefix / stem / suffix).
2. Two surfaces are joined when they share a slot label, differ by at most two
   edits, differ in length by at most two, and agree on the edge that the slot
   predicts (first character for prefixes and stems, last for suffixes).
3. Clusters are the connected components.  No frequency threshold beyond the
   minimum count used to enter the vocabulary.

The script reports cluster-size statistics and checks five alternations that are
documented in the Cree literature.  The vocabulary then takes variants
round-robin across clusters (most frequent class first), so a 600-piece budget
covers more distinct classes than a frequency-ranked list does.

Reported: intrinsic alignment on the unseen-form benchmark, morph coverage,
fertility, and -- if the intrinsic result is not worse -- three trained seeds on
the same benchmark used everywhere else.

    python cree_morphology/tokenization/allomorph_vocab.py
    python cree_morphology/tokenization/allomorph_vocab.py --train --steps 4000
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cree_morphology.tokenization.build_morph_vocab import as_merges, score, strip  # noqa: E402
from cree_morphology.common.fst_index import CHARS, RESULTS  # noqa: E402

N_PIECES = 600


def load_gold() -> list[dict]:
    rows = []
    with gzip.open(RESULTS / "train_type_gold.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def edit_distance(a: str, b: str, cap: int = 3) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        best = cur[0]
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            best = min(best, cur[j])
        if best > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def complete_linkage(members: list[str], count: collections.Counter) -> list[list[str]]:
    """Greedy complete-linkage clusters: a member must be within 2 edits of every
    member already in the cluster.  Unlike transitive closure this cannot chain
    unrelated words together through a shared prefix."""
    groups: list[list[str]] = []
    for m in sorted(members, key=lambda x: -count[x]):
        placed = False
        for g in groups:
            head = g[0]
            if abs(len(m) - len(head)) > 2:
                continue
            if head[-1] != m[-1]:
                continue
            if all(edit_distance(m, other, 2) <= 2 for other in g):
                g.append(m)
                placed = True
                break
        if not placed:
            groups.append([m])
    return groups


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_clusters(rows: list[dict]) -> tuple[dict[str, str], dict[str, int], dict,
                                                dict[str, str]]:
    slot_of: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    count = collections.Counter()
    for r in rows:
        morphs = [m for m in r["segmented"].split("|") if m]
        if not morphs:
            continue
        stem = max(range(len(morphs)), key=lambda i: (len(morphs[i]), -i))
        for i, m in enumerate(morphs):
            slot = "pre" if i < stem else "stem" if i == stem else "post"
            slot_of[m][slot] += 1
            count[m] += r.get("count") or 1

    def slot(m: str) -> str:
        return slot_of[m].most_common(1)[0][0]

    by_slot: dict[str, list[str]] = collections.defaultdict(list)
    for m in count:
        if len(m) > 1 and count[m] >= 2:
            by_slot[slot(m)].append(m)

    uf = UnionFind()
    pair_checks = 0
    for s, members in by_slot.items():
        members.sort()
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if abs(len(a) - len(b)) > 2:
                    continue
                if s == "post" and a[-1] != b[-1]:
                    continue
                if s != "post" and a[0] != b[0]:
                    continue
                pair_checks += 1
                if edit_distance(a, b, 2) <= 2:
                    uf.union(a, b)

    clusters: dict[str, list[str]] = collections.defaultdict(list)
    for m in count:
        if m in uf.parent:
            clusters[uf.find(m)].append(m)
    root_of = {}
    for root, members in clusters.items():
        for m in members:
            root_of[m] = root

    known = [("ni", "nit"), ("ki", "kit"), ("o", "ot"), ("ihk", "ohk"),
             ("is", "sis")]

    # Complete-linkage sensitivity: no chaining, so clusters cannot swallow an
    # entire initial-letter family.
    root_of_complete: dict[str, str] = {}
    complete_groups: list[list[str]] = []
    for _slot, members in by_slot.items():
        for g in complete_linkage(members, count):
            complete_groups.append(g)
            for m in g:
                root_of_complete[m] = g[0]
    complete_stats = {
        "surfaces_in_clusters": len(root_of_complete),
        "clusters": len(complete_groups),
        "cluster_size_distribution": dict(sorted(collections.Counter(
            len(g) for g in complete_groups).items())),
        "largest_clusters": [
            {"members": sorted(g, key=lambda m: -count[m])[:12],
             "count": sum(count[m] for m in g)}
            for g in sorted(complete_groups, key=lambda g: -sum(count[m] for m in g))[:10]
        ],
        "literature_alternation_checks": [
            {"pair": f"{a}/{b}",
             "same_cluster": (a in root_of_complete and b in root_of_complete
                              and root_of_complete[a] == root_of_complete[b])}
            for a, b in known
        ],
    }

    total = sum(count[m] for m in count if len(m) > 1)
    covered = sum(count[m] for m in root_of)
    checks = []
    for a, b in known:
        same = a in root_of and b in root_of and root_of[a] == root_of[b]
        checks.append({"pair": f"{a}/{b}", "same_cluster": same,
                       "counts": [count.get(a, 0), count.get(b, 0)]})
    stats = {
        "morph_surfaces": len(count),
        "surfaces_in_clusters": len(root_of),
        "clusters": len({root_of[m] for m in root_of}),
        "pair_checks": pair_checks,
        "token_share_in_clusters": round(covered / max(1, total), 4),
        "cluster_size_distribution": dict(sorted(collections.Counter(
            collections.Counter(root_of.values()).values()).items())),
        "largest_clusters": [
            {"members": sorted(members, key=lambda m: -count[m])[:12],
             "count": sum(count[m] for m in members)}
            for members in sorted(clusters.values(), key=lambda ms: -sum(count[m] for m in ms))[:10]
        ],
        "literature_alternation_checks": checks,
        "note": "Candidate clusters from surface edit distance and slot position. "
                "A shared cluster is evidence of allomorphy, not proof of it. "
                "Single linkage chains; see complete_linkage for the control.",
        "complete_linkage": complete_stats,
    }
    return root_of, count, stats, root_of_complete


def vocab_from_clusters(root_of: dict[str, str], count: collections.Counter,
                        n: int) -> list[str]:
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for m, root in root_of.items():
        groups[root].append(m)
    for root in groups:
        groups[root].sort(key=lambda m: -count[m])
    order = sorted(groups, key=lambda r: -sum(count[m] for m in groups[r]))
    vocab, round_i = [], 0
    while len(vocab) < n:
        added = False
        for root in order:
            if round_i < len(groups[root]):
                vocab.append(groups[root][round_i])
                added = True
                if len(vocab) >= n:
                    break
        if not added:
            break
        round_i += 1
    return list(dict.fromkeys(vocab))


def evaluate_vocab(vocab: list[str]) -> dict:
    bench = [json.loads(l) for l in
             (RESULTS / "unseen_form_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    gold = {b["word"]: {"segmented": b["segmented"]} for b in bench}
    pieces = set(vocab) | set(CHARS)
    result = strip(score([(b["word"], 1) for b in bench], gold, pieces))
    morphs = [m for b in bench for m in b["segmented"].split("|") if m]
    result["morph_coverage"] = round(
        sum(m in pieces or len(m) == 1 for m in morphs) / max(1, len(morphs)), 3)
    result["distinct_morphs"] = len(set(morphs))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    args = ap.parse_args()

    rows = load_gold()
    root_of, count, stats, root_of_complete = build_clusters(rows)
    vocab = vocab_from_clusters(root_of, count, N_PIECES)
    stats["vocab_size"] = len(vocab)
    stats["distinct_clusters_in_vocab"] = len({root_of[m] for m in vocab if m in root_of})
    stats["benchmark"] = evaluate_vocab(vocab)

    vocab_complete = vocab_from_clusters(root_of_complete, count, N_PIECES)
    stats["complete_linkage"]["vocab_size"] = len(vocab_complete)
    stats["complete_linkage"]["benchmark"] = evaluate_vocab(vocab_complete)

    plain = [m["morph"] for m in
             json.loads((RESULTS / "train_morph_counts.json").read_text())
             if len(m["morph"]) > 1 and m["morph"].strip()][:N_PIECES]
    stats["plain_morphvocab_benchmark"] = evaluate_vocab(plain)
    stats["delta_f1"] = round(stats["benchmark"]["f1"] - stats["plain_morphvocab_benchmark"]["f1"], 3)
    stats["delta_coverage"] = round(stats["benchmark"]["morph_coverage"]
                                    - stats["plain_morphvocab_benchmark"]["morph_coverage"], 3)
    stats["complete_linkage"]["delta_f1"] = round(
        stats["complete_linkage"]["benchmark"]["f1"]
        - stats["plain_morphvocab_benchmark"]["f1"], 3)
    stats["complete_linkage"]["delta_coverage"] = round(
        stats["complete_linkage"]["benchmark"]["morph_coverage"]
        - stats["plain_morphvocab_benchmark"]["morph_coverage"], 3)

    (RESULTS / "merges_morphvocab_allo.json").write_text(json.dumps({
        "merges": as_merges(vocab), "requested": N_PIECES, "realised": len(vocab),
        "source": "allomorph-cluster round-robin selection of FST morph surfaces",
    }))
    (RESULTS / "allomorph_clusters.json").write_text(json.dumps(stats, indent=2,
                                                                ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if args.train and stats["delta_f1"] >= -0.005 and stats["delta_coverage"] >= -0.005:
        import torch

        import cree_morphology.tokenization.vocab_budget as VB

        torch.set_num_threads(min(32, torch.get_num_threads()))
        for seed in (0, 1, 2):
            VB.train("morphvocab_allo", seed, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
