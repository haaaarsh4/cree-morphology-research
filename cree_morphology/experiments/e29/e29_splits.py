#!/usr/bin/env python
"""E29 held-out splits, built from the human key and nothing else.

Two splits answer Question B, and both are constructed only from the human
sheet's printed splits.  No FST, dictionary, segmentation model or trained
tokenizer is consulted, so neither split can smuggle in the thing the study
claims to avoid.

A *component* is the stem (every chunk but the last) or the ending (the last
chunk).  A *combination* is the pair (stem, ending), i.e. one analysed word.

  recomb   held-out combinations whose stem is attested in training with some
           other ending and whose ending is attested with some other stem, but
           which never co-occur in training.  Question B's core test set.
  stemhold stems absent from training entirely, with every one of their endings
           still attested elsewhere.  The harder control: no stem familiarity.

Both builders are deterministic: they order candidates by (ending, stem) and
take every `every`-th one, so the split can be re-derived and audited by hand.

    from cree_morphology.experiments.e29.e29_splits import load_key, pair_rows, build_recomb, build_stemhold

`load_key` returns the Plains Cree rows only (469 rows); the other dialects are
counted in `docs/E29_DATA_AUDIT.md` and never pooled with Plains.
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
KEY = ROOT / "data" / "human_key" / "cree_splits_v1.csv"


def load_key(path: Path = KEY, dialect: str | None = "Plains Cree") -> list[dict]:
    """Rows of the human key, restricted to one dialect by default.

    The key mixes three dialects (Plains 469 rows, Woods 432, Swampy 2).  The
    E29 design, the dev/test split and every audit number are defined on Plains
    Cree only, so pooling is never allowed to leak in through a default: the
    filter is explicit here and every builder takes the filtered rows.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if dialect is None:
        return rows
    return [r for r in rows if r.get("dialect") == dialect]


def split_parts(split: str) -> tuple[str, str] | None:
    """Split into stem and ending; the ending is the final chunk.

    Keeping the whole pre-final string as the stem keeps a possessive prefix
    (ni-, ki-, o-) inside the stem instead of making it a stem of its own.
    """
    if not split or "|" not in split:
        return None
    chunks = split.split("|")
    if len(chunks) < 2 or any(not c for c in chunks):
        return None
    return "".join(chunks[:-1]), chunks[-1]


def pair_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        parts = split_parts(r["split"])
        if parts is None:
            continue
        out.append({"word": r["word"].strip().lower(), "stem": parts[0],
                    "ending": parts[1], "n_chunks": r["split"].count("|") + 1,
                    "source_id": r["source_id"], "split_type": r["split_type"]})
    return out


def _combo(p: dict) -> tuple[str, str]:
    return (p["stem"], p["ending"])


def build_recomb(pairs: list[dict], every: int = 3) -> dict:
    endings_per_stem = collections.Counter(p["stem"] for p in pairs)
    stems_per_ending = collections.Counter(p["ending"] for p in pairs)
    candidates = [p for p in pairs
                  if endings_per_stem[p["stem"]] >= 2
                  and stems_per_ending[p["ending"]] >= 2]
    ordered = sorted(candidates, key=lambda p: (p["ending"], p["stem"]))
    test, seen = [], set()
    for i, p in enumerate(ordered):
        if i % every:
            continue
        if _combo(p) in seen:
            continue
        seen.add(_combo(p))
        test.append(p)
    held = {_combo(p) for p in test}
    train = [p for p in pairs if _combo(p) not in held]
    train_stems = {p["stem"] for p in train}
    train_endings = {p["ending"] for p in train}
    usable = [p for p in test if p["stem"] in train_stems and p["ending"] in train_endings]
    return {"test": usable, "train": train, "held": held,
            "train_stems": train_stems, "train_endings": train_endings,
            "candidates": len(candidates), "held_out": len(test),
            "dropped_unusable": len(test) - len(usable)}


def build_stemhold(pairs: list[dict], every: int = 3) -> dict:
    per_stem = collections.Counter(p["stem"] for p in pairs)
    multi = sorted({p["stem"] for p in pairs if per_stem[p["stem"]] >= 2})
    held_stems = set(multi[::every])
    test = [p for p in pairs if p["stem"] in held_stems]
    train = [p for p in pairs if p["stem"] not in held_stems]
    train_endings = {p["ending"] for p in train}
    usable = [p for p in test if p["ending"] in train_endings]
    return {"test": usable, "train": train, "held_stems": held_stems,
            "train_stems": {p["stem"] for p in train},
            "train_endings": train_endings,
            "dropped_unusable": len(test) - len(usable)}


def check_recomb(res: dict) -> None:
    """Assert the properties Question B needs.  Raises AssertionError."""
    assert res["test"], "recomb test set is empty"
    train_combos = {_combo(p) for p in res["train"]}
    for p in res["test"]:
        assert _combo(p) not in train_combos, f"combination in training: {_combo(p)}"
        assert p["stem"] in res["train_stems"], f"stem unseen: {p['stem']}"
        assert p["ending"] in res["train_endings"], f"ending unseen: {p['ending']}"


def check_stemhold(res: dict) -> None:
    """Assert no held-out stem survives in training.  Raises AssertionError."""
    assert res["test"], "stemhold test set is empty"
    for p in res["test"]:
        assert p["stem"] not in res["train_stems"], f"held-out stem in training: {p['stem']}"
        assert p["ending"] in res["train_endings"], f"ending unseen: {p['ending']}"
