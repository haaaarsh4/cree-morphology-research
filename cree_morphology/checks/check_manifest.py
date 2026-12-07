"""Verify the released artefacts against results/manifest.json.

Reports: mismatched hashes, listed files that are missing, and text artefacts on
disk that are not in the manifest (new files are allowed only when explicitly
reported, so a release cannot silently drift).

    python cree_morphology/checks/check_manifest.py
    python cree_morphology/checks/check_manifest.py --strict   # non-zero exit on unlisted files
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    manifest = json.loads((ROOT / "results/manifest.json").read_text())
    listed = manifest["files"]
    bad, missing = [], []
    for rel, meta in listed.items():
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["sha256"] or path.stat().st_size != meta["bytes"]:
            bad.append(rel)
    on_disk = set()
    for pattern in ("cree_morphology/**/*.py", "docs/*.md", "results/*.json", "results/*.jsonl",
                    "results/*.gz", "data/*.json*", "data/fst/*", "data/gold/*",
                    "data/derived/*", "tests/*.py", "scripts/**/*"):
        for p in ROOT.glob(pattern):
            if p.is_file():
                on_disk.add(str(p.relative_to(ROOT)))
    on_disk |= {p.name for p in [ROOT / "README.md"] if p.exists()}
    unlisted = sorted(on_disk - set(listed))
    print(json.dumps({"listed": len(listed), "missing": missing,
                      "hash_mismatch": bad, "unlisted": unlisted}, indent=2))
    ok = not missing and not bad and (not unlisted or not args.strict)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
