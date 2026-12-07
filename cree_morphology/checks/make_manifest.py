"""Write SHA-256 hashes of every text artifact, so a rerun can be checked.

Covers the README and release files, all code and tests, the data files, the FST
binaries, the released gold dataset, the derived corpora, all documents, the
drivers and every result file except the manifest itself. Binary model checkpoints
are excluded: they are large, and their reproducibility is stated in the report
rather than hashed.

    python cree_morphology/checks/make_manifest.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def files() -> list[Path]:
    out = [ROOT / name for name in
           ("README.md", "LICENSE", "LICENSE-DATA.md", "CITATION.cff",
            "requirements.txt", "Makefile", ".gitignore")]
    out += sorted((ROOT / "cree_morphology").rglob("*.py"))
    out += sorted((ROOT / "tests").glob("*.py"))
    out += sorted(p for p in (ROOT / "scripts").rglob("*") if p.is_file())
    out += sorted((ROOT / "data").glob("*.json*"))
    out += sorted((ROOT / "data" / "fst").glob("*"))
    out += sorted((ROOT / "data" / "gold").glob("*"))
    out += sorted((ROOT / "data" / "human_key").glob("*.csv"))
    out += sorted((ROOT / "data" / "human_key").glob("SOURCES.md"))
    out += sorted((ROOT / "data" / "human_key" / "text").glob("*_checked.tsv"))
    out += sorted((ROOT / "data" / "derived").glob("*.jsonl"))
    out += sorted((ROOT / "docs").glob("*.md"))
    # Paper text artefacts are hashed; the generated figures are not, because
    # matplotlib stamps a creation time into every PDF, so the bytes are not stable.
    out += sorted((ROOT / "paper").glob("*.md")) + sorted((ROOT / "paper").glob("*.tex"))
    out += sorted(p for p in (ROOT / "results").iterdir()
                  if p.suffix in {".json", ".jsonl", ".gz"})
    return [p for p in out if p.is_file() and p.name != "manifest.json"]


def main() -> int:
    entries = {}
    for path in files():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries[str(path.relative_to(ROOT))] = {"sha256": digest,
                                                "bytes": path.stat().st_size}
    payload = {"root": ".", "files": entries,
               "count": len(entries),
               "note": "hash every text artifact; model checkpoints (*.pt) excluded"}
    (ROOT / "results" / "manifest.json").write_text(json.dumps(payload, indent=2))
    print(f"hashed {len(entries)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
