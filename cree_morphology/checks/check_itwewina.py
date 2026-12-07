"""Dictionary consistency check for the Plains Cree rows of the human key.

itwêwina is the ALTLab dictionary built on the GiellaLT transducer, so it is
FST-lineage.  This script only records whether a form is listed there; it is a
consistency check, never independent evidence for a split.

    python cree_morphology/checks/check_itwewina.py [--limit N]

Writes data/human_key/audit/itwewina_check.json (cached; reruns reuse hits).
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY = ROOT / "data" / "human_key" / "cree_splits.csv"
OUT = ROOT / "data" / "human_key" / "audit" / "itwewina_check.json"
URL = "https://itwewina.altlab.app/search?q="

POS = r"(Naming word|Action word|Modifier|Particle|Number|Adverb|Verb|Noun|Pronoun)"


def fetch(word: str) -> dict:
    url = URL + urllib.parse.quote(word)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (audit)"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"word": word, "url": url, "status": "error", "detail": str(exc)}
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    text = re.sub(r"\s+", " ", text)
    head = re.search(rf"\b{re.escape(word)}\b\s+{POS}", text)
    no_results = re.search(r"(no results|0 results|Nothing found)", text, re.I)
    return {"word": word, "url": url,
            "status": ("headword" if head else
                       "no_results" if no_results else "mention"),
            "detail": text[:300]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = list(csv.DictReader(KEY.open(encoding="utf-8")))
    words = sorted({r["word"] for r in rows if r["dialect"] == "Plains Cree"})
    if args.limit:
        words = words[:args.limit]
    cache = {}
    if OUT.exists():
        cache = {d["word"]: d for d in json.loads(OUT.read_text(encoding="utf-8"))}
    todo = [w for w in words if w not in cache]

    def work(w):
        time.sleep(0.05)
        return fetch(w)

    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(work, todo):
            cache[res["word"]] = res
    out = [cache[w] for w in words]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    counts = {}
    for d in out:
        counts[d["status"]] = counts.get(d["status"], 0) + 1
    print(json.dumps({"words": len(out), "status": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
