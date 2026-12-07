"""Web dictionary check for the audit's uncertain forms.

Queries the Online Cree Dictionary (creedictionary.com) for every row flagged
unsupported / unverified / not_cree / starred, and for every Plains form that
itwêwina returned no result for.  This dictionary is not the GiellaLT
transducer, so a hit is independent lexical evidence that the string is a known
Cree form; it says nothing about where the morpheme boundary falls.

    python cree_morphology/checks/check_web_uncertain.py
"""
from __future__ import annotations

import csv
import html
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "human_key"
OUT = DATA / "audit" / "web_check.json"
URL = "https://www.creedictionary.com/search/?q="
FLAG = {"unsupported_split", "unverified", "not_cree", "starred_ungrammatical"}


def fetch(word: str) -> dict:
    url = URL + urllib.parse.quote(word)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (audit)"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            raw = r.read().decode("utf-8", "replace")
    except Exception as exc:  # network errors are recorded, not raised
        return {"word": word, "url": url, "status": "error", "detail": str(exc)}
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S)
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", body)))
    no = re.search(r"No results\.", text, re.I)
    return {"word": word, "url": url,
            "status": "no_results" if no else "results",
            "detail": text[:400]}


def main() -> int:
    rows = list(csv.DictReader((DATA / "cree_splits_v2.csv").open(encoding="utf-8")))
    words = {r["word"] for r in rows if r["audit_status"] in FLAG}
    itw = DATA / "audit" / "itwewina_check.json"
    if itw.exists():
        words |= {d["word"] for d in json.loads(itw.read_text(encoding="utf-8"))
                  if d["status"] == "no_results"}
    words = sorted(words)

    def work(w):
        time.sleep(0.1)
        return fetch(w)

    with ThreadPoolExecutor(max_workers=4) as ex:
        out = list(ex.map(work, words))
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    counts = {}
    for d in out:
        counts[d["status"]] = counts.get(d["status"], 0) + 1
    print(json.dumps({"forms": len(out), "status": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
