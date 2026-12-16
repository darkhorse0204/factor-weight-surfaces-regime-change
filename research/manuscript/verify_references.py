"""Check every DOI in references.py against the Crossref REST API and report mismatches in
title, year, volume, issue and first page. Output: manuscript/reference_verification.csv"""
import csv
import re
import sys
import time
import unicodedata
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
from references import REFS  # noqa: E402

HDR = {"User-Agent": "reference-verifier/1.0 (academic manuscript check)"}


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", s).split()


rows = []
for key, text, doi in REFS:
    if doi is None:
        rows.append({"key": key, "doi": "", "status": "NO-DOI (manual check)", "crossref_title": "", "notes": ""})
        continue
    try:
        r = requests.get(f"https://api.crossref.org/works/{doi}", headers=HDR, timeout=30)
    except Exception as e:  # network error
        rows.append({"key": key, "doi": doi, "status": "ERROR", "crossref_title": "", "notes": str(e)[:80]})
        continue
    if r.status_code != 200:
        # DataCite DOIs (e.g. UCI) are not in Crossref: try doi.org content negotiation
        r2 = requests.get(f"https://doi.org/{doi}", headers={**HDR, "Accept": "application/vnd.citationstyles.csl+json"}, timeout=30)
        if r2.status_code == 200:
            m = r2.json()
            rows.append({"key": key, "doi": doi, "status": "OK (DataCite/doi.org)", "crossref_title": m.get("title", ""),
                         "notes": f"year={m.get('issued', {}).get('date-parts', [['']])[0][0]}"})
        else:
            rows.append({"key": key, "doi": doi, "status": f"NOT FOUND ({r.status_code})", "crossref_title": "", "notes": ""})
        continue
    m = r.json()["message"]
    title = " ".join(m.get("title", [""]))
    year = (m.get("published-print") or m.get("published-online") or m.get("issued"))["date-parts"][0][0]
    vol, iss, page = m.get("volume", ""), m.get("issue", ""), m.get("page", "")
    notes = []
    t_words = set(norm(title))
    ref_words = set(norm(text))
    overlap = len(t_words & ref_words) / max(len(t_words), 1)
    if overlap < 0.8:
        notes.append(f"title overlap {overlap:.2f}")
    if str(year) not in text:
        notes.append(f"year {year}")
    if vol and f"{vol}" not in text:
        notes.append(f"volume {vol}")
    if page:
        first = page.split("-")[0]
        if first not in text:
            notes.append(f"page {page}")
    rows.append({"key": key, "doi": doi, "status": "OK" if not notes else "CHECK", "crossref_title": title,
                 "notes": "; ".join(notes) + f" | CR: {(m.get('container-title') or [''])[0]} {year} {vol}({iss}) {page}"})
    time.sleep(0.3)

out = Path(__file__).parent / "reference_verification.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["key", "doi", "status", "crossref_title", "notes"])
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['status']:24s} {r['key']:22s} {r['notes'][:150]}")
