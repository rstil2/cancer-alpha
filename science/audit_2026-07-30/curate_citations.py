#!/usr/bin/env python3
"""Quarantine false-positive DOI matches and attach live-confirmed DOIs.

Does not invent metadata — only records DOIs confirmed via doi.org in this session
or explicitly rejected after inspection.
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parent / "claims" / "citation_verification_strict.json"
OUT = Path(__file__).resolve().parent / "claims" / "citation_verification_curated.json"
MD = Path(__file__).resolve().parent / "claims" / "CITATION_CURATED.md"

# index -> (doi, note) confirmed live this session
CONFIRMED = {
    1: ("10.48550/arXiv.2001.08361", "arXiv DOI for Kaplan et al. scaling laws"),
    2: ("10.1038/s41586-021-03819-2", "AlphaFold Nature 2021"),
    5: ("10.1038/s41591-018-0300-7", "Topol Nat Med 2019"),
    6: ("10.48550/arXiv.2207.08815", "Grinsztajn arXiv/NeurIPS family"),
    7: ("10.1016/j.inffus.2021.11.011", "Shwartz-Ziv Inf Fusion"),
    8: ("10.48550/arXiv.2305.02997", "McElfresh arXiv"),
    9: ("10.1613/jair.953", "SMOTE JAIR 2002 (live doi.org)"),
    10: ("10.48550/arXiv.1705.07874", "SHAP arXiv"),
    12: ("10.1145/2939672.2939785", "XGBoost KDD 2016 (short citeproc title)"),
    16: ("10.1109/TNNLS.2022.3229161", "Borisov survey"),
    17: ("10.1126/science.7545954", "Miki BRCA1 Science 1994"),
    18: ("10.1038/358015a0", "Lane p53 Nature 1992"),
    19: ("10.1056/NEJMoa040938", "Lynch EGFR NEJM 2004"),
    20: ("10.1016/j.ajhg.2017.04.003", "Boycott AJHG"),
    21: ("10.1016/S0140-6736(19)31276-0", "Roden Lancet Pharmacogenomics"),
    22: ("10.1016/j.ctrv.2020.102019", "Tsimberidou Cancer Treat Rev"),
    23: ("10.1038/ng.2764", "Weinstein TCGA Nat Genet"),
    24: ("10.1186/s12864-017-3906-0", "Li BMC Genomics"),
    25: ("10.1186/s12920-020-0677-2", "Mostavi BMC Med Genomics"),
    26: ("10.1016/j.cell.2018.03.022", "Hoadley Cell"),
    27: ("10.1038/s41568-018-0060-1", "Sondka Nat Rev Cancer"),
    28: ("10.1145/3292500.3330701", "Optuna KDD 2019 (short citeproc title)"),
    29: ("10.1097/JTO.0000000000000630", "Travis JTO 2015"),
    30: ("10.1023/A:1010933404324", "Breiman Random Forests"),
    32: ("10.1186/s12874-018-0482-1", "DeepSurv"),
    34: ("10.1609/aaai.v35i8.16826", "TabNet AAAI 2021 (Crossref+doi.org)"),
    35: ("10.48550/arXiv.2106.11959", "Gorishniy arXiv"),
}

# False positives from automated pass — do not use these DOIs
REJECT = {
    4: "Automated match was a CRC Press chapter, not Bellman 1957 Princeton book.",
    14: "Automated DOI was unrelated (svup ISBN dump), not Mohri MIT Press book.",
    15: "Automated DOI mismatched Bartlett JMLR 2019 VC-dimension paper.",
    33: "Automated DOI was unrelated 2025 IJB PAS article, not FDA discussion paper.",
    37: "Automated chapter DOI not confirmed as Niyogi/Girosi/Poggio 1998 Proc IEEE.",
}

# Books / grey literature without reliable DOI
NO_DOI_OK = {
    3: "Book: Hastie/Tibshirani/Friedman ESL 2ed Springer — cite ISBN, no single DOI required.",
    4: "Book: Bellman Dynamic Programming 1957 — prefer ISBN/OCLC; no DOI claimed.",
    13: "Book: Vapnik Statistical Learning Theory 1998 Wiley.",
    14: "Book: Mohri et al. Foundations of Machine Learning 2ed MIT Press.",
    33: "Grey literature: FDA AI/ML SaMD discussion paper 2019 — cite FDA URL, not a journal DOI.",
}


def fetch_doi(doi: str) -> dict:
    req = urllib.request.Request(
        f"https://doi.org/{doi}",
        headers={
            "Accept": "application/citeproc+json",
            "User-Agent": "cancer-alpha-audit/1.0 (mailto:research@local)",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def main():
    base = json.loads(SRC.read_text())
    curated = []
    for r in base["results"]:
        i = r["index"]
        entry = {
            "index": i,
            "ref": r["ref"],
            "query_title": r["query_title"],
            "status": "unverified",
            "verified_doi": None,
            "verified_title": None,
            "note": None,
        }
        if i in REJECT and i not in CONFIRMED:
            entry["status"] = "rejected_false_positive"
            entry["note"] = REJECT[i]
            if i in NO_DOI_OK:
                entry["status"] = "book_or_grey_no_doi"
                entry["note"] = NO_DOI_OK[i] + " " + REJECT[i]
        elif i in CONFIRMED:
            doi, note = CONFIRMED[i]
            meta = fetch_doi(doi)
            time.sleep(0.25)
            title = meta.get("title")
            if isinstance(title, list):
                title = title[0] if title else None
            entry["status"] = "verified_doi"
            entry["verified_doi"] = doi
            entry["verified_title"] = title
            entry["issued"] = (meta.get("issued") or {}).get("date-parts")
            entry["note"] = note
        elif i in NO_DOI_OK:
            entry["status"] = "book_or_grey_no_doi"
            entry["note"] = NO_DOI_OK[i]
        else:
            entry["status"] = "needs_manual"
            entry["note"] = "No curated live DOI in this pass; omit or verify manually before citing."
        curated.append(entry)
        print(f"[{i:02d}] {entry['status']}: {entry.get('verified_doi') or entry['note'][:50]}")

    verified = sum(1 for e in curated if e["status"] == "verified_doi")
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n": len(curated),
        "verified_doi": verified,
        "book_or_grey_no_doi": sum(1 for e in curated if e["status"] == "book_or_grey_no_doi"),
        "needs_manual": sum(1 for e in curated if e["status"] == "needs_manual"),
        "rejected_false_positive": sum(1 for e in curated if e["status"] == "rejected_false_positive"),
        "guidance": (
            "Cite only verified_doi entries, or books/grey literature with ISBN/URL "
            "(book_or_grey_no_doi). Do not cite rejected_false_positive DOIs. "
            "Omit needs_manual until confirmed."
        ),
        "results": curated,
    }
    OUT.write_text(json.dumps(out, indent=2))
    lines = [
        "# Curated citation verification",
        "",
        f"Verified DOI: **{verified}/{len(curated)}**",
        "",
        "| # | Status | DOI / note |",
        "|---|--------|------------|",
    ]
    for e in curated:
        cell = e.get("verified_doi") or (e.get("note") or "")[:80]
        lines.append(f"| {e['index']} | {e['status']} | {cell} |")
    MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
