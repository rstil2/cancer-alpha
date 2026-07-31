#!/usr/bin/env python3
"""Stronger citation verification: DOI.org + Crossref title match.

Uses curated DOI candidates for retained references where known, then
confirms via https://doi.org/{doi} Accept: application/citeproc+json.
Does not invent bibliographic metadata — only records live lookup results.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent / "claims" / "citation_verification_strict.json"
REFS = Path(__file__).resolve().parent / "claims" / "references_extracted.txt"

# Candidate DOIs for refs we expect to retain in a classical-ML rebuild.
# Each will be live-checked; wrong candidates are marked failed.
DOI_CANDIDATES: dict[int, list[str]] = {
    1: ["10.48550/arXiv.2001.08361"],  # Kaplan scaling laws (arXiv DOI)
    2: ["10.1038/s41586-021-03819-2"],  # AlphaFold Nature
    5: ["10.1038/s41591-018-0300-7"],  # Topol Nat Med
    6: ["10.48550/arXiv.2207.08815"],  # Grinsztajn (often arXiv); also NeurIPS
    7: ["10.1016/j.inffus.2021.11.011"],  # Shwartz-Ziv Inf Fusion
    8: ["10.48550/arXiv.2305.02997"],  # McElfresh
    9: ["10.1613/jair.1.953"],  # SMOTE JAIR
    10: ["10.48550/arXiv.1705.07874"],  # SHAP
    11: ["10.48550/arXiv.1711.08379"],  # LightGBM paper often via NeurIPS; arXiv alt
    12: ["10.1145/2939672.2939785"],  # XGBoost KDD
    16: ["10.1109/TNNLS.2022.3229161"],  # Borisov survey
    17: ["10.1126/science.7545954"],  # BRCA1 / Miki — verify carefully
    18: ["10.1038/358015a0"],  # Lane p53
    19: ["10.1056/NEJMoa040938"],  # Lynch EGFR
    20: ["10.1016/j.ajhg.2017.04.003"],  # Boycott
    21: ["10.1016/S0140-6736(19)31276-0"],  # Roden Pharmacogenomics
    22: ["10.1016/j.ctrv.2020.102019"],  # Tsimberidou
    23: ["10.1038/ng.2764"],  # Weinstein TCGA
    24: ["10.1186/s12864-017-3906-0"],  # Li pan-cancer
    25: ["10.1186/s12920-020-0677-2"],  # Mostavi
    26: ["10.1016/j.cell.2018.03.022"],  # Hoadley
    27: ["10.1038/s41568-018-0060-1"],  # Sondka COSMIC
    28: ["10.1145/3292500.3330701"],  # Optuna KDD
    29: ["10.1097/JTO.0000000000000630"],  # Travis WHO lung
    30: ["10.1023/A:1010933404324"],  # Breiman RF (Machine Learning)
    32: ["10.1186/s12874-018-0482-1"],  # DeepSurv
    34: ["10.1609/aaai.v35i8.16915"],  # TabNet AAAI
    35: ["10.48550/arXiv.2106.11959"],  # Gorishniy
}


def fetch_doi(doi: str) -> dict | None:
    url = f"https://doi.org/{doi}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/citeproc+json",
            "User-Agent": "cancer-alpha-audit/1.0 (mailto:research@local)",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        return {"_error": str(e), "_doi": doi}


def crossref_title_search(title: str) -> dict | None:
    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": 1})
    url = f"https://api.crossref.org/works?{q}"
    req = urllib.request.Request(
        url, headers={"User-Agent": "cancer-alpha-audit/1.0 (mailto:research@local)"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        items = data.get("message", {}).get("items", [])
        if not items:
            return None
        it = items[0]
        return {
            "title": (it.get("title") or [""])[0],
            "DOI": it.get("DOI"),
            "container": (it.get("container-title") or [""])[0],
            "score": it.get("score"),
            "issued": it.get("issued", {}).get("date-parts"),
        }
    except Exception as e:
        return {"_error": str(e)}


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def title_overlap(a: str, b: str) -> float:
    ta, tb = set(normalize(a).split()), set(normalize(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def extract_title(ref: str) -> str:
    # Heuristic: text between first period after author and next period/venue
    m = re.search(r"\.\s+([A-Z][^.]+)\.", ref)
    if m:
        return m.group(1).strip()
    return ref[:120]


def main():
    refs = [r.strip() for r in REFS.read_text().splitlines() if r.strip()]
    results = []
    for i, ref in enumerate(refs, start=1):
        query_title = extract_title(ref)
        entry = {
            "index": i,
            "ref": ref,
            "query_title": query_title,
            "doi_checks": [],
            "crossref_fallback": None,
            "status": "unverified",
            "verified_doi": None,
            "verified_title": None,
        }
        candidates = DOI_CANDIDATES.get(i, [])
        best = None
        for doi in candidates:
            meta = fetch_doi(doi)
            time.sleep(0.35)
            check = {"doi": doi, "meta": meta}
            entry["doi_checks"].append(check)
            if not meta or meta.get("_error"):
                continue
            got_title = ""
            if isinstance(meta.get("title"), list):
                got_title = meta["title"][0] if meta["title"] else ""
            elif isinstance(meta.get("title"), str):
                got_title = meta["title"]
            score = title_overlap(query_title, got_title)
            check["title_jaccard"] = score
            check["resolved_title"] = got_title
            if score >= 0.45 and (best is None or score > best[0]):
                best = (score, doi, got_title, meta)
        if best:
            entry["status"] = "verified_doi"
            entry["verified_doi"] = best[1]
            entry["verified_title"] = best[2]
            entry["title_jaccard"] = best[0]
        else:
            cr = crossref_title_search(query_title)
            time.sleep(0.35)
            entry["crossref_fallback"] = cr
            if cr and not cr.get("_error"):
                score = title_overlap(query_title, cr.get("title", ""))
                entry["title_jaccard"] = score
                if score >= 0.55 and cr.get("DOI"):
                    # Confirm DOI live
                    meta = fetch_doi(cr["DOI"])
                    time.sleep(0.35)
                    entry["doi_checks"].append({"doi": cr["DOI"], "meta": meta, "from": "crossref"})
                    got = ""
                    if meta and not meta.get("_error"):
                        t = meta.get("title")
                        got = t[0] if isinstance(t, list) and t else (t if isinstance(t, str) else "")
                    if title_overlap(query_title, got) >= 0.45:
                        entry["status"] = "verified_via_crossref_doi"
                        entry["verified_doi"] = cr["DOI"]
                        entry["verified_title"] = got
                    else:
                        entry["status"] = "crossref_candidate_unconfirmed"
                else:
                    entry["status"] = "weak_or_no_match"
            else:
                entry["status"] = "weak_or_no_match"
        print(f"[{i:02d}] {entry['status']}: {query_title[:60]}")
        results.append(entry)

    verified = sum(1 for r in results if r["status"].startswith("verified"))
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n": len(results),
        "verified": verified,
        "unverified": len(results) - verified,
        "note": (
            "Live DOI.org citeproc lookups. Books without DOI remain unverified. "
            "Prune unverified or non-essential refs before resubmission."
        ),
        "results": results,
    }
    OUT.write_text(json.dumps(out, indent=2))
    md = [
        "# Citation verification (strict DOI pass)",
        "",
        f"Verified: **{verified}/{len(results)}**",
        "",
        "| # | Status | DOI | Title query |",
        "|---|--------|-----|-------------|",
    ]
    for r in results:
        md.append(
            f"| {r['index']} | {r['status']} | {r.get('verified_doi') or ''} | {r['query_title'][:70]} |"
        )
    (OUT.parent / "CITATION_VERIFICATION_STRICT.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {OUT} ({verified}/{len(results)} verified)")


if __name__ == "__main__":
    main()
