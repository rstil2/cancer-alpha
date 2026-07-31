#!/usr/bin/env python3
"""Sync first-submission package into science/jbi_submission/."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCIENCE = ROOT.parent
DEST = SCIENCE / "jbi_submission"
WORKING = ROOT / "working"

COPIES = [
    (WORKING / "Combined_Manuscript_JBI_REVISED.docx", DEST / "Combined_Manuscript_JBI.docx"),
    (WORKING / "CoverLetter_JBI_FIRST_SUBMISSION.docx", DEST / "CoverLetter_JBI.docx"),
    (SCIENCE / "Graphical_Abstract_JBI.png", DEST / "Graphical_Abstract_JBI.png"),
    (SCIENCE / "Statement_of_Significance_JBI.docx", DEST / "Statement_of_Significance_JBI.docx"),
    (ROOT / "SUBMISSION_CHECKLIST.md", DEST / "SUBMISSION_CHECKLIST.md"),
]


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for src, dst in COPIES:
        if not src.exists():
            print(f"SKIP missing: {src}")
            continue
        shutil.copy2(src, dst)
        print(f"Copied {src.name} → {dst}")
    # Keep older PDFs but note they may be stale
    readme = DEST / "README.md"
    readme.write_text(
        """# JBI first-submission package

**Status:** Not yet submitted (package refreshed from `science/jbi_revision/working/`).

## Upload these

| File | Role |
|------|------|
| `Combined_Manuscript_JBI.docx` | Main manuscript (current working draft) |
| `CoverLetter_JBI.docx` | First-submission cover letter |
| `Graphical_Abstract_JBI.png` | Graphical abstract |
| `Statement_of_Significance_JBI.docx` | Significance statement (also in MS) |
| `SUBMISSION_CHECKLIST.md` | Portal checklist |

## Stale PDFs

Any `*.pdf` files left in this folder from May 2026 may **not** match the current Word manuscript
(they predate §3.8 imbalance results and later compliance edits). Prefer uploading the **Word**
manuscript from this folder; regenerate PDFs only after exporting from the current docx.

Rebuild:

```bash
cd ../jbi_revision
python3 apply_revisions.py && python3 fill_imbalance_section.py && python3 build_cover_letter.py
python3 sync_submission_package.py
```
"""
    )
    print(f"Wrote {readme}")


if __name__ == "__main__":
    main()
