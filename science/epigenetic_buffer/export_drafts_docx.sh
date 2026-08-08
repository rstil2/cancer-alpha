#!/usr/bin/env bash
# Convert E-NT manuscript markdown drafts to .docx (pandoc).
# Usage:
#   bash science/epigenetic_buffer/export_drafts_docx.sh
#   bash science/epigenetic_buffer/export_drafts_docx.sh ABSTRACT_DRAFT.md
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PANDOC="${PANDOC:-pandoc}"
if ! command -v "$PANDOC" >/dev/null 2>&1; then
  echo "pandoc not found on PATH" >&2
  exit 1
fi

if [[ $# -gt 0 ]]; then
  files=("$@")
else
  files=(
    ABSTRACT_DRAFT.md
    INTRO_DRAFT.md
    METHODS_DRAFT.md
    RESULTS_DRAFT.md
    DISCUSSION_DRAFT.md
    MANUSCRIPT_OUTLINE.md
  )
  # Canonical manuscript: edit COMBINED_MANUSCRIPT.md; export via build_combined_manuscript.sh
fi

for f in "${files[@]}"; do
  base="$(basename "$f" .md)"
  src="$DIR/${base}.md"
  if [[ ! -f "$src" ]]; then
    src="$f"
  fi
  if [[ ! -f "$src" ]]; then
    echo "Skip missing: $f" >&2
    continue
  fi
  out="$(dirname "$src")/${base}.docx"
  "$PANDOC" "$src" -o "$out" --from markdown --to docx
  echo "Wrote $out"
done
