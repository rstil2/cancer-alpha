#!/usr/bin/env bash
# Export COMBINED_MANUSCRIPT.md → .docx only.
# Edit the Markdown file directly; this script does not regenerate prose.
# Usage:
#   bash science/epigenetic_buffer/build_combined_manuscript.sh
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PANDOC="${PANDOC:-pandoc}"

if ! command -v "$PANDOC" >/dev/null 2>&1; then
  echo "pandoc not found on PATH" >&2
  exit 1
fi

if [[ ! -f "$DIR/COMBINED_MANUSCRIPT.md" ]]; then
  echo "Missing $DIR/COMBINED_MANUSCRIPT.md" >&2
  exit 1
fi

"$PANDOC" "$DIR/COMBINED_MANUSCRIPT.md" \
  -o "$DIR/COMBINED_MANUSCRIPT.docx" \
  --from markdown \
  --to docx \
  --resource-path="$DIR"
echo "Wrote $DIR/COMBINED_MANUSCRIPT.docx"
