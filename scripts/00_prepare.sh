#!/usr/bin/env bash
# Makes a working copy of the ILSIC zip and decompresses the .xz files.
# The original zip is never modified.
# Usage: bash 00_prepare.sh /path/to/ILSIC-dataset-*.zip /path/to/workdir
set -euo pipefail
ZIP="${1:?give path to zip}"
OUT="${2:-./ilsic_work}"
mkdir -p "$OUT"
unzip -qo "$ZIP" -d "$OUT"
find "$OUT" -name "*.jsonl.xz" -exec xz -dkf {} \;   # -k keeps the .xz copy
echo "Data ready in $OUT/ILSIC-dataset"
