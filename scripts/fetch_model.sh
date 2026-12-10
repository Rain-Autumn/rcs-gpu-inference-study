#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download the GGUF named in the config (pinned Hugging Face revision) into models/ and verify
# its SHA-256. The file is kept only if the hash matches. Models are never committed (.gitignore).
# Usage: scripts/fetch_model.sh [CONFIG]   (run from the repository root)
set -euo pipefail

CONFIG="${1:-configs/pilot-vulkan-qwen2.5-0.5b-q4km.toml}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mapfile -t V < <(python3 scripts/config_get.py "$CONFIG" model.url model.file model.sha256 model.size_bytes)
URL="${V[0]}"; FILE="${V[1]}"; SHA="${V[2]}"; SIZE="${V[3]}"

if [ -f "$FILE" ] && echo "$SHA  $FILE" | sha256sum -c --quiet - 2>/dev/null; then
  echo "already present and verified: $FILE"; exit 0
fi
mkdir -p "$(dirname "$FILE")"
echo "downloading $URL ($SIZE bytes)"
curl -fL --retry 3 -o "$FILE.part" "$URL"
if echo "$SHA  $FILE.part" | sha256sum -c --quiet -; then
  mv "$FILE.part" "$FILE"
  echo "verified SHA-256 $SHA -> $FILE"
else
  echo "SHA-256 mismatch: file deleted" >&2
  rm -f "$FILE.part"; exit 2
fi
