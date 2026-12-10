#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build llama-bench from the llama.cpp commit pinned in the config, with the Vulkan backend
# ONLY (CUDA, HIP/ROCm, SYCL, Metal, BLAS explicitly off), into build/llama.cpp-vulkan/.
# Usage: scripts/setup_llamacpp.sh [CONFIG]   (run from the repository root)
set -euo pipefail

CONFIG="${1:-configs/pilot-vulkan-qwen2.5-0.5b-q4km.toml}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
REPO="$(python3 scripts/config_get.py "$CONFIG" engine.repo)"
COMMIT="$(python3 scripts/config_get.py "$CONFIG" engine.commit)"
SRC="build/llama.cpp-src"
OUT="build/llama.cpp-vulkan"
JOBS="${JOBS:-$(nproc)}"

for tool in git cmake c++ glslc; do
  command -v "$tool" >/dev/null || { echo "missing prerequisite: $tool (see README, section Installation)" >&2; exit 2; }
done

if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$REPO"
fi
git -C "$SRC" fetch -q --depth 1 origin "$COMMIT"
git -C "$SRC" checkout -q --detach FETCH_HEAD
HEAD="$(git -C "$SRC" rev-parse HEAD)"
if [ "$HEAD" != "$COMMIT" ]; then
  echo "checked-out commit $HEAD differs from pinned $COMMIT" >&2; exit 2
fi
if [ -n "$(git -C "$SRC" status --porcelain)" ]; then
  echo "source tree $SRC has local modifications: refusing to build" >&2; exit 2
fi

CMAKE_FLAGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_VULKAN=ON
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_SYCL=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF
  -DGGML_NATIVE=OFF
  -DBUILD_SHARED_LIBS=OFF
  -DLLAMA_CURL=OFF
)
cmake -S "$SRC" -B "$OUT" "${CMAKE_FLAGS[@]}"
cmake --build "$OUT" --config Release --target llama-bench -j "$JOBS"

python3 - "$OUT/build-info.json" "$COMMIT" "$REPO" "${CMAKE_FLAGS[@]}" <<'PY'
import json, platform, subprocess, sys, datetime
def v(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()[0]
    except Exception:
        return None
out, commit, repo, *flags = sys.argv[1:]
info = {"commit": commit, "repo": repo, "cmake_flags": flags,
        "cmake": v(["cmake", "--version"]), "compiler": v(["c++", "--version"]), "glslc": v(["glslc", "--version"]),
        "kernel": platform.release(), "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
json.dump(info, open(out, "w"), indent=2)
print("build info ->", out)
PY
"$OUT/bin/llama-bench" --version
"$OUT/bin/llama-bench" --list-devices
