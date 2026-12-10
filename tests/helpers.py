# SPDX-License-Identifier: Apache-2.0
"""Test helpers: a temporary study root with a FICTIVE model file and a FICTIVE engine."""

from __future__ import annotations

import hashlib
import os
import stat
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FAKE = REPO / "tests" / "fake_llama_bench.py"
FICTIVE = "FICTIVE-TEST-DATA"


def make_root(tmp: Path, sha_override: str | None = None, campaign: str = "pilot",
              protocol_status: str = "draft", timeout_s: int = 20) -> tuple[Path, Path]:
    """Create <tmp>/root with a fictive GGUF, a wrapper engine and a config. Returns (root, config)."""
    root = Path(tempfile.mkdtemp(dir=tmp, prefix="root-"))
    (root / "models").mkdir()
    model = root / "models" / "fictive.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 1020)  # fictive, not a model
    sha = sha_override or hashlib.sha256(model.read_bytes()).hexdigest()
    (root / "bin").mkdir()
    if os.name == "nt":
        eng = root / "bin" / "llama-bench.cmd"
        eng.write_text(f'@"{sys.executable}" "{FAKE}" %*\r\n', encoding="utf-8")
    else:
        eng = root / "bin" / "llama-bench"
        eng.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n', encoding="utf-8")
        eng.chmod(eng.stat().st_mode | stat.S_IXUSR)
    cfg = tmp / f"{root.name}.toml"
    cfg.write_text(f'''schema = "rcs-gpu-study.config/0.1"
config_id = "test-fictive"
campaign = "{campaign}"
protocol_status = "{protocol_status}"
[engine]
repo = "https://github.com/ggml-org/llama.cpp.git"
commit = "171527522610996f5f0acf12334e185156ca8f44"
backend = "vulkan"
llama_bench = "bin/{eng.name}"
[model]
id = "fictive"
file = "models/fictive.gguf"
url = "https://example.invalid/fictive.gguf"
size_bytes = 1024
sha256 = "{sha}"
license = "none"
[bench]
n_prompt = 512
n_gen = 128
repetitions = 5
batch_size = 2048
ubatch_size = 512
threads = 8
n_gpu_layers = 999
flash_attn = "off"
cache_type_k = "f16"
cache_type_v = "f16"
timeout_s = {timeout_s}
''', encoding="utf-8")
    return root, cfg


def machine(name: str) -> Path:
    return REPO / "configs" / "machines" / f"{name}.toml"


class TempDir:
    def __enter__(self) -> Path:
        self._td = tempfile.TemporaryDirectory()
        return Path(self._td.name)

    def __exit__(self, *exc):
        self._td.cleanup()
