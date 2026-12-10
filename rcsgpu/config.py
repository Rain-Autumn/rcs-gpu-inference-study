# SPDX-License-Identifier: Apache-2.0
"""Versioned study configuration (TOML) and machine profiles: loading and validation."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

CONFIG_SCHEMA = "rcs-gpu-study.config/0.1"
MACHINE_SCHEMA = "rcs-gpu-study.machine/0.1"
# The three GPUs are fixed by the study. A machine file for any other card is refused.
STUDY_GPUS = {
    "rtx-pro-6000": "NVIDIA RTX PRO 6000",
    "radeon-pro-w7900": "AMD Radeon PRO W7900",
    "arc-pro-b70": "Intel Arc Pro B70",
}
CAMPAIGNS = ("pilot", "main")
SHA_RE = re.compile(r"[0-9a-f]{40}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
# llama-bench -fa value -> value of the JSON field flash_attn (llama.cpp v1.1.0: auto is -1)
FLASH_ATTN = {"off": 0, "on": 1, "auto": -1}


class ConfigError(Exception):
    pass


def _need(d: dict, key: str, typ, where: str):
    if key not in d:
        raise ConfigError(f"{where}: missing key '{key}'")
    if not isinstance(d[key], typ) or (typ is int and isinstance(d[key], bool)):
        raise ConfigError(f"{where}.{key}: expected {typ.__name__}")
    return d[key]


def load_toml(path: str | Path) -> tuple[dict, bytes]:
    raw = Path(path).read_bytes()
    try:
        return tomllib.loads(raw.decode("utf-8")), raw
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from None


def validate_config(c: dict) -> dict:
    if c.get("schema") != CONFIG_SCHEMA:
        raise ConfigError(f"schema must be '{CONFIG_SCHEMA}'")
    _need(c, "config_id", str, "config")
    camp = _need(c, "campaign", str, "config")
    if camp not in CAMPAIGNS:
        raise ConfigError(f"campaign must be one of {CAMPAIGNS}")
    status = _need(c, "protocol_status", str, "config")
    if camp == "main" and status != "validated":
        raise ConfigError("main-campaign configs are refused while protocol_status is not 'validated' "
                          "(protocol.md is a draft; models and parameters are not yet validated)")
    e = _need(c, "engine", dict, "config")
    if _need(e, "backend", str, "engine") != "vulkan":
        raise ConfigError("engine.backend must be 'vulkan' (common backend of the study; no silent "
                          "switch to CUDA, ROCm, SYCL or CPU)")
    if not SHA_RE.fullmatch(_need(e, "commit", str, "engine")):
        raise ConfigError("engine.commit must be a full 40-hex llama.cpp commit")
    _need(e, "repo", str, "engine"); _need(e, "llama_bench", str, "engine")
    m = _need(c, "model", dict, "config")
    for k in ("id", "file", "url", "license"):
        _need(m, k, str, "model")
    if not SHA256_RE.fullmatch(_need(m, "sha256", str, "model")):
        raise ConfigError("model.sha256 must be 64 lowercase hex characters")
    _need(m, "size_bytes", int, "model")
    if Path(m["file"]).is_absolute() or m["file"].startswith(("/", "\\")) or ".." in Path(m["file"]).parts:
        raise ConfigError("model.file must be a path relative to the repository root")
    b = _need(c, "bench", dict, "config")
    for k in ("n_prompt", "n_gen", "repetitions", "batch_size", "ubatch_size", "threads",
              "n_gpu_layers", "timeout_s"):
        if _need(b, k, int, "bench") < 0:
            raise ConfigError(f"bench.{k} must be >= 0")
    if b["n_prompt"] == 0 or b["n_gen"] == 0:
        raise ConfigError("bench.n_prompt and bench.n_gen must both be > 0 (pp and tg are both measured)")
    if b["n_gpu_layers"] < 1:
        raise ConfigError("bench.n_gpu_layers must be >= 1: a run without offload is not a GPU run")
    if b.get("flash_attn") not in FLASH_ATTN:
        raise ConfigError(f"bench.flash_attn must be one of {sorted(FLASH_ATTN)} (set explicitly: the default 'auto' may differ per device)")
    for k in ("cache_type_k", "cache_type_v"):
        if not re.fullmatch(r"[a-z0-9_]+", str(_need(b, k, str, "bench"))):
            raise ConfigError(f"bench.{k}: invalid cache type")
    if b["repetitions"] < 1:
        raise ConfigError("bench.repetitions must be >= 1")
    return c


def validate_machine(mc: dict) -> dict:
    if mc.get("schema") != MACHINE_SCHEMA:
        raise ConfigError(f"machine schema must be '{MACHINE_SCHEMA}'")
    mid = _need(mc, "machine_id", str, "machine")
    if mid not in STUDY_GPUS:
        raise ConfigError(f"machine_id must be one of {sorted(STUDY_GPUS)}: the three GPUs of the "
                          "study are fixed and are not replaced")
    if _need(mc, "gpu_model", str, "machine") != STUDY_GPUS[mid]:
        raise ConfigError(f"gpu_model for {mid} must be '{STUDY_GPUS[mid]}'")
    rx = _need(mc, "expected_vulkan_device_regex", str, "machine")
    try:
        re.compile(rx)
    except re.error as e:
        raise ConfigError(f"expected_vulkan_device_regex: {e}") from None
    dev = mc.get("vulkan_device")
    if dev is not None and not re.fullmatch(r"Vulkan\d+", str(dev)):
        raise ConfigError("vulkan_device must look like Vulkan0")
    return mc


def bench_args(c: dict, device: str) -> list[str]:
    """llama-bench arguments derived only from the versioned config (same on all machines)."""
    b, m = c["bench"], c["model"]
    return ["-m", m["file"], "-p", str(b["n_prompt"]), "-n", str(b["n_gen"]),
            "-r", str(b["repetitions"]), "-b", str(b["batch_size"]), "-ub", str(b["ubatch_size"]),
            "-t", str(b["threads"]), "-ngl", str(b["n_gpu_layers"]), "-fa", b["flash_attn"],
            "-ctk", b["cache_type_k"], "-ctv", b["cache_type_v"], "-dev", device,
            "-o", "json", "-v"]
