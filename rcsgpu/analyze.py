# SPDX-License-Identifier: Apache-2.0
# parse_bench_json and classify follow rcsbench/inference.py of the RCS Universal AI
# Benchmark (Apache-2.0). See NOTICE.
"""Verdict of one run, recomputed from the raw files of its run directory.

Statuses:
  valid_gpu    llama-bench exited 0, pp and tg present, Vulkan-only build at the pinned commit,
               model SHA-256 verified, and full offload to the expected GPU proven by the logs;
  invalid_gpu  llama-bench produced numbers but at least one GPU/backend check failed: the
               numbers must NOT be reported as a GPU measurement;
  failed       llama-bench was started but failed (exit code, timeout, unreadable output);
  blocked      llama-bench was not started (a precheck failed). Kept for the record.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from . import config, offload

FORBIDDEN_BACKENDS = ("CUDA", "ROCm", "HIP", "SYCL", "Metal", "BLAS", "CANN", "MUSA", "OpenCL", "RPC")


class ParseError(Exception):
    pass


def parse_bench_json(out: str) -> list[dict]:
    start = (out or "").find("[")
    if start < 0:
        raise ParseError("no JSON array in llama-bench output")
    try:
        data = json.loads(out[start:])
    except ValueError as e:
        raise ParseError(f"invalid llama-bench JSON: {e}") from None
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ParseError("llama-bench JSON is not a list of objects")
    return data


def classify(entry: dict) -> str | None:
    p, g = entry.get("n_prompt"), entry.get("n_gen")
    if isinstance(p, int) and isinstance(g, int):
        if p > 0 and g == 0:
            return "pp"
        if g > 0 and p == 0:
            return "tg"
    return None


def _read(p: Path) -> str | None:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def analyze_run(run_dir: str | Path) -> dict:
    d = Path(run_dir)
    meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
    v = {"run_id": meta.get("run_id"), "status": None, "reasons": [], "checks": {},
         "pp": None, "tg": None, "offload": None, "build_commit": None, "backends": None, "gpu_info": None}
    pre = meta.get("prechecks", {})
    if not meta.get("engine_started"):
        v["status"] = "blocked"
        v["reasons"] = [r for r in (pre.get(k, {}).get("reason") for k in
                                    ("engine", "engine_commit", "model", "device")) if r] or ["engine not started"]
        return v
    code_txt = _read(d / "exit_code.txt")
    code = int(code_txt.strip()) if code_txt and re.fullmatch(r"-?\d+", code_txt.strip()) else None
    v["exit_code"] = code
    if meta.get("timed_out"):
        v["status"], v["reasons"] = "failed", ["timeout"]
        return v
    if code != 0:
        v["status"], v["reasons"] = "failed", [f"llama-bench exit code {code}"]
        return v
    try:
        entries = parse_bench_json(_read(d / "stdout.json") or "")
    except ParseError as e:
        v["status"], v["reasons"] = "failed", [str(e)]
        return v
    cfg = meta["config_snapshot"]
    b = cfg["bench"]
    pinned = cfg["engine"]["commit"]
    device = pre.get("device", {}).get("selected")
    for e in entries:
        k = classify(e)
        if k in ("pp", "tg") and v[k] is None:
            v[k] = {"n_prompt": e.get("n_prompt"), "n_gen": e.get("n_gen"),
                    "avg_ts": e.get("avg_ts"), "stddev_ts": e.get("stddev_ts"),
                    "samples_ts": e.get("samples_ts"), "n_samples": len(e.get("samples_ts") or []),
                    "median_ts": statistics.median(e["samples_ts"]) if e.get("samples_ts") else None}
    if v["pp"] is None or v["tg"] is None:
        v["status"] = "failed"
        v["reasons"] = ["missing test(s) in llama-bench output: "
                        + ", ".join(t for t in ("pp", "tg") if v[t] is None)]
        return v
    first = entries[0]
    v["build_commit"] = first.get("build_commit")
    v["backends"] = first.get("backends")
    v["gpu_info"] = first.get("gpu_info")
    backends = str(first.get("backends") or "")
    ck = v["checks"]
    ck["model_sha256_verified"] = bool(pre.get("model", {}).get("ok"))
    ck["engine_commit_pinned"] = bool(v["build_commit"]) and pinned.startswith(str(v["build_commit"]))
    ck["backend_is_vulkan"] = "Vulkan" in backends
    ck["no_other_gpu_backend"] = not any(f.lower() in backends.lower() for f in FORBIDDEN_BACKENDS)
    ck["n_gpu_layers_as_configured"] = all(e.get("n_gpu_layers") == b["n_gpu_layers"] for e in entries)
    fa = config.FLASH_ATTN.get(b.get("flash_attn"))
    ck["flash_attn_as_configured"] = all(e.get("flash_attn") is not None and int(e.get("flash_attn")) == fa for e in entries)
    ck["cache_types_as_configured"] = all(e.get("type_k") == b.get("cache_type_k") and e.get("type_v") == b.get("cache_type_v") for e in entries)
    if device:
        ck["json_devices_is_selected_device"] = all(e.get("devices", device) == device for e in entries)
    ck["pp_tg_sizes_as_configured"] = (v["pp"]["n_prompt"] == b["n_prompt"] and v["tg"]["n_gen"] == b["n_gen"])
    ck["repetitions_complete"] = (v["pp"]["n_samples"] == b["repetitions"] and v["tg"]["n_samples"] == b["repetitions"])
    ck["expected_device_selected"] = bool(device)
    if device:
        off = offload.offload_checks(offload.parse_offload(_read(d / "stderr.log") or ""), device)
        v["offload"] = off
        ck.update({f"offload_{k}": val for k, val in off["checks"].items()})
    else:
        ck["offload_proven"] = False
    v["reasons"] = [k for k, ok in ck.items() if not ok]
    v["status"] = "valid_gpu" if not v["reasons"] else "invalid_gpu"
    return v
