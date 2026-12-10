#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the results table (CSV) from the raw outputs of run directories.

The verdict of every run is recomputed from its raw files (stdout.json, stderr.log,
exit_code.txt, run.json); verdict.json files are not trusted. One row per run, failures and
blocked attempts included. Prompt processing (pp) and token generation (tg) throughputs are in
separate columns. Only rows with status=valid_gpu are GPU measurements.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcsgpu import analyze  # noqa: E402

COLUMNS = [
    "run_id", "data_origin", "campaign", "protocol_status", "machine_id", "gpu_model_expected",
    "vulkan_device", "vulkan_device_description", "status", "reasons",
    "model_id", "model_sha256_verified", "llama_cpp_commit", "backends",
    "n_prompt", "n_gen", "repetitions",
    "pp_tokens_per_s_mean", "pp_tokens_per_s_median", "pp_tokens_per_s_stddev",
    "tg_tokens_per_s_mean", "tg_tokens_per_s_median", "tg_tokens_per_s_stddev", "flash_attn",
    "layers_offloaded", "layers_total", "gpu_model_buffer_mib", "host_model_buffer_mib", "gpu_kv_mib",
    "vulkan_driver_name", "vulkan_driver_info", "os", "kernel", "exit_code", "started_utc",
]


def _num(x, nd=3):
    return "" if x is None else round(float(x), nd)


def row_for(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    v = analyze.analyze_run(run_dir)
    try:
        env = json.loads((run_dir / "env.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        env = {}
    cfg = meta.get("config_snapshot", {})
    dev = meta.get("prechecks", {}).get("device", {})
    desc = dev.get("selected_description") or ""
    vk = next((g for g in env.get("vulkaninfo", {}).get("gpus", [])
               if desc and g.get("deviceName") and g["deviceName"] in desc), {})
    off = v.get("offload") or {}
    pp, tg = v.get("pp") or {}, v.get("tg") or {}
    return {
        "run_id": meta.get("run_id"), "data_origin": meta.get("data_origin"),
        "campaign": meta.get("campaign"), "protocol_status": meta.get("protocol_status"),
        "machine_id": meta.get("machine_id"), "gpu_model_expected": meta.get("gpu_model_expected"),
        "vulkan_device": dev.get("selected") or "", "vulkan_device_description": desc,
        "status": v["status"], "reasons": "; ".join(v["reasons"]),
        "model_id": cfg.get("model", {}).get("id"),
        "model_sha256_verified": bool(meta.get("prechecks", {}).get("model", {}).get("ok")),
        "llama_cpp_commit": v.get("build_commit") or meta.get("prechecks", {}).get("engine_commit", {}).get("found") or "",
        "backends": v.get("backends") or "",
        "n_prompt": cfg.get("bench", {}).get("n_prompt"), "n_gen": cfg.get("bench", {}).get("n_gen"),
        "repetitions": cfg.get("bench", {}).get("repetitions"),
        "pp_tokens_per_s_mean": _num(pp.get("avg_ts")), "pp_tokens_per_s_median": _num(pp.get("median_ts")),
        "pp_tokens_per_s_stddev": _num(pp.get("stddev_ts")),
        "tg_tokens_per_s_mean": _num(tg.get("avg_ts")), "tg_tokens_per_s_median": _num(tg.get("median_ts")),
        "tg_tokens_per_s_stddev": _num(tg.get("stddev_ts")), "flash_attn": cfg.get("bench", {}).get("flash_attn"),
        "layers_offloaded": off.get("layers_offloaded", ""), "layers_total": off.get("layers_total", ""),
        "gpu_model_buffer_mib": off.get("gpu_model_mib", ""), "host_model_buffer_mib": off.get("host_model_mib", ""),
        "gpu_kv_mib": off.get("gpu_kv_mib", ""),
        "vulkan_driver_name": vk.get("driverName", ""), "vulkan_driver_info": vk.get("driverInfo", ""),
        "os": env.get("os_release", {}).get("PRETTY_NAME") or env.get("platform", {}).get("system", ""),
        "kernel": env.get("platform", {}).get("kernel_release", ""),
        "exit_code": "" if v.get("exit_code") is None else v["exit_code"],
        "started_utc": meta.get("started_utc"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "results.csv"))
    ap.add_argument("--valid-only", action="store_true", help="keep only status=valid_gpu rows")
    a = ap.parse_args(argv)
    runs = sorted(p for p in Path(a.runs_dir).iterdir() if (p / "run.json").is_file()) if Path(a.runs_dir).is_dir() else []
    rows = []
    for p in runs:
        try:
            rows.append(row_for(p))
        except (OSError, ValueError, KeyError) as e:
            print(f"skipped {p.name}: unreadable run directory ({type(e).__name__}: {e})", file=sys.stderr)
    if a.valid_only:
        rows = [r for r in rows if r["status"] == "valid_gpu"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"{len(rows)} run(s) -> {out}  " + " ".join(f"{k}={n}" for k, n in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
