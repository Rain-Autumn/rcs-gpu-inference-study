#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one llama-bench trial from a versioned config, on one of the three study machines.

Every attempt gets its own directory under runs/ (failures and blocked attempts included):
config and machine files (verbatim copies), command, selected Vulkan device, host and driver
versions, llama-bench version, raw stdout (JSON), stderr log, exit code and verdict.

Exit codes: 0 valid_gpu, 1 invalid_gpu or failed, 2 blocked or configuration error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcsgpu import analyze, config, envinfo, offload  # noqa: E402

RUN_SCHEMA = "rcs-gpu-study.run/0.1"
VERSION_RE = re.compile(r"commit ([0-9a-f]{7,40})")


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path: Path, obj) -> None:
    write(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def call(argv: list[str], cwd: Path, timeout: float) -> dict:
    t0 = time.monotonic()
    try:
        p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "timed_out": False,
                "duration_s": round(time.monotonic() - t0, 3)}
    except subprocess.TimeoutExpired as e:
        def s(x):
            return x.decode(errors="replace") if isinstance(x, bytes) else (x or "")
        return {"returncode": None, "stdout": s(e.stdout), "stderr": s(e.stderr), "timed_out": True,
                "duration_s": round(time.monotonic() - t0, 3)}
    except OSError as e:
        return {"returncode": None, "stdout": "", "stderr": f"{type(e).__name__}: {e}", "timed_out": False,
                "duration_s": round(time.monotonic() - t0, 3), "os_error": True}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="versioned study config (TOML)")
    ap.add_argument("--machine", required=True, help="machine profile (configs/machines/*.toml)")
    ap.add_argument("--root", default=str(ROOT), help="directory that relative paths are resolved from "
                    "(default: repository root); llama-bench runs with this working directory")
    ap.add_argument("--runs-dir", default=None, help="where run directories are written (default: <root>/runs)")
    ap.add_argument("--llama-bench", default=None, help="override engine.llama_bench of the config")
    ap.add_argument("--data-origin", default="real",
                    help="label stored with the run; tests use 'FICTIVE-TEST-DATA' (never use it for real runs)")
    a = ap.parse_args(argv)

    root = Path(a.root).resolve()
    try:
        cfg, cfg_raw = config.load_toml(a.config)
        mach, mach_raw = config.load_toml(a.machine)
        config.validate_config(cfg)
        config.validate_machine(mach)
    except (OSError, config.ConfigError) as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return 2

    redact = envinfo.Redactor(extra={"root_directory": {str(root)}})
    started = dt.datetime.now(dt.timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%SZ}_{mach['machine_id']}_{cfg['config_id']}_{uuid.uuid4().hex[:8]}"
    runs_dir = Path(a.runs_dir).resolve() if a.runs_dir else root / "runs"
    d = runs_dir / run_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "config.toml").write_bytes(cfg_raw)
    (d / "machine.toml").write_bytes(mach_raw)

    meta = {
        "schema": RUN_SCHEMA, "run_id": run_id, "data_origin": a.data_origin,
        "campaign": cfg["campaign"], "protocol_status": cfg["protocol_status"],
        "config_id": cfg["config_id"], "machine_id": mach["machine_id"], "gpu_model_expected": mach["gpu_model"],
        "config_sha256": hashlib.sha256(cfg_raw).hexdigest(), "machine_sha256": hashlib.sha256(mach_raw).hexdigest(),
        "config_snapshot": cfg, "started_utc": started.isoformat(timespec="seconds"),
        "engine_started": False, "prechecks": {}, "command": None,
    }
    pre = meta["prechecks"]

    env, vk_text = envinfo.collect(redact)
    write_json(d / "env.json", json.loads(redact(json.dumps(env))))
    write(d / "vulkaninfo.log", vk_text)

    def finish(status_code: int) -> int:
        meta["ended_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        meta["redactions"] = redact.counts
        write_json(d / "run.json", meta)
        verdict = analyze.analyze_run(d)
        write_json(d / "verdict.json", verdict)
        sums = "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(d.iterdir())
                       if p.is_file() and p.name != "SHA256SUMS")
        write(d / "SHA256SUMS", sums)
        print(f"run directory: {d}")
        print(f"status: {verdict['status']}" + (f" ({'; '.join(verdict['reasons'])})" if verdict["reasons"] else ""))
        if verdict["status"] in ("valid_gpu", "invalid_gpu"):
            print(f"pp{cfg['bench']['n_prompt']}: {verdict['pp']['avg_ts']} tok/s   "
                  f"tg{cfg['bench']['n_gen']}: {verdict['tg']['avg_ts']} tok/s"
                  + ("" if verdict["status"] == "valid_gpu" else "   [NOT a valid GPU measurement]"))
        return {"valid_gpu": 0, "invalid_gpu": 1, "failed": 1, "blocked": 2}[verdict["status"]]

    # 1. engine binary and pinned commit
    eng = Path(a.llama_bench or cfg["engine"]["llama_bench"])
    eng = eng if eng.is_absolute() else root / eng
    pre["engine"] = {"path": redact(str(eng)), "ok": eng.is_file(), "reason": None}
    if not eng.is_file():
        pre["engine"]["reason"] = f"llama-bench not found at {redact(str(eng))} (run scripts/setup_llamacpp.sh)"
        return finish(2)
    ver = call([str(eng), "--version"], root, 60)
    write(d / "version.log", redact(ver["stdout"] + ver["stderr"]))
    m = VERSION_RE.search(ver["stdout"] + ver["stderr"])
    found = m.group(1) if m else None
    pinned = cfg["engine"]["commit"]
    ok = bool(found) and pinned.startswith(found)
    pre["engine_commit"] = {"pinned": pinned, "found": found, "ok": ok,
                            "reason": None if ok else f"llama-bench commit {found} != pinned {pinned[:12]}"}
    if not ok:
        return finish(2)

    # 2. model file and SHA-256
    mf = root / cfg["model"]["file"]
    pre["model"] = {"file": cfg["model"]["file"], "sha256_expected": cfg["model"]["sha256"], "ok": False, "reason": None}
    if not mf.is_file():
        pre["model"]["reason"] = f"model file missing: {cfg['model']['file']} (run scripts/fetch_model.sh)"
        return finish(2)
    digest = sha256_file(mf)
    pre["model"].update(sha256_found=digest, size_bytes=mf.stat().st_size, ok=digest == cfg["model"]["sha256"])
    if not pre["model"]["ok"]:
        pre["model"]["reason"] = "model SHA-256 mismatch"
        return finish(2)

    # 3. Vulkan device of the expected GPU (never a fallback)
    ld = call([str(eng), "--list-devices"], root, 120)
    write(d / "list-devices.log", redact(ld["stdout"] + ld["stderr"]))
    devices = offload.parse_list_devices(ld["stdout"] + "\n" + ld["stderr"])
    sel = offload.select_device(devices, mach["expected_vulkan_device_regex"], mach.get("vulkan_device"))
    pre["device"] = {"devices": devices, "expected_regex": mach["expected_vulkan_device_regex"],
                     "selected": sel["device"]["name"] if sel["ok"] else None,
                     "selected_description": sel["device"]["description"] if sel["ok"] else None,
                     "ok": sel["ok"], "reason": sel["reason"]}
    if not sel["ok"]:
        return finish(2)

    # 4. the benchmark itself
    cmd = [str(eng)] + config.bench_args(cfg, sel["device"]["name"])
    meta["command"] = {"argv": [redact(x) for x in cmd], "cwd": redact(str(root)),
                       "shell": redact(shlex.join(cmd)), "timeout_s": cfg["bench"]["timeout_s"]}
    write(d / "command.txt", meta["command"]["shell"] + "\n")
    meta["engine_started"] = True
    r = call(cmd, root, cfg["bench"]["timeout_s"])
    meta.update(timed_out=r["timed_out"], duration_s=r["duration_s"], exit_code=r["returncode"])
    write(d / "stdout.json", redact(r["stdout"]))
    write(d / "stderr.log", redact(r["stderr"]))
    write(d / "exit_code.txt", f"{r['returncode']}\n")
    return finish(1)


if __name__ == "__main__":
    sys.exit(main())
