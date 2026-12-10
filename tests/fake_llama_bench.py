#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FICTIVE llama-bench used by the software tests. It emits made-up numbers in the output
format of llama.cpp v1.1.0. NOTHING it prints is a measurement. Every JSON entry carries
cpu_info = "FICTIVE-TEST-DATA".

Scenario (env FAKE_SCENARIO): full (default), partial, kv_cpu, other_device_buffer,
cuda_build, no_vulkan, two_devices, wrong_commit, crash, no_json, missing_tg, hang.
Device description (env FAKE_DEVICE_DESC): default "NVIDIA RTX PRO 6000 Blackwell Workstation Edition".
"""

import json
import os
import sys
import time

S = os.environ.get("FAKE_SCENARIO", "full")
DESC = os.environ.get("FAKE_DEVICE_DESC", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
COMMIT = "abcdef1" if S == "wrong_commit" else "1715275"
args = sys.argv[1:]

if "--version" in args:
    print(f"version: 1.1.0-dev (build 1, commit {COMMIT})")
    print("built with FICTIVE-TEST-DATA compiler for Linux x86_64")
    sys.exit(0)

if "--list-devices" in args:
    print("Available devices:")
    if S == "no_vulkan":
        print("  (none)")
    else:
        if S == "cuda_build":
            print(f"  CUDA0: {DESC} (97887 MiB, 96000 MiB free)")
        print(f"  Vulkan0: {DESC} (97887 MiB, 96000 MiB free)")
        if S == "two_devices":
            print(f"  Vulkan1: {DESC} (97887 MiB, 96000 MiB free)")
    sys.exit(0)


def arg(flag, default):
    return args[args.index(flag) + 1] if flag in args else default


if S == "crash":
    print("ggml_vulkan: FICTIVE device lost", file=sys.stderr)
    sys.exit(134)
if S == "hang":
    time.sleep(60)

p, n, r = int(arg("-p", 512)), int(arg("-n", 128)), int(arg("-r", 5))
ngl, dev = int(arg("-ngl", 999)), arg("-dev", "Vulkan0")
layers = 25
off = 10 if S == "partial" else layers
err = [
    "ggml_vulkan: Found 1 Vulkan devices:",
    f"ggml_vulkan: 0 = {DESC} (FICTIVE driver) | uma: 0 | fp16: 1 | bf16: 1 | warp size: 32",
    f"load_tensors: offloaded {off}/{layers} layers to GPU",
    f"load_tensors:      {dev} model buffer size =   373.71 MiB",
    "load_tensors:   CPU_Mapped model buffer size =   137.94 MiB",
]
if S == "other_device_buffer":
    err.append("load_tensors:      Vulkan1 model buffer size =    10.00 MiB")
kv_buf = "CPU" if S in ("partial", "kv_cpu") else dev
err.append(f"llama_kv_cache: {kv_buf:>10} KV buffer size =    12.00 MiB")
print("\n".join(err), file=sys.stderr)

if S == "no_json":
    print("this is not json")
    sys.exit(0)


def entry(np_, ng, ts):
    samples = [round(ts * (1 + 0.01 * (i - r // 2)), 3) for i in range(r)]
    return {
        "build_commit": COMMIT, "build_number": 1, "cpu_info": "FICTIVE-TEST-DATA",
        "gpu_info": DESC, "backends": "Vulkan", "model_filename": arg("-m", "?"),
        "model_type": "qwen2 1B Q4_K - Medium", "model_size": 491400032, "model_n_params": 494032768,
        "n_batch": int(arg("-b", 2048)), "n_ubatch": int(arg("-ub", 512)), "n_threads": int(arg("-t", 8)),
        "type_k": arg("-ctk", "f16"), "type_v": arg("-ctv", "f16"), "n_gpu_layers": ngl, "split_mode": "layer", "main_gpu": 0,
        "no_kv_offload": False, "flash_attn": {"off": 0, "on": 1, "auto": -1}[arg("-fa", "auto")],
        "devices": dev, "use_mmap": True, "embeddings": False,
        "n_prompt": np_, "n_gen": ng, "test_time": "1970-01-01T00:00:00Z",
        "avg_ns": 1, "stddev_ns": 0, "avg_ts": ts, "stddev_ts": round(ts * 0.01, 3),
        "samples_ns": [1] * r, "samples_ts": samples,
    }


out = [entry(p, 0, 11111.111)]
if S != "missing_tg":
    out.append(entry(0, n, 222.222))
print(json.dumps(out, indent=2))
sys.exit(0)
