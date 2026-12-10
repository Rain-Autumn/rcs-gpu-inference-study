# SPDX-License-Identifier: Apache-2.0
# Adapted from rcsbench/accel.py of the RCS Universal AI Benchmark
# (https://github.com/Rain-Autumn/rcs-universal-ai-benchmark-public, commit 847a2ae,
# Apache-2.0, Raiju Cloud System). Changes: Vulkan-only device handling, check that every
# device buffer belongs to the selected device, KV-cache placement check. See NOTICE.
"""Parsing of llama.cpp device lists and loader logs, and proof of full GPU offload.

Facts used (llama.cpp v1.1.0, commit 1715275, as documented by rcsbench):
- `llama-bench --list-devices` prints `  <name>: <description> (<total> MiB, <free> MiB free)`;
  Vulkan devices are named `Vulkan<n>`, CUDA `CUDA<n>`, HIP `ROCm<n>`, SYCL `SYCL<n>`;
- the JSON fields `backends` and `gpu_info` list compiled backends and visible GPUs: they are
  NOT evidence that a run used a GPU;
- with `-v` the loader logs `offloaded X/Y layers to GPU` and, per buffer,
  `<buffer> model buffer size = N MiB` / `<buffer> KV buffer size = N MiB`. A buffer in device
  memory is the evidence of offload. `CPU*` and `*_Host` buffers are host memory.
"""

from __future__ import annotations

import re

MIB = 1024 * 1024
DEVICE_PREFIX = {"vulkan": "Vulkan", "cuda": "CUDA", "hip": "ROCm", "sycl": "SYCL", "metal": "Metal"}
DEVICE_RE = re.compile(
    r"^\s+(?P<name>[A-Za-z]+\d+):\s+(?P<desc>.*?)\s+\((?P<total>\d+) MiB, (?P<free>\d+) MiB free\)\s*$")
OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
BUFFER_RE = re.compile(r":\s+(?P<name>\S+)\s+(?P<kind>model|KV) buffer size =\s+(?P<mib>[\d.]+) MiB")


def parse_list_devices(text: str) -> list[dict]:
    devs = []
    for line in (text or "").splitlines():
        m = DEVICE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        backend = next((b for b, p in DEVICE_PREFIX.items() if re.fullmatch(p + r"\d+", name)), "other")
        devs.append({"name": name, "backend": backend, "description": m.group("desc"),
                     "total_mib": int(m.group("total")), "free_mib": int(m.group("free"))})
    return devs


def select_device(devices: list[dict], expected_regex: str, forced_name: str | None = None) -> dict:
    """Pick exactly one Vulkan device whose description matches the expected GPU.

    Never falls back: no match, several matches, or GPU devices of another backend in the
    same engine build all return ok=False with a reason."""
    others = [d["name"] for d in devices if d["backend"] != "vulkan"]
    if others:
        return {"ok": False, "device": None,
                "reason": "engine exposes non-Vulkan devices " + ", ".join(others)
                          + ": use the Vulkan-only build (scripts/setup_llamacpp.sh)"}
    vk = [d for d in devices if d["backend"] == "vulkan"]
    if not vk:
        return {"ok": False, "device": None, "reason": "engine exposes no Vulkan device"}
    pat = re.compile(expected_regex, re.IGNORECASE)
    cands = [d for d in vk if pat.search(d["description"])]
    if forced_name:
        cands = [d for d in cands if d["name"] == forced_name]
    if len(cands) == 1:
        return {"ok": True, "device": cands[0], "reason": None}
    if not cands:
        seen = "; ".join(f"{d['name']}={d['description']}" for d in vk)
        return {"ok": False, "device": None,
                "reason": f"no Vulkan device matches /{expected_regex}/"
                          + (f" with name {forced_name}" if forced_name else "") + f" (seen: {seen})"}
    return {"ok": False, "device": None,
            "reason": "several Vulkan devices match /" + expected_regex + "/: "
                      + ", ".join(d["name"] for d in cands) + "; set vulkan_device in the machine file"}


def is_device_buffer(name: str) -> bool:
    n = name.upper()
    return not n.startswith("CPU") and not n.endswith("_HOST")


def buffer_on(name: str, device: str) -> bool:
    """True if buffer `name` (e.g. Vulkan0, Vulkan0_xxx) lives on engine device `device`."""
    return re.fullmatch(re.escape(device) + r"(?:_\w+)?", name, re.IGNORECASE) is not None


def parse_offload(stderr: str) -> dict:
    out = {"layers_offloaded": None, "layers_total": None, "model_buffers": {}, "kv_buffers": {},
           "evidence": []}
    for line in (stderr or "").splitlines():
        m = OFFLOAD_RE.search(line)
        if m:
            out["layers_offloaded"], out["layers_total"] = int(m.group(1)), int(m.group(2))
            out["evidence"].append(line.strip()[:200])
        b = BUFFER_RE.search(line)
        if b:
            name, nbytes = b.group("name"), int(float(b.group("mib")) * MIB)
            if b.group("kind") == "model":
                out["model_buffers"][name] = out["model_buffers"].get(name, 0) + nbytes
            else:
                out["kv_buffers"][name] = max(out["kv_buffers"].get(name, 0), nbytes)
            if line.strip()[:200] not in out["evidence"]:
                out["evidence"].append(line.strip()[:200])
    out["evidence"] = out["evidence"][:16]
    return out


def offload_checks(off: dict, device: str) -> dict:
    """Checks that the model was fully offloaded to `device` (and nowhere else).

    Full offload means: llama.cpp reports N/N layers offloaded, model buffers exist on the
    selected device, no device buffer exists on another device, and the KV cache is on the
    selected device. Host model buffers (e.g. CPU_Mapped) are reported: llama.cpp keeps the
    input token-embedding table in host memory by design even with all layers offloaded."""
    dev_model = {k: v for k, v in off["model_buffers"].items() if is_device_buffer(k)}
    dev_kv = {k: v for k, v in off["kv_buffers"].items() if is_device_buffer(k)}
    host_model = {k: v for k, v in off["model_buffers"].items() if not is_device_buffer(k)}
    host_kv = {k: v for k, v in off["kv_buffers"].items() if not is_device_buffer(k)}
    elsewhere = sorted(k for k in list(dev_model) + list(dev_kv) if not buffer_on(k, device))
    lo, lt = off["layers_offloaded"], off["layers_total"]
    checks = {
        "layers_reported": lo is not None and bool(lt),
        "all_layers_offloaded": lo is not None and bool(lt) and lo == lt,
        "model_buffer_on_selected_device": sum(v for k, v in dev_model.items() if buffer_on(k, device)) > 0,
        "no_buffer_on_other_device": not elsewhere,
        "kv_cache_on_selected_device": any(buffer_on(k, device) for k in dev_kv) and not host_kv,
    }
    return {
        "checks": checks,
        "ok": all(checks.values()),
        "layers_offloaded": lo, "layers_total": lt,
        "gpu_model_mib": round(sum(dev_model.values()) / MIB, 2),
        "host_model_mib": round(sum(host_model.values()) / MIB, 2),
        "gpu_kv_mib": round(sum(dev_kv.values()) / MIB, 2),
        "buffers_elsewhere": elsewhere,
        "evidence": off["evidence"],
    }
