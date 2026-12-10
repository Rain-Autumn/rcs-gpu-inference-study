# SPDX-License-Identifier: Apache-2.0
# The identifier-redaction approach (replace local identifiers by [REDACTED:<category>],
# report only counts) follows rcsbench/privacy.py of the RCS Universal AI Benchmark
# (Apache-2.0). This is a simplified re-implementation. See NOTICE.
"""Host description (Linux) and redaction of local identifiers in stored text."""

from __future__ import annotations

import getpass
import os
import platform
import re
import shutil
import socket
import subprocess
import sys

UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
UUID32_RE = re.compile(r"(?<=UUID)(\s*[=:]\s*)[0-9a-fA-F]{32}\b")
MAC_RE = re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])")
GPU_UUID_RE = re.compile(r"\bGPU-[0-9a-fA-F-]{36}\b")


class Redactor:
    """Replaces the host name, user name and home directory, and GPU/driver UUIDs and MAC
    addresses, in text that is stored with a run. Only counts are recorded."""

    def __init__(self, extra: dict[str, set[str]] | None = None):
        ids: dict[str, set[str]] = {"hostname": set(), "username": set(), "home_directory": set()}
        try:
            h = socket.gethostname()
            if h:
                ids["hostname"] |= {h, h.split(".")[0]}
        except OSError:
            pass
        try:
            ids["username"].add(getpass.getuser())
        except Exception:
            pass
        home = os.path.expanduser("~")
        if home and home not in ("/", "/root", "~"):
            ids["home_directory"].add(home)
        for k, v in (extra or {}).items():
            ids.setdefault(k, set()).update(v)
        self.counts = {k: 0 for k in ids} | {"uuid": 0, "mac_address": 0}
        pairs = sorted(((v, k) for k, vs in ids.items() for v in vs if len(v) >= 3), key=lambda t: -len(t[0]))
        self.patterns = [(k, re.compile(rf"(?<![A-Za-z0-9]){re.escape(v)}(?![A-Za-z0-9])",
                                        re.IGNORECASE if k == "hostname" else 0)) for v, k in pairs]

    def __call__(self, text: str) -> str:
        if not text:
            return text
        for k, pat in self.patterns:
            text, n = pat.subn(f"[REDACTED:{k}]", text)
            self.counts[k] += n
        for pat, repl in ((GPU_UUID_RE, "[REDACTED:uuid]"), (UUID_RE, "[REDACTED:uuid]")):
            text, n = pat.subn(repl, text)
            self.counts["uuid"] += n
        text, n = UUID32_RE.subn(r"\1[REDACTED:uuid]", text)
        self.counts["uuid"] += n
        text, n = MAC_RE.subn("[REDACTED:mac_address]", text)
        self.counts["mac_address"] += n
        return text


def run(argv: list[str], timeout: float = 30) -> dict:
    if not shutil.which(argv[0]):
        return {"argv": argv, "available": False, "returncode": None, "stdout": "", "stderr": ""}
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, errors="replace")
        return {"argv": argv, "available": True, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"argv": argv, "available": True, "returncode": None, "stdout": "", "stderr": f"{type(e).__name__}: {e}"}


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def os_release() -> dict:
    t = _read("/etc/os-release") or ""
    d = {}
    for line in t.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k] = v.strip().strip('"')
    return {k: d.get(k) for k in ("PRETTY_NAME", "ID", "VERSION_ID")}


def cpu_mem() -> dict:
    cpu = None
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    mem = None
    for line in (_read("/proc/meminfo") or "").splitlines():
        if line.startswith("MemTotal:"):
            mem = int(line.split()[1]) * 1024
    gov = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return {"cpu_model": cpu or platform.processor() or None, "logical_cpus": os.cpu_count(),
            "mem_total_bytes": mem, "cpu_governor": gov.strip() if gov else None}


def parse_vulkaninfo_summary(text: str) -> list[dict]:
    """GPU entries of `vulkaninfo --summary` (deviceName, driverName, driverInfo...)."""
    gpus, cur = [], None
    for line in (text or "").splitlines():
        s = line.strip()
        if re.fullmatch(r"GPU\d+:", s):
            cur = {"id": s[:-1]}
            gpus.append(cur)
            continue
        if cur is not None and "=" in s:
            k, v = [x.strip() for x in s.split("=", 1)]
            if k in ("apiVersion", "driverVersion", "vendorID", "deviceID", "deviceType",
                     "deviceName", "driverID", "driverName", "driverInfo", "conformanceVersion"):
                cur[k] = v
    return gpus


def gpu_drivers() -> dict:
    out = {}
    r = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max",
             "--format=csv,noheader"])
    out["nvidia_smi"] = r["stdout"].strip() if r["returncode"] == 0 else None
    v = _read("/sys/module/amdgpu/version")
    out["amdgpu_module_version"] = v.strip() if v else None
    out["kernel_gpu_modules_loaded"] = sorted(m for m in ("amdgpu", "nvidia", "xe", "i915", "nouveau")
                                              if os.path.isdir(f"/sys/module/{m}"))
    return out


def collect(redact: Redactor) -> tuple[dict, str]:
    """Host description and the redacted `vulkaninfo --summary` text."""
    vk = run(["vulkaninfo", "--summary"], timeout=60)
    vk_text = redact(vk["stdout"] + ("\n[stderr]\n" + vk["stderr"] if vk["stderr"] else ""))
    env = {
        "platform": {"system": platform.system(), "kernel_release": platform.release(),
                     "machine": platform.machine(), "python": sys.version.split()[0]},
        "os_release": os_release(),
        "cpu_memory": cpu_mem(),
        "gpu_drivers": gpu_drivers(),
        "vulkaninfo": {"available": vk["available"], "returncode": vk["returncode"],
                       "gpus": parse_vulkaninfo_summary(vk["stdout"])},
        "env_vars_recorded": {k: os.environ.get(k) for k in
                              ("GGML_VK_VISIBLE_DEVICES", "VK_ICD_FILENAMES", "VK_DRIVER_FILES",
                               "MESA_VK_DEVICE_SELECT", "AMD_VULKAN_ICD")},
    }
    return env, vk_text
