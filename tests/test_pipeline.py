# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of run_bench.py -> run directory -> make_table.py, with the FICTIVE engine
(tests/fake_llama_bench.py). No real GPU, model or llama.cpp is involved; no number produced
here is a measurement."""

import contextlib
import csv
import io
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import make_table  # noqa: E402
import run_bench  # noqa: E402
from tests.helpers import FICTIVE, TempDir, machine, make_root  # noqa: E402

EXPECTED_FILES = {"run.json", "config.toml", "machine.toml", "env.json", "vulkaninfo.log", "version.log",
                  "list-devices.log", "command.txt", "stdout.json", "stderr.log", "exit_code.txt",
                  "verdict.json", "SHA256SUMS"}


def run(tmp, scenario="full", mach="rtx-pro-6000", desc=None, **root_kw):
    root, cfg = make_root(tmp, **root_kw)
    os.environ["FAKE_SCENARIO"] = scenario
    if desc:
        os.environ["FAKE_DEVICE_DESC"] = desc
    else:
        os.environ.pop("FAKE_DEVICE_DESC", None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        code = run_bench.main(["--config", str(cfg), "--machine", str(machine(mach)), "--root", str(root),
                               "--runs-dir", str(tmp / "runs"), "--data-origin", FICTIVE])
    dirs = sorted((tmp / "runs").iterdir()) if (tmp / "runs").exists() else []
    d = dirs[-1] if dirs else None
    verdict = json.loads((d / "verdict.json").read_text()) if d else None
    return code, d, verdict


class PipelineTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("FAKE_SCENARIO", None)
        os.environ.pop("FAKE_DEVICE_DESC", None)

    def test_full_offload_is_valid_and_complete(self):
        with TempDir() as tmp:
            code, d, v = run(tmp)
            self.assertEqual(code, 0, v)
            self.assertEqual(v["status"], "valid_gpu", v["reasons"])
            self.assertEqual(EXPECTED_FILES - {p.name for p in d.iterdir()}, set())
            meta = json.loads((d / "run.json").read_text())
            self.assertEqual(meta["data_origin"], FICTIVE)
            self.assertEqual(meta["prechecks"]["device"]["selected"], "Vulkan0")
            cmd = (d / "command.txt").read_text()
            for frag in ("-dev Vulkan0", "-ngl 999", "-fa off", "-o json", "-v"):
                self.assertIn(frag, cmd)
            self.assertEqual((d / "exit_code.txt").read_text().strip(), "0")
            self.assertEqual(v["pp"]["avg_ts"], 11111.111)
            self.assertEqual(v["tg"]["avg_ts"], 222.222)

    def test_each_study_gpu_selected_by_its_own_profile(self):
        for mach, desc in (("radeon-pro-w7900", "AMD Radeon PRO W7900 (RADV NAVI31)"),
                           ("arc-pro-b70", "Intel(R) Arc(tm) Pro B70 Graphics (BMG G31)")):
            with TempDir() as tmp:
                code, _, v = run(tmp, mach=mach, desc=desc)
                self.assertEqual((code, v["status"]), (0, "valid_gpu"), (mach, v["reasons"]))

    def test_wrong_gpu_is_blocked(self):
        with TempDir() as tmp:
            code, d, v = run(tmp, mach="arc-pro-b70")  # fake device is an RTX PRO 6000
            self.assertEqual((code, v["status"]), (2, "blocked"))
            self.assertFalse((d / "stdout.json").exists())  # benchmark never started

    def test_invalid_gpu_cases(self):
        for sc, reason in (("partial", "offload_all_layers_offloaded"), ("kv_cpu", "offload_kv_cache_on_selected_device"),
                           ("other_device_buffer", "offload_no_buffer_on_other_device")):
            with TempDir() as tmp:
                code, _, v = run(tmp, scenario=sc)
                self.assertEqual((code, v["status"]), (1, "invalid_gpu"), sc)
                self.assertIn(reason, v["reasons"], sc)

    def test_blocked_cases(self):
        for sc, kw, needle in (("cuda_build", {}, "non-Vulkan"), ("no_vulkan", {}, "no Vulkan device"),
                               ("two_devices", {}, "several"), ("wrong_commit", {}, "pinned"),
                               ("full", {"sha_override": "0" * 64}, "SHA-256")):
            with TempDir() as tmp:
                code, _, v = run(tmp, scenario=sc, **kw)
                self.assertEqual((code, v["status"]), (2, "blocked"), sc)
                self.assertTrue(any(needle in r for r in v["reasons"]), (sc, v["reasons"]))

    def test_failed_cases(self):
        for sc, kw in (("crash", {}), ("no_json", {}), ("missing_tg", {}), ("hang", {"timeout_s": 2})):
            with TempDir() as tmp:
                code, d, v = run(tmp, scenario=sc, **kw)
                self.assertEqual((code, v["status"]), (1, "failed"), (sc, v))
                self.assertTrue((d / "stderr.log").exists())

    def test_main_campaign_config_refused_before_any_run(self):
        with TempDir() as tmp:
            code, d, _ = run(tmp, campaign="main", protocol_status="draft")
            self.assertEqual(code, 2)
            self.assertIsNone(d)

    def test_table_regenerated_from_raw_outputs(self):
        with TempDir() as tmp:
            for sc in ("full", "partial", "crash", "cuda_build"):
                run(tmp, scenario=sc)
            runs = tmp / "runs"
            # verdict.json is not trusted by make_table: tamper with one
            for d in runs.iterdir():
                (d / "verdict.json").write_text('{"status": "valid_gpu"}')
            out = tmp / "results.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(make_table.main(["--runs-dir", str(runs), "--out", str(out)]), 0)
            with open(out, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(sorted(r["status"] for r in rows), ["blocked", "failed", "invalid_gpu", "valid_gpu"])
            self.assertTrue(all(r["data_origin"] == FICTIVE for r in rows))
            valid = next(r for r in rows if r["status"] == "valid_gpu")
            self.assertEqual(float(valid["pp_tokens_per_s_mean"]), 11111.111)
            self.assertEqual(float(valid["tg_tokens_per_s_mean"]), 222.222)
            self.assertEqual(valid["vulkan_device"], "Vulkan0")
            self.assertEqual(valid["layers_offloaded"], "25")
            failed = next(r for r in rows if r["status"] == "failed")
            self.assertEqual(failed["pp_tokens_per_s_mean"], "")
            self.assertEqual(failed["exit_code"], "134")
            with contextlib.redirect_stdout(io.StringIO()):
                make_table.main(["--runs-dir", str(runs), "--out", str(out), "--valid-only"])
            with open(out, encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)


if __name__ == "__main__":
    unittest.main()
