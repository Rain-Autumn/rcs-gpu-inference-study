# SPDX-License-Identifier: Apache-2.0
"""Unit tests: config validation, device selection, offload parsing (fictive and real logs)."""

import copy
import json
import sys
import tomllib
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcsgpu import analyze, config, envinfo, offload  # noqa: E402
from tests.helpers import REPO  # noqa: E402

PILOT = REPO / "configs" / "pilot-vulkan-qwen2.5-0.5b-q4km.toml"
REAL = REPO / "tests" / "fixtures" / "real-nonvulkan"


def load(p):
    with open(p, "rb") as f:
        return tomllib.load(f)


class ConfigTests(unittest.TestCase):
    def test_pilot_config_valid(self):
        c = config.validate_config(load(PILOT))
        self.assertEqual(c["campaign"], "pilot")
        self.assertEqual(c["engine"]["commit"], "171527522610996f5f0acf12334e185156ca8f44")

    def test_bench_args_are_from_config_only(self):
        args = config.bench_args(load(PILOT), "Vulkan0")
        self.assertEqual(args, ["-m", "models/qwen2.5-0.5b-instruct-q4_k_m.gguf", "-p", "512", "-n", "128",
                                "-r", "5", "-b", "2048", "-ub", "512", "-t", "8", "-ngl", "999", "-fa", "off",
                                "-ctk", "f16", "-ctv", "f16", "-dev", "Vulkan0", "-o", "json", "-v"])

    def test_non_vulkan_backend_refused(self):
        for b in ("cuda", "hip", "rocm", "sycl", "cpu", "auto"):
            c = load(PILOT)
            c["engine"]["backend"] = b
            with self.assertRaises(config.ConfigError, msg=b):
                config.validate_config(c)

    def test_main_campaign_refused_while_draft(self):
        with self.assertRaises(config.ConfigError):
            config.validate_config(load(REPO / "configs" / "main-campaign.TEMPLATE.toml"))

    def test_bad_values_refused(self):
        cases = [("engine", "commit", "1715275"), ("model", "sha256", "abc"), ("bench", "n_gpu_layers", 0),
                 ("bench", "n_gen", 0), ("bench", "flash_attn", "maybe"), ("model", "file", "/abs/x.gguf")]
        for sect, key, val in cases:
            c = copy.deepcopy(load(PILOT))
            c[sect][key] = val
            with self.assertRaises(config.ConfigError, msg=f"{sect}.{key}={val}"):
                config.validate_config(c)

    def test_three_machine_files_valid_and_fixed(self):
        for mid, gpu in config.STUDY_GPUS.items():
            m = config.validate_machine(load(REPO / "configs" / "machines" / f"{mid}.toml"))
            self.assertEqual(m["gpu_model"], gpu)
        m = load(REPO / "configs" / "machines" / "rtx-pro-6000.toml")
        m["machine_id"], m["gpu_model"] = "rtx-5090", "NVIDIA GeForce RTX 5090"
        with self.assertRaises(config.ConfigError):
            config.validate_machine(m)


class DeviceTests(unittest.TestCase):
    LIST = ("Available devices:\n"
            "  Vulkan0: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (97887 MiB, 96000 MiB free)\n"
            "  Vulkan1: AMD Radeon PRO W7900 (RADV NAVI31) (49136 MiB, 48000 MiB free)\n"
            "  Vulkan2: Intel(R) Arc(tm) Pro B70 Graphics (BMG G31) (32656 MiB, 32000 MiB free)\n")

    def test_regexes_of_machine_files_match_expected_names(self):
        devs = offload.parse_list_devices(self.LIST)
        self.assertEqual([d["backend"] for d in devs], ["vulkan"] * 3)
        for mid, name in (("rtx-pro-6000", "Vulkan0"), ("radeon-pro-w7900", "Vulkan1"), ("arc-pro-b70", "Vulkan2")):
            rx = load(REPO / "configs" / "machines" / f"{mid}.toml")["expected_vulkan_device_regex"]
            sel = offload.select_device(devs, rx)
            self.assertTrue(sel["ok"], sel["reason"])
            self.assertEqual(sel["device"]["name"], name)

    def test_generic_intel_name_not_matched(self):
        devs = offload.parse_list_devices("  Vulkan0: Intel(R) Graphics (BMG G31) (32656 MiB, 32000 MiB free)\n")
        self.assertFalse(offload.select_device(devs, "Arc.{0,8}Pro B70")["ok"])

    def test_no_fallback_cases(self):
        real = (REAL / "stderr-excerpt.log").read_text()  # not a device list
        self.assertEqual(offload.parse_list_devices(real), [])
        cuda = offload.parse_list_devices("  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8187 MiB, 7096 MiB free)\n")
        self.assertEqual(cuda[0]["backend"], "cuda")
        self.assertIn("non-Vulkan", offload.select_device(cuda, "RTX")["reason"])
        self.assertIn("no Vulkan device", offload.select_device([], "RTX")["reason"])
        two = offload.parse_list_devices("  Vulkan0: AMD Radeon PRO W7900 (1 MiB, 1 MiB free)\n"
                                         "  Vulkan1: AMD Radeon PRO W7900 (1 MiB, 1 MiB free)\n")
        self.assertIn("several", offload.select_device(two, "W7900")["reason"])
        self.assertTrue(offload.select_device(two, "W7900", "Vulkan1")["ok"])


class OffloadTests(unittest.TestCase):
    def test_real_cuda_log_parsed(self):
        off = offload.parse_offload((REAL / "stderr-excerpt.log").read_text())
        self.assertEqual((off["layers_offloaded"], off["layers_total"]), (25, 25))
        self.assertIn("CUDA0", off["model_buffers"])
        self.assertIn("CPU_Mapped", off["model_buffers"])
        self.assertEqual(off["kv_buffers"]["CUDA0"], 6 * offload.MIB)  # largest KV kept
        ck = offload.offload_checks(off, "CUDA0")
        self.assertTrue(ck["ok"], ck)
        self.assertFalse(offload.offload_checks(off, "Vulkan0")["ok"])  # CUDA buffers are not Vulkan0

    def test_partial_and_misplaced(self):
        log = ("load_tensors: offloaded 10/25 layers to GPU\n"
               "load_tensors:      Vulkan0 model buffer size =   100.00 MiB\n"
               "llama_kv_cache:        CPU KV buffer size =    12.00 MiB\n")
        ck = offload.offload_checks(offload.parse_offload(log), "Vulkan0")
        self.assertFalse(ck["checks"]["all_layers_offloaded"])
        self.assertFalse(ck["checks"]["kv_cache_on_selected_device"])
        self.assertTrue(offload.is_device_buffer("Vulkan0"))
        self.assertFalse(offload.is_device_buffer("Vulkan_Host"))
        self.assertFalse(offload.buffer_on("Vulkan10", "Vulkan1"))

    def test_real_json_classified(self):
        entries = analyze.parse_bench_json((REAL / "stdout.json").read_text())
        kinds = [analyze.classify(e) for e in entries]
        self.assertEqual(kinds, ["pp", "tg"])
        self.assertEqual(entries[0]["backends"], "CUDA")
        self.assertEqual(entries[0]["build_commit"], "1715275")


class RedactionTests(unittest.TestCase):
    def test_identifiers_redacted(self):
        r = envinfo.Redactor(extra={"username": {"alice"}, "home_directory": {"/home/alice"}})
        out = r("model /home/alice/m.gguf by alice deviceUUID = 32a0f2e6-1111-2222-3333-444455556666 "
                "GPU-0a1b2c3d-0000-1111-2222-333344445555 mac 00:11:22:33:44:55")
        self.assertNotIn("alice", out)
        self.assertNotIn("32a0f2e6", out)
        self.assertNotIn("0a1b2c3d", out)
        self.assertNotIn("00:11:22", out)
        self.assertGreaterEqual(r.counts["uuid"], 2)

    def test_vulkaninfo_summary_parse(self):
        txt = ("Devices:\n========\nGPU0:\n\tapiVersion = 1.4.311\n\tdeviceName = AMD Radeon PRO W7900 (RADV NAVI31)\n"
               "\tdriverName = radv\n\tdriverInfo = Mesa 25.2.0\nGPU1:\n\tdeviceName = llvmpipe\n")
        g = envinfo.parse_vulkaninfo_summary(txt)
        self.assertEqual(g[0]["driverInfo"], "Mesa 25.2.0")
        self.assertEqual(g[1]["deviceName"], "llvmpipe")


if __name__ == "__main__":
    unittest.main()
