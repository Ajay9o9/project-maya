"""Tests for the opt-in single-card Hy4.1 configuration."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.hy4 import rtx3090


class ConfigTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "fast.json"
        self.source = dict(installer={"hy4_quant": "41-maya-m"}, gpu=[0],
                           args=["--pack", "/model", "--dfly2", "--kv", "auto", "--chunk", "256"],
                           env={"HY4_HOT": "0", "CUSTOM": "ok"})

    def test_cpu_vision(self):
        cfg = rtx3090.configure(self.source, self.out, vision_cpu=True)
        self.assertEqual(cfg["env"]["HY4_VISION_CPU"], "1")
        self.assertEqual(cfg["args"][cfg["args"].index("--vision") + 1], "on")
        self.assertNotIn("--vision", self.source["args"])
        self.assertNotIn("HY4_VISION_CPU", rtx3090.configure(self.source, self.out)["env"])
        src = dict(self.source, args=self.source["args"] + ["--vision", "on"])
        self.assertEqual(rtx3090.configure(src, self.out, vision_cpu=True)["args"].count("--vision"), 1)
        with self.assertRaisesRegex(ValueError, "vision off"):
            rtx3090.configure(dict(self.source, args=self.source["args"] + ["--vision", "off"]),
                             self.out, vision_cpu=True)

    def test_isolated(self):
        cfg = rtx3090.configure(self.source, self.out)
        self.assertEqual(self.source["env"]["HY4_HOT"], "0")
        self.assertEqual(self.source["args"][-1], "256")
        self.assertEqual(cfg["env"]["CUSTOM"], "ok")
        self.assertEqual(cfg["env"]["HY4_HOT_SWAPS"], "0")
        self.assertEqual(Path(cfg["env"]["HY4_HOT_FILE"]), self.out.with_suffix(".hot.bin"))
        self.assertEqual(Path(cfg["env"]["HY4_HOT_SEED"]), rtx3090.SEED)
        for key, value in [("--kv", "q8"), ("--chunk", "1024"), ("--max-context", "262144"),
                           ("--vram-experts", "0.1640625")]:
            self.assertEqual(cfg["args"].count(key), 1)
            self.assertEqual(cfg["args"][cfg["args"].index(key) + 1], value)

    def test_first_experts(self):
        cfg = rtx3090.configure(self.source, self.out, ranked=False)
        self.assertEqual(cfg["env"]["HY4_HOT"], "0")
        self.assertNotIn("HY4_HOT_SEED", cfg["env"])
        self.assertEqual(cfg["args"][cfg["args"].index("--draft-floor") + 1], "0.90")

    def test_reject_incompatible(self):
        for change in ({"gpu": [0, 1]}, {"installer": {}}, {"backend": "hip"},
                       {"args": self.source["args"] + ["--profile", "a.bin"]}):
            with self.assertRaises(ValueError):
                rtx3090.configure(dict(self.source, **change), self.out)
        self.out.with_suffix(".hot.bin").touch()
        with self.assertRaises(ValueError):
            rtx3090.configure(self.source, self.out)

    def test_parallel_index_opt_in(self):
        cfg = rtx3090.configure(self.source, self.out)
        self.assertNotIn("HY4_IX_PARALLEL", cfg["env"])
        fast = rtx3090.configure(self.source, self.out, parallel_index=True)
        self.assertEqual(fast["env"].pop("HY4_IX_PARALLEL"), "1")
        self.assertEqual(fast, cfg)

    def test_windowed_cli(self):
        src = self.out.with_name("source.json")
        src.write_text(json.dumps(self.source))
        cmd = [sys.executable, rtx3090.__file__, str(src), str(self.out), "--placement", "windowed", "--adaptive",
               "--parallel-index"]
        conflict = subprocess.run(cmd + ["--seed", str(rtx3090.SEED)], capture_output=True)
        self.assertNotEqual(conflict.returncode, 0)
        self.assertFalse(self.out.exists())
        subprocess.run(cmd, check=True)
        env = json.loads(self.out.read_text())["env"]
        self.assertEqual(Path(env["HY4_HOT_SEED"]), rtx3090.WINDOWED)
        self.assertEqual(env["HY4_IX_PARALLEL"], "1")
        self.assertEqual(env["HY4_LEND_ADAPT"], "1")
        self.assertEqual(hashlib.sha256(rtx3090.WINDOWED.read_bytes()).hexdigest(),
                         "88c8511576be201941ec4c1d91bc2c0186c3d8a7d7fc98d26984cb83fdc693e9")

    def test_calibrated_cli(self):
        src = self.out.with_name("source.json")
        src.write_text(json.dumps(self.source))
        cmd = [sys.executable, rtx3090.__file__, str(src), str(self.out), "--placement", "calibrated", "--lend"]
        subprocess.run(cmd, check=True)
        env = json.loads(self.out.read_text())["env"]
        self.assertEqual(Path(env["HY4_HOT_SEED"]), rtx3090.CALIBRATED)
        self.assertEqual(env["HY4_LEND"], "1")
        self.assertEqual(env["HY4_LEND_DFLY"], "1")
        self.assertEqual(env["HY4_LEND_ASYNC"], "0")
        self.assertNotIn("HY4_LEND", self.source["env"])

    def test_lend_requires_compatible_layout(self):
        for var in ("HY4_KV_GROW", "HY4_PSTREAM"):
            with self.assertRaises(ValueError):
                rtx3090.configure(dict(self.source, env={var: "1"}), self.out, lend=True)
        with self.assertRaises(ValueError):
            rtx3090.configure(self.source, self.out, ranked=False, lend=True)

    def test_adaptive_cli(self):
        src = self.out.with_name("source.json")
        src.write_text(json.dumps(self.source))
        subprocess.run([sys.executable, rtx3090.__file__, str(src), str(self.out), "--placement",
                        "calibrated", "--adaptive", "--cpu-pipeline", "--warm-cache"], check=True)
        config = json.loads(self.out.read_text())
        env = config["env"]
        self.assertEqual(Path(env["HY4_HOT_SEED"]), rtx3090.CALIBRATED)
        for key in ("HY4_LEND", "HY4_LEND_DFLY", "HY4_KV_GROW", "HY4_LEND_SPLIT",
                    "HY4_LEND_PACK", "HY4_LEND_ADAPT", "HY4_LANE_PIPE"):
            self.assertEqual(env[key], "1")
        for key in ("HY4_LEND_ASYNC", "HY4_HOT_SWAPS", "HY4_HOT_LEARN", "HY4_Q4X"):
            self.assertEqual(env[key], "0")
        self.assertEqual(env["HY4_LANE_WARM_SYNC"], "3")
        self.assertEqual(env["HY4_LANE_STAGE_SLOTS"], "64")
        self.assertEqual(env["HY4_ENGRAM_ODIRECT"], "1")
        self.assertEqual(env["CUSTOM"], "ok")
        self.assertEqual(config["args"][config["args"].index("--kv") + 1], "q8")
        self.assertEqual(config["args"][config["args"].index("--max-context") + 1], "262144")
        self.assertEqual(json.loads(src.read_text()), self.source)

    def test_optional_flags_stay_off(self):
        for lend in (True, False):
            env = rtx3090.configure(self.source, self.out, lend=lend)["env"]
            for key in ("HY4_LEND_PACK", "HY4_LEND_ADAPT", "HY4_KV_GROW", "HY4_LEND_SPLIT",
                        "HY4_LANE_PIPE", "HY4_LANE_WARM_SYNC", "HY4_LANE_STAGE_SLOTS", "HY4_ENGRAM_ODIRECT"):
                self.assertNotIn(key, env)

    def test_incompatible_adaptive_flags(self):
        for flag in ("adaptive", "warm_cache"):
            with self.assertRaises(ValueError):
                rtx3090.configure(self.source, self.out, ranked=False, **{flag: True})
        for flag, key in (("adaptive", "HY4_PSTREAM"), ("adaptive", "HY4_DFLY_DUMP"),
                          ("cpu_pipeline", "HY4_LANE_SMALL_FAST"), ("cpu_pipeline", "HY4_LANE_WAVE"),
                          ("cpu_pipeline", "HY4_PROF"), ("warm_cache", "HY4_LANE_WARM"),
                          ("warm_cache", "HY4_PIN_EXPERTS"), ("warm_cache", "HY4_EG_POPULATE"),
                          ("warm_cache", "HY4_NO_WARMUP")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rtx3090.configure(dict(self.source, env={key: "1"}), self.out, **{flag: True})
        for key in ("--pin-experts", "--pin-engram"):
            with self.assertRaises(ValueError):
                rtx3090.configure(dict(self.source, args=self.source["args"] + [key]), self.out, warm_cache=True)

    def test_warm_cache_does_not_require_the_adaptive_scheduler(self):
        warm = rtx3090.configure(self.source, self.out, warm_cache=True)
        self.assertEqual(warm["env"]["HY4_HOT_SWAPS"], "0")
        self.assertEqual(warm["env"]["HY4_LANE_WARM_SYNC"], "3")
        self.assertNotIn("HY4_LEND", warm["env"])
        self.assertNotIn("HY4_LANE_STAGE_SLOTS", self.source["env"])

    def test_overlap_engram(self):
        cfg = rtx3090.configure(self.source, self.out, overlap_engram=True)
        self.assertEqual(cfg["env"]["HY4_ENGRAM_ODIRECT"], "1")
        self.assertEqual(cfg["env"]["HY4_EG_PREFILL"], "1")
        self.assertNotIn("HY4_LANE_WARM_SYNC", cfg["env"])
        self.assertNotIn("HY4_EG_PREFILL", rtx3090.configure(self.source, self.out, warm_cache=True)["env"])
        for key in ("HY4_EG_POPULATE", "HY4_PIN_ENGRAM", "HY4_PSTREAM", "HY4_EG_SERIAL", "HY4_PROF", "HY4_EG_ASYNC"):
            env = dict(self.source["env"], **{key: "0" if key == "HY4_EG_ASYNC" else "1"})
            with self.assertRaises(ValueError):
                rtx3090.configure(dict(self.source, env=env), self.out, overlap_engram=True)
        with self.assertRaises(ValueError):
            rtx3090.configure(dict(self.source, args=self.source["args"] + ["--pin-engram"]), self.out,
                              overlap_engram=True)

    def test_direct_load(self):
        cfg = rtx3090.configure(self.source, self.out, direct_load=True)
        self.assertEqual(cfg["env"]["HY4_LOAD_DIRECT"], "1")
        self.assertNotIn("HY4_LOAD_DIRECT", self.source["env"])
        self.assertNotIn("HY4_LOAD_DIRECT", rtx3090.configure(self.source, self.out, warm_cache=True)["env"])
        self.assertNotIn("HY4_LANE_WARM_SYNC", cfg["env"])
        with self.assertRaises(ValueError):
            rtx3090.configure(dict(self.source, args=self.source["args"] + ["--pin-experts"]), self.out,
                              direct_load=True)
        with self.assertRaises(ValueError):
            rtx3090.configure(dict(self.source, env={"HY4_PIN_EXPERTS": "1"}), self.out, direct_load=True)

    def test_reader_and_host_overrides(self):
        src = self.out.with_name("source.json")
        src.write_text(json.dumps(self.source))
        subprocess.run([sys.executable, rtx3090.__file__, src, self.out, "--placement", "calibrated",
                        "--adaptive", "--cpu-pipeline", "--warm-cache", "--direct-load", "--overlap-engram",
                        "--engram-threads", "16", "--host-stage-slots", "32", "--scale-index"], check=True)
        config = json.loads(self.out.read_text())
        env = config["env"]
        self.assertEqual(env["HY4_EG_THREADS"], "16")
        self.assertEqual(env["HY4_ENGRAM_SCALE_INDEX"], "1")
        self.assertEqual(env["HY4_LANE_STAGE_SLOTS"], "32")
        self.assertEqual(env["HY4_LANE_WARM_SYNC"], "3")
        self.assertEqual(config["args"][config["args"].index("--vram-experts") + 1], "0.1640625")
        self.assertEqual(json.loads(src.read_text()), self.source)

    def test_reader_and_host_limits(self):
        for n in (1, 64):
            cfg = rtx3090.configure(self.source, self.out, engram_threads=n)
            self.assertEqual(cfg["env"]["HY4_EG_THREADS"], str(n))
            self.assertNotIn("HY4_LANE_STAGE_SLOTS", cfg["env"])
        for n in (32, 64, 128):
            cfg = rtx3090.configure(self.source, self.out, host_stage_slots=n)
            self.assertEqual(cfg["env"]["HY4_LANE_STAGE_SLOTS"], str(n))
            self.assertNotIn("HY4_EG_THREADS", cfg["env"])
        for key, invalid in [("engram_threads", [0, 65, -1, True, 1.5]),
                             ("host_stage_slots", [0, 16, 33, 64.0, 129])]:
            for n in invalid:
                with self.subTest(key=key, value=n), self.assertRaises(ValueError):
                    rtx3090.configure(self.source, self.out, **{key: n})
        for key in ("HY4_FETCH", "HY4_PSTREAM"):
            cfg = dict(self.source, env={key: "1"})
            with self.assertRaises(ValueError):
                rtx3090.configure(cfg, self.out, host_stage_slots=32)

    def test_scale_index(self):
        base = rtx3090.configure(self.source, self.out)
        self.assertNotIn("HY4_ENGRAM_SCALE_INDEX", base["env"])
        cfg = rtx3090.configure(self.source, self.out, scale_index=True)
        self.assertEqual(cfg["env"]["HY4_ENGRAM_SCALE_INDEX"], "1")
        self.assertEqual(cfg["env"]["HY4_ENGRAM_ODIRECT"], "1")
        self.assertNotIn("HY4_ENGRAM_SCALE_INDEX", self.source.get("env", {}))
        for flag in ("HY4_PIN_ENGRAM", "HY4_EG_POPULATE"):
            bad = dict(self.source, env={flag: "1"})
            with self.assertRaisesRegex(ValueError, "scale index"):
                rtx3090.configure(bad, self.out, scale_index=True)
        bad = dict(self.source, args=self.source["args"] + ["--pin-engram"])
        with self.assertRaisesRegex(ValueError, "scale index"):
            rtx3090.configure(bad, self.out, scale_index=True)


    def test_existing_reader_and_host_settings(self):
        self.source["env"].update(HY4_EG_THREADS="12", HY4_LANE_STAGE_SLOTS="32")
        cfg = rtx3090.configure(self.source, self.out)
        self.assertEqual(cfg["env"]["HY4_EG_THREADS"], "12")
        self.assertEqual(cfg["env"]["HY4_LANE_STAGE_SLOTS"], "32")

    def test_no_overwrite(self):
        original = json.dumps(self.source)
        self.out.write_text(original)
        result = subprocess.run([sys.executable, rtx3090.__file__, self.out, self.out], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.out.read_text(), original)
