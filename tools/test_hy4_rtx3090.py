"""Tests for the opt-in single-card Hy4.1 configuration."""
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

    def test_no_overwrite(self):
        original = json.dumps(self.source)
        self.out.write_text(original)
        result = subprocess.run([sys.executable, rtx3090.__file__, self.out, self.out], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.out.read_text(), original)
