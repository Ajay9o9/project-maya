"""Tests for the Hy4.1-Flash CPU/GPU placement calibration utility."""
from pathlib import Path
import tempfile
import unittest

from tools.hy4 import hy41_seed as seed, rtx3090


class SeedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.start = self.folder / "warm.bin"
        self.final = self.folder / "end.bin"
        self.output = self.folder / "custom.bin"
        self.warm = ([0] * 512) + ([1] * 16 + [0] * 496) * 41
        self.added = ([0] * 512) + ([0] * 16 + [3] * 16 + [0] * 480) * 41
        self.end = [x + y for x, y in zip(self.warm, self.added)]
        self.start.write_bytes(seed.COUNTS.pack(*self.warm))
        self.final.write_bytes(seed.COUNTS.pack(*self.end))

    def test_normalize_excluding_warmup(self):
        raw, rows = seed.build_seed(self.final, start=self.start, prior_weight=0)
        self.assertEqual(rows, 3)
        self.output.write_bytes(raw)
        scores = seed.load_seed(self.output)
        self.assertEqual(scores[:528], (0.0,) * 528)
        self.assertEqual(scores[528:544], (1024.0,) * 16)
        self.assertEqual(sum(scores), 1024 * 41 * 16)

    def test_mix_and_config(self):
        raw, rows = seed.build_seed(self.final)
        self.assertEqual(rows, 4)
        self.output.write_bytes(raw)
        scores = seed.load_seed(self.output)
        self.assertAlmostEqual(sum(scores), 1024 * 41 * 16, delta=0.1)
        self.assertGreater(scores[528], scores[512])
        cfg = dict(installer={"hy4_quant": "41-maya-m"}, gpu=[0], args=["--pack", "/model", "--dfly2"])
        out = self.folder / "run.json"
        self.assertEqual(rtx3090.configure(cfg, out, seed=self.output)["env"]["HY4_HOT_SEED"], str(self.output))
        with self.assertRaises(ValueError):
            rtx3090.configure(cfg, out, ranked=False, seed=self.output)
        with self.assertRaises(ValueError):
            rtx3090.configure(cfg, out, seed=self.final)

    def test_reject_bad_counts_or_weight(self):
        for w in (-0.01, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                seed.build_seed(self.final, prior_weight=w)
        with self.assertRaises(ValueError):
            seed.build_seed(self.start, start=self.final)
        with self.assertRaises(ValueError):
            seed.build_seed(self.final, start=self.final)
        for ix in (0, 777):
            data = self.end[:]
            data[ix] += 1
            self.final.write_bytes(seed.COUNTS.pack(*data))
            with self.assertRaises(ValueError):
                seed.build_seed(self.final)
        self.final.write_bytes(b"short")
        with self.assertRaises(ValueError):
            seed.build_seed(self.final)

    def test_reject_bad_seed(self):
        for v in (-1, float("nan"), float("inf"), 0):
            raw = seed.SCORES.pack(*([v] * (42 * 512)))
            self.output.write_bytes(seed.HEADER + raw)
            with self.assertRaises(ValueError):
                seed.load_seed(self.output)
        for extra in (b"", b"xx"):
            self.output.write_bytes(seed.HEADER + raw[:-1] + extra)
            with self.assertRaises(ValueError):
                seed.load_seed(self.output)
