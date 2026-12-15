"""Unit checks for paired L8 analysis and archive integrity. No model training or data needed."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from Diagnostics.diag_long_pairs import K4, T4, aggregate, archive, paired, verify_archive
from Experiments.train_long_pairs import sha


class LongPairsTest(unittest.TestCase):
    def test_pairing_and_new_seeds(self):
        stats = paired({2: {T4: 20, K4: 24}, 0: {T4: 1, K4: 0}, 1: {T4: 5, K4: 8}})
        self.assertEqual(stats["delta_by_seed"], [-1, 3, 4])
        self.assertEqual(stats["delta_seeds12"], 3.5)
        self.assertEqual(stats["delta"], 2)
        self.assertAlmostEqual(stats["paired_sd"], math.sqrt(7))
        self.assertEqual(stats["sign_flip_p"], 0.5)
        self.assertLess(stats["t95"][0], 0)
        self.assertGreater(stats["t95"][1], 0)

    def test_sign_flip_and_incomplete_runs(self):
        rows = {seed: {T4: 1.0, K4: 1.1} for seed in range(3)}
        self.assertEqual(paired(rows)["sign_flip_p"], 0.25)
        rows[2][K4] = float("nan")
        with self.assertRaises(ValueError):
            paired(rows)
        del rows[2][K4]
        with self.assertRaises(ValueError):
            paired(rows)
        del rows[2]
        with self.assertRaises(ValueError):
            paired(rows)

    def test_cost_is_ratio_of_means(self):
        rows = {s: {T4: {"shift_add_per_syn": x}, K4: {"shift_add_per_syn": 0.25}}
                for s, x in enumerate([0.25, 0.5, 0.75])}
        self.assertEqual(aggregate(rows)["saving_pct"], 50.0)

    def test_archive_verifies_existing_and_rejects_changes(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            src = root / "sample.txt"
            src.write_bytes(b"original")
            info = archive({"arm/sample.txt": src}, root)
            dest = root / info["file"]
            self.assertEqual(info["sha256"], sha(dest))
            self.assertEqual(verify_archive(dest), 1)
            self.assertEqual(archive({"arm/sample.txt": src}, root), info)
            src.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                archive({"arm/sample.txt": src}, root)
            self.assertEqual(info["sha256"], sha(dest))
            with ZipFile(dest, "a") as bundle:
                bundle.writestr("unexpected", b"extra")
            with self.assertRaises(ValueError):
                verify_archive(dest)
