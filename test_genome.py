"""Run with python -m unittest from the repository root."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.numpy import load_file

import genome
from benchmarks.replay import replay

ROOT = Path(__file__).resolve().parent


class GenomeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = genome.load_reader()
        cls.inputs = load_file(ROOT / "examples/cnn3.safetensors")
        cls.answers = json.loads((ROOT / "examples/answers.json").read_text())

    def test_examples(self):
        for balanced, key in [(False, "raw"), (True, "balanced")]:
            scores = genome.infer(self.inputs, reader=self.model, balanced=balanced)
            np.testing.assert_allclose(scores.sum(1), 1, atol=1e-6)
            predicted = [r["activation"] for r in genome.describe(scores)]
            self.assertEqual(predicted, self.answers[key])
            self.assertNotEqual(predicted[0], self.answers["actual"][0])

    def test_summaries(self):
        stats = genome.read_records(self.inputs)
        reference = load_file(ROOT / "benchmarks/cifar100.safetensors")["stats"]
        np.testing.assert_array_equal(stats, reference[:4])
        self.assertEqual(genome.design(stats).shape, (4, 236))
        # Reordering the first layer's output channels preserves every statistic.
        shapes = [t for w in genome.SHAPES for t in (w, (w[0],))]
        tensors = {}
        start = 0
        for i, shape in enumerate(shapes):
            stop = start + np.prod(shape)
            tensors[str(i)] = self.inputs["flat"][:, start:stop].reshape(4, *shape)
            start = stop
        np.testing.assert_array_equal(genome.read_records(tensors), stats)
        for k in ("0", "1"):
            tensors[k] = np.roll(tensors[k], 1, axis=1)
        np.testing.assert_array_equal(genome.read_records(tensors), stats)

    def test_invalid_input(self):
        for invalid in [
            {},
            {"flat": np.zeros((1, 10852))},
            {"stats": np.full((1, 70), np.nan)},
            {"stats": np.zeros((0, 70))},
            {"stats": -np.ones((1, 70))},
        ]:
            with self.assertRaises(ValueError):
                genome.read_records(invalid)
        with self.assertRaises(ValueError):
            genome.read_records({"stats": np.zeros((1, 70))}, balanced=True)

    def test_checksum(self):
        with (
            patch.object(genome, "SHA", "invalid"),
            self.assertRaisesRegex(ValueError, "checksum"),
        ):
            genome.load_reader()

    def test_both_panels(self):
        self.assertEqual(
            replay("cifar10", self.model), {"pooled": 162, "neural": 162, "forest": 159}
        )
        self.assertEqual(
            replay("cifar100", self.model),
            {"pooled": 173, "neural": 170, "forest": 164},
        )


if __name__ == "__main__":
    unittest.main()
