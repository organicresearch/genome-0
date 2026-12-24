"""Unit and property tests for the fixed numerical interface. No downloads."""

import torch, numpy as np, unittest
import genome as g
import check_subjects
from methods import summary
from learn import norm
from design import plan, panels, encode
from pathlib import Path


class Reader(unittest.TestCase):
    def test_linear_quantiles(self):
        np.testing.assert_allclose(
            g.seven(np.array([[0, 2, 4, 6]])), [[3, 5, 0, 1.5, 3, 4.5, 6]]
        )
        np.testing.assert_allclose(
            g.seven(np.array([[0.01, 0.03, -0.01]])),
            [[0.01, 0.0008 / 3, -0.01, 0, 0.01, 0.02, 0.03]],
            atol=1.0e-15,
        )

    def test_precision(self):
        x = np.array([[1.23456, 12345, -0.0000099999994, -0.0, 0.125]])
        np.testing.assert_array_equal(
            g.rounded(x), [[1.235, 12340, -0.00001, 0, 0.125]]
        )
        np.testing.assert_array_equal(g.rounded(g.rounded(x)), g.rounded(x))

    def test_degenerate(self):
        r = g.seven(
            np.array([[0.01, 0.01, 0.01], [0.0, 0.0, 0.0], [1.0e-36, -1.0e-36, 0.0]])
        )
        x = np.tile(r, 10)
        y = g.design(x)
        assert y.shape == (3, 236) and np.isfinite(y).all()
        model = g.load_reader()
        for k, prob in g.predict(x, model).items():
            assert prob.shape == (3, 4) and prob.min() >= 0 and np.isfinite(prob).all()
            np.testing.assert_allclose(prob.sum(1), 1, atol=1.0e-6)
            np.testing.assert_allclose(
                g.predict(x[[2, 1, 0]], model)[k][::-1], prob, atol=1.0e-6
            )

    def test_reject(self):
        for bad in [
            np.zeros((1, 69)),
            np.zeros((0, 70)),
            np.zeros((70,)),
            np.full((2, 70), np.nan),
            np.full((1, 70), np.inf),
            np.full((1, 70), -1),
        ]:
            with self.assertRaises(ValueError):
                g.design(bad)

    def test_split(self):
        d = plan()
        assert encode(d) == Path("locks/design.json").read_bytes()
        assert encode(panels(d)) == Path("locks/panels.json").read_bytes()

    def test_training_normalization(self):
        train = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
        state = norm(train)
        np.testing.assert_array_equal(state["center"], [2.0, 0.0])
        np.testing.assert_allclose(state["mad"], [1.0, 1.0e-7])
        x = g.normalized(np.vstack([train, [1e12, -1e12]]), state)
        np.testing.assert_allclose(
            x[:3, 0], [-np.sqrt(1.5), 0, np.sqrt(1.5)], rtol=1e-6
        )
        np.testing.assert_array_equal(x[3], [6, -6])
        np.testing.assert_array_equal(x[:3], g.normalized(train, state))

    def test_confusion(self):
        y = np.array([0, 1, 2, 3])
        hat = np.array([0, 1, 3, 3])
        rec = summary(y, hat)
        assert rec["accuracy"] == 75 and rec["minimum"] == 0
        self.assertAlmostEqual(rec["macro_f1"], 100 * (2 + 2 / 3) / 4)

    def test_training_isolation(self):
        check_subjects.test()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions disabled")
    torch.set_num_threads(1)
    unittest.main()
