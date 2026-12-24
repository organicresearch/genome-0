"""Offline inference check on the actual 1,400 anonymous subject checkpoints."""

from pathlib import Path
import csv, hashlib, json
import numpy as np
import torch
import genome as g
from vote import targets, primary_file


def run():
    torch.set_num_threads(1)
    model = g.load_reader()
    max_error = 0.0
    counts = {}
    for split in ("development", "evaluation"):
        # Start with the 10,853 raw coefficients, not the stored features.
        x = targets(split)
        with np.load("inputs/blind/" + split + ".npz", allow_pickle=False) as data:
            w = data["flat"]
        assert w.shape == (len(x), 10853)
        lengths = [int(d) for shape in g.SHAPES for d in (np.prod(shape), shape[0])]
        pieces = np.split(w, np.cumsum(lengths)[:-1], axis=1)
        features = np.concatenate([g.seven(a) for a in pieces], axis=1)
        np.testing.assert_array_equal(g.rounded(features), x)
        probs = g.predict(x, model)
        stored = primary_file(split)
        assert set(stored) == set(probs)
        for arm, p in probs.items():
            np.testing.assert_allclose(p, stored[arm], atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(p.argmax(1), stored[arm].argmax(1))
            max_error = max(max_error, float(np.abs(stored[arm] - p).max()))
        np.testing.assert_allclose(
            probs["pooled"], 0.5 * (probs["forest"] + probs["neural"]), atol=1e-7
        )
        # Compare the unblinded rows with the frozen forecasts after inference.
        if split == "evaluation":
            with np.load("outputs/truth/evaluation.npz", allow_pickle=False) as d:
                a = d["a"]
                q = d["q"]
                roles = d["role"]
            with open("analysis/primary-cases.csv") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == len(a)
            for j, r in enumerate(rows):
                assert (
                    r["activation"] == g.CLASSES[a[j]]
                    and r["quartet"] == q[j]
                    and r["role"] == roles[j]
                )
                for arm, col in [
                    ("pooled", "genome"),
                    ("forest", "forest"),
                    ("neural", "neural"),
                ]:
                    assert r[col] == g.CLASSES[probs[arm][j].argmax()]
            counts = {
                k: int(((v.argmax(1) == a) & (roles == "confirm")).sum())
                for k, v in probs.items()
            }
            assert counts == {"neural": 764, "forest": 735, "pooled": 775}
    print(
        json.dumps(
            dict(
                checkpoints=1400,
                branches=3,
                correct=counts,
                max_absolute_difference=max_error,
            )
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    run()
