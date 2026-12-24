"""Check the new results against immutable expectations. No external services."""

import json
from collections import Counter

import numpy as np

from assemble import BASE, sha, source, stems

D = BASE / "reconstructed"


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    c = json.loads((D / "counts.json").read_text())
    expected = json.loads((BASE / "expected/counts.json").read_text())
    assert c == expected
    d = np.load(D / "fit.npz")
    assert c["X"] == sha(d["x"]) and c["Y"] == sha(d["y"])
    assert c["classes"] == np.bincount(d["y"]).tolist()
    assert d["x"].shape == (121240, 70) and len(set(d["group"])) == 13864
    assert c["slots"] == 399386 and c["linked"] == 13740
    totals = Counter()
    sums = []
    for k in stems:
        m, x = source(k)
        v = c["sources"][k]
        status = Counter(v["status"])
        totals.update(status)
        n = sum(status.values())
        a = status["missing"]
        b = status["nonfinite"]
        e = status["extreme"]
        idx = n - a - b - e - (1280 if k == "cifar-large" else 0)
        assert idx == m["total"] == len(x) and n == 26 * len(m["rows"])
        sums.append([n, a, b, e, idx, status["fit"]])
        if k == "cifar-large":
            v0 = json.loads((BASE / "expected/splits.json").read_text())
            assert m["split"]["input"] == v0
    assert np.array_equal(np.sum(sums, axis=0), [399386, 26, 3753, 21415, 372912, 121240])
    for panel in ("cifar100", "cifar10"):
        a = np.load(D / (panel + ".npz"))
        correct = {k: int(sum(a[k].argmax(1) == a["truth"])) for k in ("release", "refit")}
        assert correct["release"] == (173 if panel == "cifar100" else 162)
        assert np.array_equal(np.bincount(a["truth"]), [50] * 4)
        print(panel, correct)
    print("PASS. Training arrays, raw census totals, split hashes and release counts.")


if __name__ == "__main__":
    check()
