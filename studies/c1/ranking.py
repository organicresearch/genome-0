"""Rank the 12 prespecified standalone families on the first half of development.
No evaluation identity files are read here. Fixed repeat counts, no best-seed selection.
"""

from pathlib import Path
import numpy as np
from design import SEEDS
from methods import truth, read_json, verified, write_json


def saved(folder, tag, field):
    j = Path("stats") / folder / (tag + ".json")
    a = verified(j.with_suffix(".npz"), read_json(j)["sha"])[field]
    assert a.shape == (1400, 4)
    return a


def series(n, d, method):
    head = f"{n}-{d}"
    if method in ("svm", "logit"):
        return saved("classical", head + "-" + method, "scores")[None]

    def one(s):
        if method == "mlp":
            return saved("readers", f"{head}-{s}", "mlp")
        if method in ("refit", "neural") or method == "et" and d == 236:
            return saved(
                "readers",
                f"{n}-combo-{s}",
                {"refit": "pooled", "neural": "neural", "et": "forest"}[method],
            )
        return saved("classical", f"{head}-{method}-{s}", "scores")

    return np.stack([one(s) for s in SEEDS])


def candidates():
    for d in [70, 236]:
        for label in ["logit", "svm", "rbf", "et", "boost", "mlp"]:
            yield d, label


def compute():
    dev = truth("development")
    y = dev["a"]
    m = dev["role"] == "temperature"
    assert len(y) == 240 and m.sum() == 120
    rows = []
    for d, method in candidates():
        a = series(121240, d, method)[:, :240][:, m]
        hits = (a.argmax(-1) == y[m]).sum(1)
        rows.append(
            dict(
                id=f"{d}-{method}",
                d=d,
                method=method,
                hits=hits,
                accuracy=float(hits.mean() / m.sum()),
            )
        )
    order = sorted(rows, key=lambda r: (-r["accuracy"], r["id"]))
    write_json(
        "locks/ranking.json", dict(n=int(m.sum()), selected=order[0]["id"], order=order)
    )
    print([(r["id"], round(r["accuracy"], 4)) for r in order])


if __name__ == "__main__":
    compute()
