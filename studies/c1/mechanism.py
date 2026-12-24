"""Exploratory within-start and within-time contrasts, with task-clustered uncertainty."""

import numpy as np
from scipy.stats import t
from methods import ci, csvout
from quality import index, data
from design import CLASSES


def cluster(x, y, groups):
    # Cluster scores of a saturated optimizer x initialization interaction model.
    n, p = x.shape
    names, g = np.unique(groups, return_inverse=True)
    assert np.linalg.matrix_rank(x) == p and len(names) > p
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    meat = np.zeros((len(names), p, y.shape[1]))
    np.add.at(meat, g, x[:, :, None] * residual[:, None, :])
    scores = np.einsum("jk,nkp->njp", bread, meat)
    small = (n - 1) / (n - p) * len(names) / (len(names) - 1)
    se = np.sqrt(small * (scores**2).sum(0))
    half = t.ppf(0.975, len(names) - 1) * se
    return beta, se, beta - half, beta + half


def main():
    r = data()
    raw = r["raw"].reshape(-1, 10, 7)
    diff = abs(raw - raw[r["initial_row"]])
    arr = np.stack(
        [
            r["correct"] * 100.0,
            r["score"],
            r["probe"][:, :, 2].mean(1) * 100.0,
            diff[:, ::2, 0].mean(1),
            diff[:, ::2, 1].mean(1),
            diff[:, 1::2, 0].mean(1),
            diff[:, 1::2, 1].mean(1),
            r["probe"][:, :, 1].mean(1) ** 0.5,
        ],
        1,
    )
    labels = [
        "recovery",
        "validation",
        "small-slope",
        "abs-weight-mean",
        "abs-weight-var",
        "abs-bias-mean",
        "abs-bias-var",
        "hidden-rms",
    ]
    base = index(r, r["primary"] & (r["epoch"] == 15)).reshape(-1, 4)
    ix = base[:, 0]
    init = r["init"][ix]
    x = np.column_stack(
        [
            np.ones(len(ix)),
            r["sgd"][ix],
            *[init == i for i in range(1, 4)],
            *[(init == i) * r["sgd"][ix] for i in range(1, 4)],
            r["drop"][ix],
            r["wd"][ix],
            r["domain"][ix] == "draw",
        ]
    ).astype(float)
    terms = "intercept sgd ku xn xu ku_x_sgd xn_x_sgd xu_x_sgd dropout high_decay draw".split()
    groups = r["task"][ix]
    assert set(np.unique(init)) == set(range(4))
    effects = []
    drifts = []
    prev = None
    for e in (0, 1, 5, 10, 15):
        ids = index(r, r["primary"] & (r["epoch"] == e)).reshape(-1, 4)
        assert (r["q"][ids] == r["q"][base]).all()
        cur = arr[ids]
        for i, j in [(0, 1), (2, 3)]:
            outcomes = cur[:, i, :] - cur[:, j, :]
            values = [("level", outcomes)]
            if e == 15:
                values.append(
                    ("change-from-one", outcomes - (prev[:, i, :] - prev[:, j, :]))
                )
            for key, y in values:
                stats = cluster(x, y, groups)
                for pos, term in enumerate(terms):
                    for c, measure in enumerate(labels):
                        effects.append(
                            dict(
                                epoch=e,
                                scale=key,
                                first=CLASSES[i],
                                second=CLASSES[j],
                                measure=measure,
                                term=term,
                                **dict(
                                    zip(
                                        ["estimate", "se", "low", "high"],
                                        [a[pos, c] for a in stats],
                                    )
                                ),
                            )
                        )
                for s, name in [(-1, "overall"), (0, "Adam"), (1, "SGD")]:
                    m = (r["sgd"][ix] == s) if s >= 0 else np.ones(len(ix), bool)
                    lo, hi = ci(groups[m], y[m], reps=10000)
                    for c, measure in enumerate(labels):
                        drifts.append(
                            dict(
                                epoch=e,
                                scale=key,
                                first=CLASSES[i],
                                second=CLASSES[j],
                                measure=measure,
                                subset=name,
                                starts=m.sum(),
                                estimate=y[m, c].mean(),
                                low=lo[c],
                                high=hi[c],
                            )
                        )
        if e == 1:
            prev = cur
    csvout("analysis/interaction-model.csv", effects)
    csvout("analysis/paired-drift.csv", drifts)
    rows = []
    for k in ("base0", "zero", "random"):
        ids = index(r, (r["block"] == k) & (r["epoch"] == 15)).reshape(-1, 4)
        for j, c in enumerate(CLASSES):
            for col, stat in enumerate(labels):
                vals = arr[ids[:, j], col]
                lo, hi = ci(r["task"][ids[:, j]], vals, reps=10000)
                rows.append(
                    dict(
                        block=k,
                        activation=c,
                        metric=stat,
                        mean=vals.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    csvout("analysis/bias-drift.csv", rows)


if __name__ == "__main__":
    main()
