"""Exploratory nuisance, quality and transfer probes with strict joint task exclusion."""

import numpy as np
import genome as g
from quality import data, index, shared_bands
from methods import csvout, write_json, ci, summary
from design import DOMAINS, CLASSES, SEEDS, NETS
from learn import extra, resources


def grouping(r, mask):
    # Fold assignment uses task IDs alone. For the 15-task matrix, one per source in each fold.
    number = {
        t: i % 5
        for d in DOMAINS
        for i, t in enumerate(sorted(set(r["task"][mask & (r["domain"] == d)])))
    }
    return np.array([number.get(t, -1) for t in r["task"]])


def run():
    resources(1)
    r = data()
    y = r["a"]
    task = r["task"]
    dom = r["domain"]
    arch = r["arch"]
    b = r["block"]
    e = r["epoch"]
    init, sgd, drop, wd = (r[k].astype(int) for k in ("init", "sgd", "drop", "wd"))
    grid = 8 * init + 4 * drop + 2 * sgd + wd
    primary = r["primary"] & (e == 15)
    base = (b == "base0") & (e == 15)
    fixed = base | (np.char.startswith(b, "fixed-") & (e == 15))
    norm = np.char.startswith(b, "norm-") & (e == 30)
    cohort = fixed | norm
    all3 = {
        "constant": base,
        "zero": (b == "zero") & (e == 15),
        "random": (b == "random") & (e == 15),
    }
    features = g.design(g.rounded(r["raw"]))
    aux = np.column_stack([r["hits"], r["loss"], r["dominant"]])
    meta = np.column_stack(
        [
            v == c
            for v in (dom, arch, r["policy"], init, sgd, drop, wd, r["bias"])
            for c in np.unique(v)
        ]
    ).astype(float)
    results = []
    predictions = []

    def evaluate(name, X, train, test, groups=None, selector=None):
        # Settings use equal label weights by construction. Holdout uses unseen tasks and requested units.
        val = index(r, test)
        cv = np.zeros((len(SEEDS), len(val)), dtype=int) - 1
        if groups is None:
            groups = np.zeros(len(y), dtype=int)
        if selector is None:
            selector = lambda key: np.ones(len(y), dtype=bool)
        for key in sorted(set(groups[val])):
            m = groups[val] == key
            i = val[m]
            j = index(r, train & selector(key) & ~np.isin(task, np.unique(task[i])))
            j = j[np.lexsort((y[j], r["q"][j], b[j]))]
            assert (
                len(j) > 0
                and len(j) % 4 == 0
                and np.all(y[j].reshape(-1, 4) == np.arange(4))
            )
            assert set(task[i]).isdisjoint(task[j]) and set(r["q"][i]).isdisjoint(
                r["q"][j]
            )
            assert set(r["initial"][i]).isdisjoint(r["initial"][j])
            j = np.random.default_rng(80471).permutation(j)
            for u, s in enumerate(SEEDS):
                clf = extra(s).set_params(n_jobs=1)
                cv[u, m] = clf.fit(X[j], y[j]).predict(X[i])
        assert cv.min() >= 0
        ok = 100.0 * (cv == y[val])
        avg = ok.mean(0)
        lo, hi = ci(task[val], avg, reps=10000)
        results.append(
            dict(
                probe=name,
                n=len(val),
                tasks=len(set(task[val])),
                accuracy=avg.mean(),
                sd=ok.mean(1).std(ddof=1),
                lo=lo,
                hi=hi,
                frozen=100 * r["correct"][val].mean(),
                **{c: avg[y[val] == i].mean() for i, c in enumerate(CLASSES)},
            )
        )
        for i, z in enumerate(val):
            predictions.append(
                dict(
                    probe=name,
                    task=task[z],
                    q=r["q"][z],
                    block=b[z],
                    epoch=e[z],
                    a=y[z],
                    **{str(s): cv[u, i] for u, s in enumerate(SEEDS)},
                )
            )
        print(name, len(val), round(avg.mean(), 3), flush=True)
        if "metadata" in name:
            assert np.all(ok.mean(1) == 25.0)

    for stage, m in [("primary", primary), ("fixed", fixed), ("norm", norm)]:
        for label, values in [
            ("metadata", meta),
            ("validation", aux[:, :1]),
            ("auxiliary", aux),
            ("summary", features),
        ]:
            evaluate(stage + "-" + label, values, m, m, grouping(r, m))
    for name, m in all3.items():
        for dest, n in all3.items():
            evaluate("bias-" + name + "-to-" + dest, features, m, n, grouping(r, base))
    for key, m in [("fixed", fixed), ("norm", norm)]:
        folds = grouping(r, m)
        for a in NETS:
            evaluate(
                key + "-no-" + a, features, m & (arch != a), m & (arch == a), folds
            )
        for a, choices in [
            ("dense-family", ["dense", "rdense"]),
            ("cnn-family", ["cnn", "wide", "rcnn"]),
        ]:
            sel = np.isin(arch, choices)
            evaluate(key + "-no-" + a, features, m & ~sel, m & sel, folds)
        for d in DOMAINS:
            evaluate(key + "-no-" + d, features, m & (dom != d), m & (dom == d))
    for a, m, n in [("fixed-to-norm", fixed, norm), ("norm-to-fixed", norm, fixed)]:
        evaluate(a, features, m, n, grouping(r, cohort))
    for d in ("tiny", "draw"):
        evaluate(
            "primary-no-" + d, features, primary & (dom != d), primary & (dom == d)
        )
    for opt in (0, 1):
        evaluate(
            "primary-no-" + ["adam", "sgd"][opt],
            features,
            primary & (sgd != opt),
            primary & (sgd == opt),
            grouping(r, primary),
        )
    # A stricter train-set exclusion than ordinary leave-one-recipe-out.
    # Remove every task containing the target recipe from that fit.
    evaluate("primary-no-grid", features, primary, primary, grid, lambda k: grid != k)
    csvout("analysis/diagnostic-probes.csv", results)
    csvout("analysis/diagnostic-cases.csv", predictions)

    # Conditional GELU / ReLU diagnostic with identical recipe, start and validation bin.
    ids = index(r, primary).reshape(-1, 4)[:, :2]
    same = np.all(r["useful"][ids], axis=1) & (
        np.diff(r["bin"][ids], axis=1).ravel() == 0
    )
    pairs = []
    for select, key in [
        (np.ones(len(same), bool), "all"),
        (np.all(r["useful"][ids], axis=1), "both-useful"),
        (same, "both-useful-bin"),
        (
            same & (np.abs(np.diff(r["score"][ids], axis=1)).ravel() <= 2),
            "both-within-two",
        ),
    ]:
        ii = ids[select]
        p = r["p"][ii, :2]
        c = p.argmax(2)
        pairs.append(
            dict(
                pair=key,
                starts=len(ii),
                tasks=len(set(task[ii[:, 0]])),
                four_way_hits=r["correct"][ii].sum(),
                binary_hits=(c == y[ii]).sum(),
                exact_pair=(c == y[ii]).all(1).sum(),
                first=r["score"][ii[:, 0]].mean(),
                second=r["score"][ii[:, 1]].mean(),
            )
        )
    csvout("analysis/gelu-relu.csv", pairs)
    write_json("analysis/gelu-relu-overlap.json", shared_bands(r, primary, (0, 1)))


if __name__ == "__main__":
    run()
