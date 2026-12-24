"""Separate exploratory G0-T scoring. Reconstruct all readout inputs from endpoint weights."""

import numpy as np
from pathlib import Path
from design import SEEDS
from learn import resources, extra
import genome as g, tinyvit as v
from methods import read_json, verified, write_json, csvout, ci, summary, filehash


def check():
    report = read_json("runs/vit.json")
    rows = read_json("locks/vit.json")
    assert report["cfg"]["rows"] == rows == v.plan()
    assert report["cfg"]["plan"] == filehash("G7.md") and report["cfg"][
        "code"
    ] == filehash("tinyvit.py")
    assert report["order"] == v.sha(v.orders(rows))
    assert report["n"] == 1000 and len(rows) == 125 and len(report["panels"]) == 8
    assert len({p["init"] for p in rows}) == 125 == len({p["order"] for p in rows})
    t = np.array([p["task"] for p in rows])
    test = np.array([p["stage"] == "transfer" for p in rows])
    assert test.sum() == 50 and set(t[test]).isdisjoint(t[~test])
    assert len(set(t[test])) == 10 and len(set(t[~test])) == 15
    p = v.params(rows, "cpu")
    start = v.stats(p)
    initial, _ = v.fingerprints(p)
    assert len(np.unique(initial)) == 125
    data = []
    uniq = set()
    for panel in report["panels"]:
        k = panel["k"]
        arm = panel["norm"]
        a = panel["a"]
        assert k == f"v{int(arm)}-{a}"
        r = verified("stats/vit/" + k + ".npz", panel["sha"])
        assert np.array_equal(r["initial"], initial)
        np.testing.assert_array_equal(r["stats"][:, 0], start)
        w = r.pop("final")
        assert w.shape == (125, v.PARAMETERS) and np.isfinite(w).all()
        dig = [v.sha(row).encode() for row in w]
        np.testing.assert_array_equal(dig, r["hashes"])
        uniq.update(dig)
        sizes = [x for d, b in v.SHAPES for x in (d * b, d)]
        raw = np.hstack(
            [g.seven(x) for x in np.split(w, np.cumsum(sizes)[:-1], axis=1)]
        )
        np.testing.assert_array_equal(raw, r["stats"][:, -1])
        pred = r["decisions"]
        assert pred.shape == (125, 4, 400)
        np.testing.assert_array_equal((pred == np.arange(400) // 40).sum(-1), r["hits"])
        np.testing.assert_array_equal(
            np.maximum.reduce([(pred == c).sum(-1) for c in range(10)]), r["dominant"]
        )
        assert np.isfinite(r["stats"]).all() and np.isfinite(r["loss"]).all()
        data.append(r)
    assert len(uniq) == 1000
    assert [(p["norm"], p["a"]) for p in report["panels"]] == [
        (bool(i), j) for i in range(2) for j in range(4)
    ]
    print(
        "1000 raw checkpoints, 125 starts, 25 tasks, four time points verified.",
        flush=True,
    )
    return rows, data


def main():
    resources(1)
    rows, data = check()
    t = np.tile([p["task"] for p in rows], 4)
    q = np.tile([p["q"] for p in rows], 4)
    y = np.repeat(np.arange(4), len(rows))
    test = np.tile([p["stage"] == "transfer" for p in rows], 4)
    task = t[test]
    target = y[test]

    def get(k):
        return np.stack(
            [np.concatenate([r[k] for r in data[i : i + 4]]) for i in (0, 4)]
        )

    f = get("stats")
    selected = f.reshape(2, 500, 4, 18, 14)[:, :, :, v.ROLES, :].reshape(2, 500, 4, 70)
    x = g.rounded(selected)
    g70 = x[:, :, -1]
    d = np.stack([g.design(u) for u in g70])
    valid = np.stack(
        [get("hits") / 400.0, get("loss"), get("dominant") / 400.0], axis=-1
    )
    saved = g.load_reader()
    blind = np.random.default_rng(61077).permutation(2 * 500 * 4)
    z = x.reshape(-1, 70)
    pooled = g.predict(z[blind], saved)["pooled"][np.argsort(blind)].reshape(
        2, 500, 4, 4
    )
    assert np.allclose(pooled.sum(-1), 1, atol=1e-6)
    yhat = pooled.argmax(-1)
    for a in (0, 1):
        assert np.equal(yhat[a, :, 0].reshape(4, 125), yhat[0, :125, 0]).all()
        assert (yhat[a, test, 0] == target).sum() == 50
    timeline = []
    cases = []
    preds = {}
    out = []
    seeds = []

    def describe(tag, u):
        mean = u.mean(0)
        lo, hi = ci(task, mean)
        return {tag: float(mean.mean()), tag + "_lo": float(lo), tag + "_hi": float(hi)}

    for k in (0, 1):
        for j, epoch in enumerate((0, 1, 5, 15)):
            scores = get("hits")[k, :, j] / 4
            const = get("dominant")[k, :, j] == 400
            good = (~const) & (
                scores >= np.where(np.char.startswith(t, "draw"), 30.0, 20.0)
            )
            for i in range(len(q)):
                r = dict(
                    extra=k,
                    q=q[i],
                    task=t[i],
                    a=y[i],
                    stage="transfer" if test[i] else "reference",
                    epoch=epoch,
                    val=scores[i],
                    constant=int(const[i]),
                    useful=int(good[i]),
                    pred=yhat[k, i, j],
                    **{a: pooled[k, i, j, m] for m, a in enumerate(g.CLASSES)},
                )
                cases.append(r)
            timeline.append(
                dict(
                    extra=k,
                    epoch=epoch,
                    n=200,
                    **describe("val", scores[test][None]),
                    useful=int(good[test].sum()),
                    constant=int(const[test].sum()),
                    **describe("accuracy", 100 * (yhat[k, test, j] == target)[None]),
                )
            )
        preds[(k, "frozen")] = yhat[k, test, -1][None]
    x252 = g.rounded(f[:, :, -1])
    for key, features in [
        ("mapped", g70),
        ("expanded", d),
        ("all", x252),
        ("validation", valid[:, :, -1]),
        ("shuffled", d),
    ]:
        for fit in (0, 1):
            predictions = []
            for s in SEEDS:
                lab = y[~test]
                if key == "shuffled":
                    lab = np.random.default_rng(s).permutation(lab)
                learner = extra(s).set_params(n_jobs=1).fit(features[fit, ~test], lab)
                predictions.append([learner.predict(features[k, test]) for k in (0, 1)])
            vhat = np.array(predictions)
            for k in (0, 1):
                tag = key + ("-same" if k == fit else "-opposite")
                preds[(k, tag)] = vhat[:, k]
                for i in range(len(target)):
                    seeds.append(
                        dict(
                            extra=k,
                            fit=fit,
                            input=key,
                            q=q[test][i],
                            task=task[i],
                            a=target[i],
                            **{str(s): vhat[b, k, i] for b, s in enumerate(SEEDS)},
                        )
                    )
    u = valid[:, test, -1, 0]
    print("validation pp", describe("change", 100 * (u[1] - u[0])[None]))
    for key in sorted({k for _, k in preds}):
        perf = []
        r = dict(reader=key)
        for i in (0, 1):
            scores = preds[(i, key)]
            x = 100.0 * (scores == target)
            perf.append(x)
            r.update(describe("arm" + str(i), x))
            r["sd" + str(i)] = x.mean(1).std(ddof=1) if len(x) > 1 else None
            for a, c in enumerate(g.CLASSES):
                r[c + str(i)] = x[:, target == a].mean()
        r.update(describe("difference", perf[1] - perf[0]))
        out.append(r)
        print(
            key,
            *[
                round(r[j], 2)
                for j in (
                    "arm0",
                    "arm1",
                    "difference",
                    "difference_lo",
                    "difference_hi",
                )
            ],
        )
    csvout("analysis/vit-forecast.csv", cases)
    csvout("analysis/vit-predictions.csv", seeds)
    csvout("analysis/vit-trajectory.csv", timeline)
    csvout("analysis/vit-comparison.csv", out)
    write_json(
        "analysis/vit.json",
        dict(
            weights=v.PARAMETERS,
            subjects=1000,
            states=4000,
            adaptor=v.ROLES,
            validation=describe("change", 100 * (u[1] - u[0])[None]),
            files={
                n: filehash("analysis/vit-" + n + ".csv")
                for n in ("forecast", "predictions", "trajectory", "comparison")
            },
        ),
    )


if __name__ == "__main__":
    main()
