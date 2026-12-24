"""Post-confirmation sensitivity checks. These never enter the validation ranking or the primary contrast."""

import numpy as np
import time, hashlib, os
from pathlib import Path
from design import SEEDS, CLASSES
import genome as g
from learn import fit_data, resources, extra, sha
from classical import fit
from methods import verified, read_json, write_json, csvout, truth, ci, summary


def main():
    resources(2)
    train, y = fit_data()
    raw = np.vstack(
        [
            np.load(f"inputs/blind/{k}.npz")["stats"]
            for k in ("development", "evaluation")
        ]
    )
    dev = truth("evaluation")
    sel = dev["role"] == "confirm"
    labs = dev["a"][sel]
    task = dev["task"][sel]
    model = g.load_reader()
    t = g.rounded(raw)
    rep = g.predict(t, model)
    cost = []
    results = []
    ranking = np.random.default_rng(261229).permutation(len(t))
    recheck = g.predict(t[ranking], model)
    for k in rep:
        assert np.allclose(
            rep[k], recheck[k][np.argsort(ranking)], rtol=2e-6, atol=2e-6
        ) and np.array_equal(
            rep[k].argmax(1), recheck[k][np.argsort(ranking)].argmax(1)
        )
    for sig in [0, 4, 3, 2]:
        digits = 17 if sig == 0 else sig
        vals = [format(x, "." + str(digits) + "g") for x in raw.flat]
        tx = ",".join(vals)
        u = np.asarray(vals, dtype="f8").reshape(raw.shape)
        if not sig:
            assert np.array_equal(u, raw)
        if sig == 4:
            assert np.array_equal(u, t)
        scores = g.predict(u, model)["pooled"][240:][sel]
        cost.append(
            dict(
                precision=sig,
                n=len(raw),
                full_bytes=u.nbytes // len(u),
                text_bytes_per_case=len(tx.encode()) / len(u),
                distinct=len(np.unique(u, axis=0)),
                frozen=100 * (scores.argmax(1) == labs).mean(),
            )
        )
        if sig == 3:
            j = np.fromiter(
                (float(format(x, ".3g")) for x in train.flat),
                dtype=float,
                count=train.size,
            ).reshape(train.shape)
            a, b = g.design(j), g.design(u)
            for s in SEEDS:
                fit(f"post-precision3-{s}", a, b, y, extra(s))
            del a, b, j
    csvout("analysis/precision-storage.csv", cost)
    z = g.design(train)
    tz = g.design(t)
    for s in SEEDS:
        fit(f"post-derived-{s}", z[:, 70:], tz[:, 70:], y, extra(s))
    link = np.load("inputs/links.npz")
    _, first, index = np.unique(
        link["trajectory"], return_index=True, return_inverse=True
    )
    for s in SEEDS:
        shuf = np.random.default_rng(s).permutation(y[first])[index]
        fit(f"post-shuffled236-{s}", z, tz, shuf, extra(s))
    for experiment in ["precision3", "derived", "shuffled236"]:
        pred = []
        for s in SEEDS:
            stem = "stats/classical/post-" + experiment + "-" + str(s)
            rec = read_json(stem + ".json")
            arr = verified(stem + ".npz", rec["sha"])["scores"][240:][sel].argmax(1)
            pred.append(arr)
        pred = np.stack(pred)
        ok = 100.0 * (pred == labs)
        lo, hi = ci(task, ok.mean(0))
        results.append(
            dict(
                method=experiment,
                n=rec["n"],
                dimension=rec["d"],
                mean=ok.mean(),
                sd=ok.mean(1).std(ddof=1),
                lwr=lo,
                upr=hi,
                **{c: ok[:, labs == j].mean() for j, c in enumerate(CLASSES)},
            )
        )
    csvout("analysis/additional-ablations.csv", results)
    print(results)


if __name__ == "__main__":
    main()
