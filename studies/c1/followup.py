"""Run the post-confirmation decomposition specified in FOLLOWUP.md."""

import numpy as np
from design import SEEDS, CLASSES, seed
from extended import assignment, extra_plan, CONDITIONS
from methods import read_json, write_json, csvout, verified, posteriors, ci, summary
import genome as g
from learn import extra, resources


def get(stage, k, model, cal, plan):
    name = (
        "replicate-" + k
        if stage == "transfer"
        else {"grid": "base0", "full": "norm-cnn"}.get(k, "extend-" + k)
    )
    receipt = read_json(f"runs/{name}.json")
    f = verified(f"outputs/{name}.npz", receipt["sha"])
    qs = sorted(
        assignment()["replicate-grid" if stage == "transfer" else "extend-center"]
    )
    ix = np.lexsort((f["a"], f["q"]))
    a = f["a"][ix].astype(int)
    q = f["q"][ix]
    assert (q == np.repeat(qs, 4)).all() and np.array_equal(
        a, np.tile(np.arange(4), len(qs))
    )
    task = np.array([plan["quartets"][u]["task"] for u in q])
    dom = np.array([plan["tasks"][u]["domain"] for u in task])
    for key in ("initial", "masks15", "masks30", "order15", "order30"):
        assert (f[key][ix].reshape(-1, 4) == f[key][ix][::4, None]).all(), (name, key)
    assert np.isfinite(f["stats"]).all() and np.isfinite(f["loss"]).all()
    assert np.all(
        f["stats"][ix, 0].reshape(-1, 4, 70) == f["stats"][ix[::4], None, 0, :]
    )
    raw = f["stats"][ix, -1]
    perm = np.random.default_rng(seed("unlinked", name)).permutation(len(a))
    scores = g.predict(g.rounded(raw[perm]), model)["pooled"][np.argsort(perm)]
    p = posteriors(scores, cal["temp"])
    y = p.argmax(1)
    correct = a == y
    keep = p.max(1) >= cal["chosen"]["cutoff"]
    hits = f["hits"][ix, -1]
    const = f["dominant"][ix, -1] == 400
    usable = (~const) & (hits >= np.where(dom == "draw", 120, 80))
    return dict(
        a=a,
        q=q,
        task=task,
        dom=dom,
        correct=correct,
        kept=keep,
        pred=y,
        acc=hits / 4.0,
        const=const,
        usable=usable,
        raw=raw,
        design=g.design(g.rounded(raw)),
        p=p,
        **{
            k: f[k][ix] for k in ("initial", "order30", "masks30", "hash30", "sorted30")
        },
    )


def main():
    resources(1)
    meta = extra_plan()
    cal = read_json("locks/calibration.json")
    anchor = g.load_reader()
    profiles = []
    pairs = []
    grid = []
    cases = []
    predictions = []
    confusion = {}
    groups = {}
    for stage in ("reference", "transfer"):
        arms = groups[stage] = {k: get(stage, k, anchor, cal, meta) for k in CONDITIONS}
        confusion[stage] = {}
        for k, r in arms.items():
            for c in ("a", "q", "initial", "order30"):
                assert np.array_equal(r[c], arms["grid"][c]), (stage, k, c)
            if k in ("grid", "gridnorm"):
                assert np.array_equal(r["masks30"], arms["grid"]["masks30"])
            confusion[stage][k] = summary(r["a"], r["pred"])
            for i in range(len(r["a"])):
                cases.append(
                    dict(
                        stage=stage,
                        cell=k,
                        **{
                            f: str(r[f][i])
                            if r[f].dtype.kind != "S"
                            else r[f][i].decode()
                            for f in (
                                "q",
                                "a",
                                "task",
                                "pred",
                                "correct",
                                "acc",
                                "const",
                                "usable",
                                "kept",
                                "initial",
                                "order30",
                                "masks30",
                                "hash30",
                                "sorted30",
                            )
                        },
                        **{c: v for c, v in zip(CLASSES, r["p"][i])},
                    )
                )
            for d in ["all", *sorted(set(r["dom"]))]:
                for j, c in enumerate((*CLASSES, "all")):
                    m = (
                        np.ones(len(r["a"]), dtype=bool)
                        if d == "all"
                        else r["dom"] == d
                    ) & ((r["a"] == j) if c != "all" else True)
                    accepted = m & r["kept"]
                    profiles.append(
                        dict(
                            stage=stage,
                            policy=k,
                            domain=d,
                            activation=c,
                            n=m.sum(),
                            hit=r["correct"][m].sum(),
                            recovery=r["correct"][m].mean() * 100,
                            validation=r["acc"][m].mean(),
                            usable=r["usable"][m].sum(),
                            constant=r["const"][m].sum(),
                            accepted=accepted.sum(),
                            errors=(~r["correct"][accepted]).sum(),
                        )
                    )
        for a, b in [
            ("gridnorm", "grid"),
            ("plain", "grid"),
            ("center", "plain"),
            ("rms", "plain"),
            ("full", "plain"),
            ("full", "center"),
            ("full", "rms"),
            ("full", "gridnorm"),
        ]:
            for key, factor in [("correct", 100.0), ("acc", 1.0), ("usable", 100.0)]:
                delta = factor * (arms[a][key].astype(float) - arms[b][key])
                lo, hi = ci(arms[a]["task"], delta)
                pairs.append(
                    dict(
                        stage=stage,
                        arm=a,
                        vs=b,
                        quantity=key,
                        difference=delta.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    train = groups["reference"]
    test = groups["transfer"]
    for key in ("task", "q", "initial", "hash30", "sorted30"):
        assert set(np.concatenate([r[key] for r in train.values()])).isdisjoint(
            np.concatenate([r[key] for r in test.values()])
        )
    for rep in ("design", "raw"):
        data = {
            k: g.rounded(r[rep]) if rep == "raw" else r[rep] for k, r in train.items()
        }
        target = np.concatenate(
            [g.rounded(r[rep]) if rep == "raw" else r[rep] for r in test.values()]
        )
        for setting in [*CONDITIONS, "pooled", *["except-" + k for k in CONDITIONS]]:
            use = [
                k
                for k in CONDITIONS
                if setting == k
                or setting == "pooled"
                or (setting.startswith("except-") and setting != "except-" + k)
            ]
            x = np.vstack([data[k] for k in use])
            y = np.hstack([train[k]["a"] for k in use])
            preds = np.stack(
                [
                    extra(s)
                    .set_params(n_jobs=1)
                    .fit(x, y)
                    .predict(target)
                    .reshape(6, -1)
                    for s in SEEDS
                ]
            )
            for j, (k, r) in enumerate(test.items()):
                if setting.startswith("except-") and setting != "except-" + k:
                    continue
                ok = (preds[:, j, :] == r["a"]) * 100.0
                avg = ok.mean(0)
                diff = avg - 100.0 * r["correct"]
                lo, hi = ci(r["task"], diff)
                grid.append(
                    dict(
                        features=rep,
                        fit=setting,
                        n=len(y),
                        test=k,
                        mean=avg.mean(),
                        sd=ok.mean(1).std(ddof=1),
                        vs_frozen=diff.mean(),
                        lo=lo,
                        hi=hi,
                        **{c: avg[r["a"] == z].mean() for z, c in enumerate(CLASSES)},
                    )
                )
                for n, q in enumerate(r["q"]):
                    predictions.append(
                        dict(
                            features=rep,
                            fit=setting,
                            test=k,
                            q=q,
                            a=r["a"][n],
                            **{str(s): preds[u, j, n] for u, s in enumerate(SEEDS)},
                        )
                    )
    for file, rows in [
        ("policy-profiles", profiles),
        ("policy-pairs", pairs),
        ("policy-transfer", grid),
        ("policy-cases", cases),
        ("policy-probes", predictions),
    ]:
        csvout("analysis/" + file + ".csv", rows)
    write_json("analysis/policy-confusion.json", confusion)
    for p in profiles:
        if p["domain"] == p["activation"] == "all":
            print(p)


if __name__ == "__main__":
    main()
