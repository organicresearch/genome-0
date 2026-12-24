"""All accuracy tables from blinded saved predictions. Average fitted models' metrics, not probabilities."""

from pathlib import Path
import sys, json
import numpy as np
from methods import (
    truth,
    release,
    summary,
    verified,
    read_json,
    write_json,
    csvout,
    ci,
    resampling,
    interval,
    blocked,
)
from design import SEEDS, CLASSES
from ranking import series, candidates, saved


def compute(n, include_raw=True):
    r = truth("evaluation")
    y = r["a"]
    t = r["task"]
    m = r["role"] == "confirm"
    p = release("evaluation")["pooled"]
    g = p.argmax(1) == y
    keys = np.unique(t[m])
    inside = np.where(m)[0]
    idx = resampling(tuple(keys))
    result = []
    details = []
    separate = []
    preds = []
    names = []

    def row(k, source, event, d, arm, a, nfit=n):
        if a.ndim == 2:
            a = a[None]
        if a.shape[1] == 1400:
            a = a[:, 240:]
        assert a.shape[1:] == (1160, 4) and len(a) in (1, 5), (k, a.shape)
        assert np.isfinite(a).all() and k not in names
        guess = a.argmax(2)
        correct = guess == y
        hits = correct[:, m].sum(1)
        delta = 100 * (g - correct.mean(0))
        stats = []
        for j, z in enumerate(guess):
            info = summary(y[m], z[m])
            stats.append(info)
            details.append(
                dict(
                    method=k,
                    index=j,
                    seed=SEEDS[j] if len(a) == 5 else "",
                    hits=info["hits"],
                    accuracy=info["accuracy"],
                    f1=info["macro_f1"],
                    worst=info["minimum"],
                    **dict(zip(CLASSES, info["recall"])),
                )
            )
        vals = blocked(t[m], 100 * correct.mean(0)[m])[1]
        base = blocked(t[m], delta[m])[1]
        bounds = interval(vals[idx].mean(1))
        diff = interval(base[idx].mean(1))
        averages = lambda key: np.mean([s[key] for s in stats], axis=0)
        result.append(
            dict(
                method=k,
                source=source,
                experiment=event,
                labels=nfit,
                dimension=d,
                arm=arm,
                seeds=len(guess),
                mean_hits=hits.mean(),
                mean=averages("accuracy"),
                sd=100 * hits.std(ddof=1) / 960 if len(hits) > 1 else None,
                lwr=bounds[0],
                upr=bounds[1],
                macro_f1=averages("macro_f1"),
                minimum=averages("minimum"),
                **dict(zip(CLASSES, averages("recall"))),
                gap=base.mean(),
                gap_low=diff[0],
                gap_high=diff[1],
                tiny=100 * correct[:, r["domain"] == "tiny"].mean(),
                draw=100 * correct[:, r["domain"] == "draw"].mean(),
                repeat=100 * correct[:, ~m].mean(),
            )
        )
        names.append(k)
        preds.append(np.broadcast_to(guess, (5, len(y))).astype("i1"))

    for d, arm in candidates():
        row(f"{d}-{arm}", "matched", "classical", d, arm, series(n, d, arm))
    for arm in ("refit", "neural"):
        row(f"236-{arm}", "matched", "components", 236, arm, series(n, 236, arm))
    if n == 121240:
        for tag, v in release("evaluation").items():
            row("frozen-" + tag, "release", "frozen", 236, tag, v)
        row(
            "CPU",
            "reconstruction",
            "refit",
            236,
            "forest",
            saved("classical", "verify-236-3347", "scores"),
        )
        for k in sorted(Path("stats/classical").glob("abl-*-4027.json")):
            name = k.stem[:-5]
            v = read_json(k)
            row(
                name,
                "matched",
                "ablation",
                v["d"],
                "forest",
                np.stack(
                    [saved("classical", name + "-" + str(s), "scores") for s in SEEDS]
                ),
            )
        for d in (70, 236):
            for f in (10, 25, 50):
                tag = f"curve-{d}-{f}"
                inputs = [read_json(f"stats/classical/{tag}-{s}.json") for s in SEEDS]
                row(
                    tag,
                    "subsample",
                    "curve",
                    d,
                    "forest",
                    np.stack(
                        [
                            saved("classical", tag + "-" + str(s), "scores")
                            for s in SEEDS
                        ]
                    ),
                    np.mean([w["n"] for w in inputs]),
                )
    if include_raw:
        for key, d in {
            "eil80": 80,
            "eil160": 160,
            "path": 96,
            "connected": 332,
        }.items():
            row(
                key + "-svm",
                "raw",
                "representation",
                d,
                "svm",
                saved("classical", f"{n}-{key}-svm", "scores"),
            )
            row(
                key + "-et",
                "raw",
                "representation",
                d,
                "forest",
                np.stack(
                    [saved("classical", f"{n}-{key}-et-{s}", "scores") for s in SEEDS]
                ),
            )
        h = read_json(f"runs/heads-{n}.json")
        scores = verified(f"stats/heads-{n}.npz", h["sha"])
        for key, rec in h["rows"].items():
            row(
                "head-" + key,
                "raw",
                "common",
                rec["d"],
                "mlp",
                np.stack([scores[f"{key}-{s}"] for s in SEEDS]),
            )
            for alt in ["ridge", "exact"]:
                if key + "-" + alt in scores:
                    row(
                        alt + "-" + key,
                        "raw",
                        "common",
                        rec["d"],
                        alt,
                        scores[key + "-" + alt],
                    )
    lookup = {r["method"]: r for r in result}
    comparisons = [
        ("236-refit", "236-et"),
        ("236-mlp", "70-mlp"),
        ("236-et", "70-et"),
        ("236-boost", "70-boost"),
    ]
    if n == 121240:
        comparisons += [
            ("frozen-pooled", k)
            for k in [
                "236-et",
                "236-mlp",
                "70-mlp",
                "CPU",
                read_json("locks/ranking.json")["selected"],
            ]
        ]
        comparisons += [
            ("236-et", k)
            for k in [
                "abl-noref",
                "abl-nocross",
                "abl-neither",
                "abl-precision0",
                "abl-precision2",
                "abl-precision4",
            ]
        ]
    if include_raw:
        comparisons += [
            ("head-" + a, "head-" + b)
            for a, b in [
                ("design", "theta"),
                ("stats", "theta"),
                ("augmented", "design"),
                ("theta", "mean"),
                ("path", "stats"),
                ("design", "stats"),
                ("design", "eil80"),
            ]
        ]
        comparisons += [("connected-et", "236-et"), ("eil80-svm", "70-svm")]
    for a, b in comparisons:
        ga, gb = [preds[names.index(k)] == y for k in (a, b)]
        gaps = 100 * (ga.astype(float) - gb)
        effects = gaps[:, m].mean(1)
        lower, upper = ci(t[m], gaps[:, m].mean(0))
        # Two-way resampling for matched seeds with common tasks. Additional sensitivity only.
        v = blocked(t[m], gaps[:, m].T)[1]
        seed_idx = np.random.default_rng(7538).integers(0, 5, (len(idx), 5))
        z = v[idx].mean(1)
        adj = interval(np.take_along_axis(z, seed_idx, axis=1).mean(1))
        separate.append(
            dict(
                first=a,
                second=b,
                mean=effects.mean(),
                low=lower,
                high=upper,
                seed_low=adj[0],
                seed_high=adj[1],
                minseed=effects.min(),
                maxseed=effects.max(),
                sd=effects.std(ddof=1),
            )
        )
    suffix = str(n) if include_raw else "core"
    csvout(f"analysis/benchmarks-{suffix}.csv", result)
    csvout(f"analysis/fit-seeds-{suffix}.csv", details)
    csvout(f"analysis/contrasts-{suffix}.csv", separate)
    np.savez_compressed(
        f"stats/predictions-{suffix}.npz",
        pred=np.stack(preds),
        names=np.array(names),
        seeds=[w["seeds"] for w in result],
    )
    if n == 121240:
        primary = read_json("analysis/primary.json")
        sel = read_json("locks/ranking.json")["selected"]
        b = lookup[sel]
        assert (
            abs(lookup["frozen-forest"]["gap"] - primary["estimand"]["estimate"])
            < 1e-10
        )
        gate = dict(
            primary=primary["primary_pass"],
            domains=all(
                primary["panel"][k]["readers"]["forest"]["genome_delta"] > 0
                for k in ("tiny", "draw")
            ),
            worst=primary["worst_delta"] >= -3,
            seeds=min(p["delta"] for p in primary["refits"]) > 0,
            selected=b["gap"] >= 3 and b["gap_low"] > 0,
        )
        write_json(
            "analysis/decision.json",
            dict(validation=sel, gates=gate, passed=all(gate.values()), comparison=b),
        )
    print(
        n,
        len(lookup),
        [
            (k, round(w["mean"], 2))
            for k, w in lookup.items()
            if k.startswith(("abl-", "head-")) or w["mean"] >= 78
        ],
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        compute(121240, False) if k == "core" else compute(int(k))
