"""Generate the appendix tables directly from the recorded contrasts and anonymized predictions."""

from pathlib import Path
import csv, json, numpy as np
from collections import defaultdict

DEST = Path("../source/data")


def read(name):
    with open(Path("analysis") / (name + ".csv")) as f:
        return list(csv.DictReader(f))


def put(name, rows):
    (DEST / (name + ".tex")).write_text(
        "\n".join(
            " & ".join(map(str, r)) + r"\\" if isinstance(r, list) else r for r in rows
        )
        + "\n"
    )


def dec(x, d=2):
    return f"{float(x):.{d}f}".replace("-", r"$-$")


def ci(a, b, d=2):
    return "[" + dec(a, d) + ", " + dec(b, d) + "]"


def grid():
    keys = dict(
        grid="Grid",
        gridnorm="Grid + LN",
        plain="AdamW",
        center="AdamW + C",
        rms="AdamW + R",
        full="AdamW + LN",
    )
    pts = {
        (r["fit"], r["test"]): r
        for r in read("policy-transfer")
        if r["features"] == "design"
    }
    rows = []
    for k, v in keys.items():
        r = [v]
        for t in keys:
            a = dec(pts[k, t]["mean"], 1)
            r.append(r"\textbf{" + a + "}" if k == t else a)
        rows.append(r)
    put("cross", rows)
    profiles = {(r["policy"], r["op"]): r for r in read("policy-symmetry")}
    rows = []
    for k, v in keys.items():
        pp = {
            r["method"]: r
            for r in read("policy-reconstruction")
            if r["activation"] == "all" and r["policy"] == k
        }
        b = profiles[k, "broken"]
        assert int(profiles[k, "paired"]["flips"]) == 0
        rows.append(
            [
                v,
                dec(pp["oracle"]["original"]),
                dec(pp["frozen"]["acc"]),
                dec(pp["same"]["acc"]),
                dec(pp["frozen"]["agreement"]),
                dec(pp["same"]["agreement"]),
                dec(b["rate"]),
                ci(b["lo"], b["hi"], 1),
            ]
        )
    put("policybehavior", rows)
    ns = {
        "cnn": "CNN3",
        "wide": "Wide CNN",
        "rcnn": "Residual CNN",
        "dense": "Dense",
        "rdense": "Residual dense",
    }
    proc = read("coverage")
    rows = []
    for grid, gridname in [("fixed", "Grid"), ("norm", "AdamW + LN")]:
        if rows:
            rows.append(r"\midrule")
        for a, label in ns.items():
            t = next(
                p
                for p in read("transfer-profile")
                if p["domain"] == "all" and p["policy"] == grid and p["arch"] == a
            )
            cv = [
                p
                for p in proc
                if p["activation"] == "all"
                and p["panel"].endswith("/" + grid + "/" + a)
            ]
            assert len(cv) == 3
            acc = sum(int(p["accepted"]) for p in cv)
            err = sum(int(p["errors"]) for p in cv)
            rows.append(
                [
                    label,
                    dec(t["mean"]),
                    ci(t["lo"], t["hi"], 1),
                    t["constant"],
                    t["useful"],
                    t["plateau"],
                    acc,
                    err,
                    dec(100 * err / acc, 1) if acc else "---",
                ]
            )
    put("transferunc", rows)
    rows = []
    for p in read("gelu-relu"):
        label = {
            "all": "All",
            "both-useful": "Useful",
            "both-useful-bin": "Same bin",
            "both-within-two": r"Within 2 points",
        }[p["pair"]]
        rows.append(
            [
                label,
                p["tasks"],
                p["starts"],
                dec(p["first"]),
                dec(p["second"]),
                p["four_way_hits"] + "/" + str(2 * int(p["starts"])),
                p["binary_hits"] + "/" + str(2 * int(p["starts"])),
                p["exact_pair"],
            ]
        )
    put("matchedquality", rows)
    rows = []
    probe = {p["probe"]: p for p in read("diagnostic-probes")}
    for t, name in [
        ("tiny", "Tiny ImageNet"),
        ("draw", "Quick, Draw!"),
        ("cifar", "CIFAR-100"),
        ("cnn", "CNN3"),
        ("wide", "Wide CNN"),
        ("rcnn", "Residual CNN"),
        ("dense", "Dense"),
        ("rdense", "Residual dense"),
        ("dense-family", "Both dense variants"),
        ("cnn-family", "All CNN variants"),
    ]:
        if t in ("cnn", "dense-family"):
            rows.append(r"\midrule")
        p, q = [probe[g + "-no-" + t] for g in ("fixed", "norm")]
        rows.append(
            [
                name,
                p["n"],
                dec(p["accuracy"]),
                ci(p["lo"], p["hi"], 1),
                dec(q["accuracy"]),
                ci(q["lo"], q["hi"], 1),
            ]
        )
    put("holdout", rows)


if __name__ == "__main__":
    grid()


def comparisons():
    s = {x["method"]: x for x in read("benchmarks-19850")}
    f = {x["method"]: x for x in read("benchmarks-121240")}
    flat = {
        "logit": "Logistic regression",
        "svm": "Linear SVM",
        "rbf": "Fourier + logistic",
        "et": "ExtraTrees",
        "boost": "Gradient boosting",
        "mlp": "MLP (CPU)",
    }
    methods = [(d + "-" + k, v) for d in ("70", "236") for k, v in flat.items()]
    methods.extend([("236-neural", "Three-MLP mean"), ("236-refit", "Genome-0 refit")])
    for prefix, name in [
        ("eil80", "Layer moments (80)"),
        ("eil160", "With differences"),
        ("path", "Paths"),
        ("connected", "Expanded + paths"),
    ]:
        methods.extend(
            [(prefix + "-svm", name + " / SVM"), (prefix + "-et", name + " / ET")]
        )
    out = []

    def part(u):
        if not u:
            return ["---"] * 3
        return [
            dec(u["mean"]),
            dec(u["sd"], 2) if u["sd"] else "---",
            ci(u["lwr"], u["upr"], 1),
        ]

    for i, (k, v) in enumerate(methods):
        if i in (6, 12, 14):
            out.append(r"\midrule")
        a, b = s[k], f[k]
        out.append([v, a["dimension"], *part(a), *part(b)])
    put("bench", out)
    reps = {
        "stats": "Basic",
        "design": "Expanded",
        "theta": "Theta, by role",
        "mean": "Theta, mean",
        "eil80": "Layer statistics",
        "path": "Path summary",
        "augmented": "Expanded + paths",
        "raw": "Raw CNN3",
    }
    out = []
    for r, label in reps.items():
        aa = s["head-" + r]
        out.append([label, aa["dimension"], *part(aa), *part(f.get("head-" + r))])
    put("reps", out)
    out = []
    for r, label in list(reps.items())[:-1]:
        a, b = s["ridge-" + r], f["ridge-" + r]
        row = f["head-" + r]
        out.append(
            [
                label,
                dec(a["mean"]),
                dec(b["mean"]),
                dec(row["macro_f1"]),
                *[dec(row[q], 1) for q in ("gelu", "relu", "sigmoid", "tanh")],
            ]
        )
    put("ridge", out)
    extra = {x["method"]: x for x in read("additional-ablations")}
    order = {
        "70-et": "All basic",
        "abl-weights": "Weights only",
        "abl-bias": "Biases only",
        "abl-moments": "Means and variances",
        "abl-quantiles": "Five quantiles",
        "abl-early": "Three convolutions",
        "abl-late": "Two dense layers",
        **{
            "abl-layer" + str(i + 1): label + " alone"
            for i, label in enumerate(
                ["Conv. 1", "Conv. 2", "Conv. 3", "Dense 1", "Output"]
            )
        },
        "236-et": "All expanded",
        "derived": "Derived only",
        "abl-noref": "No bias reference",
        "abl-nocross": "No interlayer terms",
        "abl-neither": "Neither block",
        "abl-precision0": "Full precision",
        "abl-precision4": "Four digits",
        "precision3": "Three digits",
        "abl-precision2": "Two digits",
        "abl-shuffle": "Shuffled, basic",
        "shuffled236": "Shuffled, expanded",
    }
    out = []
    for k, v in order.items():
        if k in ["abl-layer1", "236-et", "abl-precision0", "abl-shuffle"]:
            out.append(r"\midrule")
        row = (f | extra)[k]
        out.append(
            [
                v,
                row["dimension"],
                *part(row),
                *[dec(row[q], 1) for q in ("gelu", "relu", "sigmoid", "tanh")],
            ]
        )
    put("ablation", out)
    print("All methods", len(s), len(f))


if __name__ == "__main__" and Path("analysis/benchmarks-121240.csv").exists():
    comparisons()
