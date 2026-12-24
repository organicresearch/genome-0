"""Differences conditioned on post-training quality. Always resample entire original tasks."""

import numpy as np
from methods import truth, verified, read_json, write_json, csvout, resampling, ci
from quality import data, index, all_usable
from design import CLASSES, NETS, DOMAINS
import csv


def main():
    r = data()
    t = truth("evaluation")
    m = r["primary"] & (r["epoch"] == 15)
    ii = index(r, m)
    key = {(q, a): j for j, (q, a) in enumerate(zip(t["q"], t["a"]))}
    loc = np.array([key[q, a] for q, a in zip(r["q"][ii], r["a"][ii])])
    assert len(np.unique(loc)) == 960 and (t["role"][loc] == "confirm").all()
    s = verified("stats/predictions-core.npz")
    methods = [
        "frozen-pooled",
        "frozen-forest",
        "frozen-neural",
        "CPU",
        "236-boost",
        "236-mlp",
        "236-et",
        "236-refit",
    ]

    def score(k):
        j = np.flatnonzero(s["names"] == k).item()
        return 100 * (s["pred"][j, : s["seeds"][j]][:, loc] == r["a"][ii]).mean(0)

    x = np.stack([score(k) for k in methods], 1)
    assert np.all(x[:, 0] == 100 * r["correct"][ii])
    task = r["task"][ii]
    names = np.unique(task)
    samples = resampling(tuple(names))
    results = []
    for group, mask in [
        ("primary", m),
        ("nonconstant", r["nonconstant"]),
        ("constant", ~r["nonconstant"]),
        ("useful", r["useful"]),
        ("below", ~r["useful"]),
        ("complete", all_usable(r, m)),
        ("useful-plateau", r["useful"] & r["plateau"]),
        ("adam", r["sgd"] == 0),
        ("sgd", r["sgd"] == 1),
        *[(c + "-useful", r["useful"] & (r["a"] == j)) for j, c in enumerate(CLASSES)],
    ]:
        subset = mask[ii]
        w = np.array([(subset & (task == k)).sum() for k in names])
        count = w[samples].sum(1)
        vals = np.stack([x[subset & (task == k)].sum(0) for k in names])
        # Bootstrap frequencies avoid materializing 50k x tasks x methods for each condition.
        if not results:
            freq = np.zeros((len(samples), len(names)), np.int16)
            np.add.at(freq, (np.arange(len(samples))[:, None], samples), 1)
        draws = (freq[count > 0] @ vals) / count[count > 0, None]
        mean = x[subset].mean(0)
        for j, name in enumerate(methods):
            lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
            low, high = np.percentile(draws[:, 0] - draws[:, j], [2.5, 97.5])
            results.append(
                dict(
                    subgroup=group,
                    method=name,
                    n=int(subset.sum()),
                    tasks=int((w > 0).sum()),
                    accuracy=mean[j],
                    lo=lo,
                    hi=hi,
                    gap=mean[0] - mean[j],
                    low=low,
                    high=high,
                )
            )
    csvout("analysis/quality-contrasts.csv", results)
    rows = []
    for policy in ("fixed", "norm"):
        for net in NETS:
            b = "base0" if policy == "fixed" and net == "cnn" else policy + "-" + net
            v = (r["block"] == b) & (r["epoch"] == (15 if policy == "fixed" else 30))
            for d in ["all", *DOMAINS]:
                use = v & (r["domain"] == d) if d != "all" else v
                assert use.sum() in (100, 300)
                j = index(r, use)
                y = r["a"][j]
                p = r["p"][j].argmax(1)
                lo, hi = ci(r["task"][j], 100 * (y == p), reps=10000)
                rows.append(
                    dict(
                        arch=net,
                        policy=policy,
                        domain=d,
                        n=len(j),
                        mean=100 * (p == y).mean(),
                        lo=lo,
                        hi=hi,
                        validation=r["score"][j].mean(),
                        useful=r["useful"][j].sum(),
                        constant=(~r["nonconstant"][j]).sum(),
                        plateau=r["plateau"][j].sum(),
                        **{
                            c: 100 * (p[y == a] == a).mean()
                            for a, c in enumerate(CLASSES)
                        },
                    )
                )
    csvout("analysis/transfer-profile.csv", rows)
    # Training stage uncertainty for the architecture comparisons, not just pooled accuracy.
    rows = []
    for k in [
        "base0",
        "norm-cnn",
        "fixed-wide",
        "fixed-rcnn",
        "fixed-dense",
        "fixed-rdense",
        "norm-wide",
        "norm-rcnn",
        "norm-dense",
        "norm-rdense",
    ]:
        mask = (r["block"] == k) & (
            r["epoch"] == (15 if k.startswith("fixed-") else 30)
        )
        if k in ("base0", "norm-cnn"):
            continue
        ref = "norm-cnn" if k.startswith("norm-") else "base0"
        for d in ["all", *DOMAINS]:
            sel = (r["domain"] == d) if d != "all" else np.ones(len(m), bool)
            i = index(r, mask & sel)
            j = index(
                r,
                (r["block"] == ref)
                & (r["epoch"] == (30 if ref == "norm-cnn" else 15))
                & sel,
            )
            assert np.array_equal(r["q"][i], r["q"][j])
            z = 100.0 * r["correct"][i] - 100.0 * r["correct"][j]
            lo, hi = ci(r["task"][i], z, reps=10000)
            rows.append(
                dict(
                    contrast=k,
                    reference=ref,
                    domain=d,
                    n=len(i),
                    diff=z.mean(),
                    lo=lo,
                    hi=hi,
                    utility=(r["score"][i] - r["score"][j]).mean(),
                )
            )
    csvout("analysis/transfer-paired.csv", rows)


if __name__ == "__main__":
    main()
