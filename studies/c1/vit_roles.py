"""Post-hoc fixed-size views of learned projections, with and without the final classifier."""

from vit_metrics import check, SEEDS, resources, extra, g, ci, csvout
import numpy as np
import csv


def main():
    resources(1)
    rows, data = check()
    with open("analysis/vit-predictions.csv") as f:
        expected = {
            (int(r["extra"]), r["q"], int(r["a"])): [int(r[str(i)]) for i in SEEDS]
            for r in csv.DictReader(f)
            if r["input"] == "mapped" and r["extra"] == r["fit"]
        }
    test = np.tile([r["stage"] == "transfer" for r in rows], 4)
    y = np.repeat(np.arange(4), 125)
    t = np.tile([r["task"] for r in rows], 4)[test]
    q = np.tile([r["q"] for r in rows], 4)[test]
    summary = []
    cases = []
    for arm in range(2):
        raw = g.rounded(
            np.concatenate([d["stats"][:, -1] for d in data[4 * arm : 4 * arm + 4]])
        ).reshape(500, 18, 14)
        curves = {}
        for i, k in enumerate(("qkv", "output", "incoming", "outgoing")):
            for with_head in (0, 1):
                curves[(k, 56 + 14 * with_head)] = [1 + i + 4 * j for j in range(4)] + [
                    17
                ] * with_head
        curves[("classifier", 14)] = [17]
        scores = {}
        for (k, d), keys in curves.items():
            x = raw[:, keys].reshape(len(y), d)
            pred = np.stack(
                [
                    extra(seed)
                    .set_params(n_jobs=1)
                    .fit(x[~test], y[~test])
                    .predict(x[test])
                    for seed in SEEDS
                ],
                axis=1,
            )
            if (k, d) == ("incoming", 70):
                np.testing.assert_array_equal(
                    pred, [expected[(arm, u, a)] for u, a in zip(q, y[test])]
                )
            scores[(k, d)] = (pred == y[test, None]) * 100.0
            cases.extend(
                dict(
                    arm=arm,
                    view=k,
                    size=d,
                    q=u,
                    task=task,
                    a=a,
                    **{str(seed): j for seed, j in zip(SEEDS, h)},
                )
                for u, task, a, h in zip(q, t, y[test], pred)
            )
        for (k, d), vals in scores.items():
            score = vals.mean(1)
            diff = (
                score - scores[("incoming", d)].mean(1)
                if d > 14
                else np.zeros(len(score))
            )
            lo, hi = ci(t, score)
            l, h = ci(t, diff)
            summary.append(
                dict(
                    arm=arm,
                    view=k,
                    d=d,
                    accuracy=score.mean(),
                    sd=vals.mean(0).std(ddof=1),
                    lo=lo,
                    hi=hi,
                    delta=diff.mean() if d > 14 else None,
                    lower=l if d > 14 else None,
                    upper=h if d > 14 else None,
                )
            )
    csvout("analysis/vit-roles.csv", summary)
    csvout("analysis/vit-role-cases.csv", cases)
    print("Checked", len(cases), "rows.")


if __name__ == "__main__":
    main()
