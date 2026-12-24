"""Known-class calibration and locked rejection operating point. No fitting."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from methods import (
    read_json,
    write_json,
    truth,
    release,
    posteriors,
    interval,
    resampling,
    csvout,
)
from design import CLASSES, UNKNOWN, DOMAINS, NETS
from quality import data, cell, index, ratio_ci
import genome as g


def measure(p, y, task, cut):
    right = p.argmax(1) == y
    c = p.max(1)
    bins = np.minimum(9, (10 * c).astype(int))
    brier = ((p - np.eye(4)[y]) ** 2).sum(1)
    log = -np.log(p[np.arange(len(y)), y].clip(1e-12))
    accept = c >= cut
    rows = []
    for j in range(10):
        b = bins == j
        rows.append(
            dict(
                lower=j / 10,
                n=b.sum(),
                mean_confidence=c[b].mean() if b.any() else None,
                accuracy=right[b].mean() if b.any() else None,
            )
        )
    v = np.column_stack(
        [
            brier,
            log,
            c,
            right,
            accept,
            accept & ~right,
            *[(c - right) * (bins == j) for j in range(10)],
        ]
    )
    keys = np.unique(task)
    values = np.array([v[task == s].sum(0) for s in keys])
    assert len(set(np.unique(task, return_counts=True)[1])) == 1
    sample = resampling(tuple(keys), 20000, 61604)
    blocks = []
    for ix in np.array_split(sample, 20):
        b = values[ix].sum(1) / len(p)
        blocks.append(
            np.column_stack(
                [
                    b[:, :5],
                    b[:, 5] / np.maximum(b[:, 4], 1e-12),
                    np.abs(b[:, 6:]).sum(1),
                ]
            )
        )
    lo, hi = interval(np.vstack(blocks))
    avg = v.mean(0)
    est = list(avg[:5]) + [avg[5] / avg[4] if avg[4] else None, np.abs(avg[6:]).sum()]
    report = {
        k: dict(value=q, lo=l, hi=h)
        for k, q, l, h in zip(
            ["brier", "log_loss", "confidence", "accuracy", "coverage", "risk", "ece"],
            est,
            lo,
            hi,
        )
    }
    for j, b in enumerate(rows):
        m = bins == j
        if b["n"]:
            b["interval"] = ratio_ci(task, right, m, 10000)
        else:
            b["interval"] = None
    report.update(
        bins=rows,
        accepted=accept.sum(),
        errors=(accept & ~right).sum(),
        answered_correct=(accept & right).sum(),
        n=len(p),
    )
    return report


def point(mask, score, a, cut):
    y = a[mask]
    rt = score[mask].argmax(1) == y
    ok = score[mask].max(1) >= cut
    return dict(
        n=int(mask.sum()),
        accepted=int(ok.sum()),
        errors=int((ok & ~rt).sum()),
        coverage=100 * ok.mean(),
        risk=100 * (1 - rt[ok].mean()) if ok.any() else None,
        false_reject=100 * (1 - ok.mean()),
    )


def schema():
    valid = {"flat": np.zeros((1, 10853), dtype="f4")}
    g.read_records(valid)
    samples = [
        ("width", {"flat": np.zeros((1, 10854))}),
        ("missing_pair", {str(i): np.zeros((1, 1)) for i in range(8)}),
        ("extra_pair", {str(i): np.zeros((1, 1)) for i in range(12)}),
        ("integer", {"flat": np.zeros((1, 10853), dtype=int)}),
        ("negative_variance", {"stats": np.full((1, 70), -2.0)}),
        ("nonmonotone", {"stats": np.arange(70, 0, -1, dtype=float)[None]}),
        ("nan", {"stats": np.full((1, 70), np.nan)}),
        ("short_statistics", {"stats": np.zeros((1, 69))}),
        ("extra_key", {**valid, "activation": np.ones((1, 1))}),
    ]
    checks = {}
    for k, v in samples:
        try:
            g.read_records(v)
        except ValueError as e:
            checks[k] = str(e)
        else:
            raise AssertionError(k)
    return checks


def discrimination(k, u, t, c):
    y = np.r_[np.zeros(len(k)), np.ones(len(u))]
    x = 1 - np.r_[k, u]
    z = x > 1.0 - c
    tp = (z & (y == 1)).sum()
    return dict(
        known=len(k),
        unknown=len(u),
        auroc=roc_auc_score(y, x),
        average_precision=average_precision_score(y, x),
        false_accept=int((u >= c).sum()),
        far=float((u >= c).mean()),
        known_rejected=int((k < c).sum()),
        frr=float((k < c).mean()),
        precision=tp / z.sum() if z.sum() else None,
        recall=tp / len(u),
    )


def main():
    params = read_json("locks/calibration.json")
    t = float(params["temp"])
    c = params["chosen"]["cutoff"]
    outcomes = truth("evaluation")
    allp = release("evaluation")["pooled"]
    mask = outcomes["role"] == "confirm"
    raw = allp[mask]
    y = outcomes["a"][mask]
    task = outcomes["task"][mask]
    p = posteriors(raw, t)
    report = dict(
        rule={k: v for k, v in params.items() if k != "curve"},
        schema=schema(),
        uncalibrated=measure(raw, y, task, c),
        calibrated=measure(p, y, task, c),
        by_class={a: point(y == i, p, y, c) for i, a in enumerate(CLASSES)},
    )
    report["test_pass"] = bool(
        params["feasible"]
        and report["calibrated"]["risk"]["value"] <= 0.1
        and min([v["coverage"] for v in report["by_class"].values()]) >= 25
    )
    r = data()
    pr = posteriors(r["p"], t)
    curves = []
    coverage = []
    for key, m, score, lab in [("primary", np.ones(len(y), dtype=bool), p, y)] + [
        (f"{dom}/{policy}/{arch}", cell(r, arch, policy, dom), pr, r["a"])
        for dom in DOMAINS
        for policy in ("fixed", "norm")
        for arch in NETS
    ]:
        for j, name in [(-1, "all"), *enumerate(CLASSES)]:
            f = m if j == -1 else m & (lab == j)
            coverage.append(
                dict(panel=key, activation=name, cut=c, **point(f, score, lab, c))
            )
            if key == "primary":
                for thresh in sorted({c, *np.arange(0.25, 1.0001, 0.01)}):
                    curves.append(
                        dict(
                            panel=key,
                            activation=name,
                            cut=thresh,
                            **point(f, score, lab, thresh),
                        )
                    )
    csvout("analysis/coverage.csv", coverage)
    csvout("analysis/risk-coverage.csv", curves)
    k = index(r, (r["block"] == "base0") & (r["epoch"] == 15))
    u = index(r, (r["block"] == "unknown") & (r["epoch"] == 15))
    np.testing.assert_array_equal(r["q"][k], r["q"][u])
    np.testing.assert_equal(r["a"][k] + 4, r["a"][u])
    known = pr[k].max(1)
    unknown = pr[u].max(1)
    report["ood"] = discrimination(known, unknown, t, c)

    # Exact AUC decomposition as pairwise wins between two task mixtures. Repeated-task resampling.
    def auc_ci(f):
        tasks = np.unique(r["task"][k][f])
        aa = np.stack([1 - known[f & (r["task"][k] == j)] for j in tasks])
        bb = np.stack([1 - unknown[f & (r["task"][k] == j)] for j in tasks])
        pair = bb[:, None, :, None] - aa[None, :, None, :]
        w = (1.0 * (pair > 0) + 0.5 * (pair == 0)).mean((2, 3))
        idx = resampling(tuple(tasks), 10000, 648)
        res = w[idx[:, :, None], idx[:, None, :]].mean((1, 2))
        return interval(res)

    report["ood"]["interval"] = auc_ci(np.ones(len(k), bool))
    report["ood_by_source"] = {
        dom: discrimination(
            known[r["domain"][k] == dom], unknown[r["domain"][u] == dom], t, c
        )
        for dom in DOMAINS
    }
    report["ood_by_op"] = {
        a: discrimination(known, unknown[r["a"][u] == j], t, c)
        for j, a in enumerate(UNKNOWN, 4)
    }
    report["ood"]["far_interval"] = (
        ratio_ci(r["task"][u], unknown >= c, np.ones(len(u), bool), 20000) / 100
    )
    csvout(
        "analysis/unknown.csv",
        [
            dict(
                q=r["q"][i],
                domain=r["domain"][i],
                operation=UNKNOWN[int(r["a"][i]) - 4],
                confidence=pr[i].max(),
                predicted=CLASSES[pr[i].argmax()],
                accepted=int(pr[i].max() >= c),
                validation=r["score"][i],
            )
            for i in u
        ],
    )
    write_json("analysis/calibration.json", report)
    for k in ("calibrated", "uncalibrated"):
        s = report[k]
        print(k, s["accepted"], s["errors"], s["risk"], s["brier"], s["ece"])
    print(
        "class",
        [(k, v["accepted"], v["errors"]) for k, v in report["by_class"].items()],
    )
    print("gate", report["test_pass"], "ood", report["ood"])


if __name__ == "__main__":
    main()
