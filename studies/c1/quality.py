"""Task summaries, trajectories, utility, class-conditional performance and common-support comparisons."""

from pathlib import Path
import sys
import numpy as np
from methods import read_json, write_json, csvout, verified, ci, resampling, interval
from design import DOMAINS, NETS, CLASSES


def data():
    r = verified("stats/trajectory.npz", read_json("locks/trajectory.json")["sha"])
    r["primary"] = (r["role"] == "confirm") & np.isin(
        r["block"], ["base0", "base1", "base2", "base3"]
    )
    r["fixed"] = np.isin(r["block"], ["base0", "base1", "base2", "base3"])
    r["correct"] = r["p"].argmax(1) == r["a"]
    r["nonconstant"] = r["dominant"] < 400
    r["useful"] = r["nonconstant"] & (
        r["hits"] >= np.where(r["domain"] == "draw", 120, 80)
    )
    r["score"] = r["hits"] / 4.0
    r["bin"] = np.minimum(r["hits"] // 40, 9)
    lookup = {
        (k, i, e): j
        for j, (k, i, e) in enumerate(zip(r["block"], r["row"], r["epoch"]))
    }
    r["previous"] = np.array(
        [
            lookup[(k, i, {0: 0, 1: 0, 5: 1, 10: 5, 15: 10, 25: 15, 30: 25}[e])]
            for k, i, e in zip(r["block"], r["row"], r["epoch"])
        ]
    )
    r["initial_row"] = np.array(
        [lookup[(k, i, 0)] for k, i in zip(r["block"], r["row"])]
    )
    r["plateau"] = np.abs(r["score"] - r["score"][r["previous"]]) <= 2
    return r


def index(r, m):
    i = np.flatnonzero(m)
    return i[np.lexsort((r["a"][i] % 4, r["q"][i]))]


def cell(r, net, policy, dom, e=None):
    if policy == "fixed" and net == "cnn":
        b = "base0"
    else:
        b = policy + "-" + net
    if e is None:
        e = 15 if policy == "fixed" else 30
    return (r["block"] == b) & (r["epoch"] == e) & (r["domain"] == dom)


def all_usable(r, m):
    ii = index(r, m)
    assert len(ii) % 4 == 0 and (r["a"][ii].reshape(-1, 4) == np.arange(4)).all()
    assert len(np.unique(r["q"][ii])) == len(ii) // 4
    keep = np.zeros(len(m), bool)
    keep[ii] = np.repeat(r["useful"][ii].reshape(-1, 4).all(1), 4)
    return keep


def pct(v):
    return float(100 * np.mean(v)) if len(v) else None


def prop(r, m):
    return pct(r["correct"][m])


def ratio_ci(task, ok, m, n=50000):
    ids = np.unique(task)
    a = np.array([[sum(ok[task == t] & m[task == t]), sum(m[task == t])] for t in ids])
    if a[:, 1].sum() == 0:
        return None
    b = a[resampling(tuple(ids), n)].sum(1)
    b = b[b[:, 1] > 0]
    return interval(100 * b[:, 0] / b[:, 1])


def quality(r, m):
    if not m.any():
        return dict(
            n=0,
            correct=0,
            recovery=None,
            validation=None,
            sd=None,
            q25=None,
            median=None,
            q75=None,
            constant=0,
            plateau=0,
            useful=0,
            useful_hits=0,
            useful_acc=None,
            weak_hits=0,
            weak_acc=None,
            **{a: 0 for a in CLASSES},
        )
    x = r["score"][m]
    u = r["useful"] & m
    w = (~r["useful"]) & m
    return dict(
        n=m.sum(),
        correct=r["correct"][m].sum(),
        recovery=prop(r, m),
        validation=x.mean(),
        sd=x.std(),
        q25=np.percentile(x, 25),
        median=np.median(x),
        q75=np.percentile(x, 75),
        constant=(~r["nonconstant"][m]).sum(),
        plateau=r["plateau"][m].sum(),
        useful=u.sum(),
        useful_hits=r["correct"][u].sum(),
        useful_acc=prop(r, u),
        weak_hits=r["correct"][w].sum(),
        weak_acc=prop(r, w),
        **{a: int(np.sum(r["a"][m] == i)) for i, a in enumerate(CLASSES)},
    )


def shared_bands(r, m, classes=(0, 1, 2, 3), by_domain=True):
    # Equal mass per class and width-10 validation bin. Leave empty common support explicit.
    total = np.zeros(len(classes))
    performance = np.zeros(len(classes))
    units = 0
    bands = 0
    source_n = 0
    for dom in np.unique(r["domain"][m]) if by_domain else ["all"]:
        f = m & (r["domain"] == dom) if dom != "all" else m
        for b in range(10):
            subset = f & (r["bin"] == b)
            if not subset.any():
                continue
            pieces = [subset & (r["a"] == c) for c in classes]
            n = min(v.sum() for v in pieces)
            if n == 0:
                continue
            bands += 1
            source_n += sum(v.sum() for v in pieces)
            total += n * np.array([prop(r, v) for v in pieces])
            performance += n * np.array([r["score"][v].mean() for v in pieces])
            units += n
    return dict(
        bands=bands,
        equivalent_per_class=units,
        cases_in_bands=source_n,
        recovery=total.mean() / units if units else None,
        class_recovery=total / units if units else None,
        validation=performance / units if units else None,
    )


def main():
    r = data()
    fixed = (r["fixed"]) & (r["epoch"] == 15)
    ar = r["a"]
    ok = r["correct"]
    m = r["primary"] & (r["epoch"] == 15)
    u = r["useful"]
    d = r["domain"]
    result = {}
    terminal = []
    cells = []
    contrasts = []
    consistency = []
    bins = []
    temporal = []
    controls = []
    act_stats = []

    def profile(label, subset):
        base = quality(r, subset)
        complete = all_usable(r, subset)
        task = r["task"][subset]
        stats = {}
        for part, sel in [
            ("all", subset),
            ("useful", subset & u),
            ("weak", subset & ~u),
            ("nonconstant", subset & r["nonconstant"]),
            ("complete", complete),
            ("plateau_useful", subset & u & r["plateau"]),
        ]:
            z = quality(r, sel)
            if subset.sum() > 300 or label in ("tiny", "draw", "cifar"):
                z["ci"] = ratio_ci(task, ok[subset], sel[subset])
            stats[part] = z
        stats["overlap"] = shared_bands(r, subset)
        stats["useful_overlap"] = shared_bands(r, subset & u)
        stats["gelu_relu"] = shared_bands(r, subset & u, (0, 1))
        stats["by_activation"] = {
            k: quality(r, subset & (ar == j)) for j, k in enumerate(CLASSES)
        }
        for b in range(10):
            loc = np.flatnonzero(subset)
            for a, key in [(-1, "any"), *enumerate(CLASSES)]:
                f = subset & (r["bin"] == b)
                if a >= 0:
                    f &= ar == a
                bins.append(
                    dict(panel=label, lower=b * 10, activation=key, **quality(r, f))
                )
        return stats

    result["primary"] = profile("primary", m)
    for dom in DOMAINS:
        result[dom] = profile(dom, fixed & (d == dom))
        for policy in ("fixed", "norm"):
            for net in NETS:
                v = cell(r, net, policy, dom)
                assert v.sum() == 100
                ref = cell(r, "cnn", policy, dom)
                base = cell(r, net, "fixed", dom)
                f = profile(f"{dom}/{policy}/{net}", v)
                tag = dict(domain=dom, policy=policy, arch=net)
                summary = quality(r, v)
                meta = {
                    **tag,
                    **summary,
                    "complete": f["complete"]["n"],
                    "complete_hits": f["complete"]["correct"],
                    "complete_acc": f["complete"]["recovery"],
                    "balanced": f["overlap"]["recovery"],
                    "balanced_per_class": f["overlap"]["equivalent_per_class"],
                    "useful_balanced": f["useful_overlap"]["recovery"],
                    "useful_balanced_per_class": f["useful_overlap"][
                        "equivalent_per_class"
                    ],
                    "gelu_relu": f["gelu_relu"]["recovery"],
                    "gelu_relu_per_class": f["gelu_relu"]["equivalent_per_class"],
                }
                for a, key in enumerate(CLASSES):
                    g = v & (ar == a)
                    meta[f"correct_{key}"] = ok[g].sum()
                    meta[f"useful_{key}"] = u[g].sum()
                cells.append(meta)
                for label, t in [
                    ("same policy versus cnn", ref),
                    ("same architecture versus fixed", base),
                ]:
                    i = index(r, v)
                    j = index(r, t)
                    np.testing.assert_array_equal(r["q"][i], r["q"][j])
                    np.testing.assert_array_equal(ar[i], ar[j])
                    gap = (ok[i].astype(float) - ok[j]) * 100
                    lb, ub = ci(r["task"][i], gap, 10000)
                    contrasts.append(
                        dict(
                            **tag,
                            contrast=label,
                            n=len(i),
                            delta=gap.mean(),
                            lo=lb,
                            hi=ub,
                            validation_delta=(r["score"][i] - r["score"][j]).mean(),
                            both_useful=(u[i] & u[j]).sum(),
                        )
                    )
    for name in np.unique(r["block"]):
        if name in ["unknown"]:
            continue
        cohort = r["block"] == name
        time = r["epoch"][cohort].max()
        terminal.append((name, cohort & (r["epoch"] == time)))
    for label, subset in [
        ("primary", m),
        ("full_primary_matrix", r["primary"] & r["matrix"] & (r["epoch"] == 15)),
        *terminal,
    ]:
        loc = np.where(subset)[0]
        for dom in np.unique(d[loc]):
            for j, key in enumerate(CLASSES):
                for init in [-1, 0, 1, 2, 3]:
                    for opt in [-1, 0, 1]:
                        f = loc[(d[loc] == dom) & (ar[loc] == j)]
                        if init != -1:
                            f = f[r["init"][f] == init]
                        if opt != -1:
                            f = f[r["sgd"][f] == opt]
                        if not len(f):
                            continue
                        mask = np.zeros(len(r["a"]), bool)
                        mask[f] = True
                        act_stats.append(
                            dict(
                                block=label,
                                domain=dom,
                                init_grid=init,
                                optimizer_grid=opt,
                                activation=key,
                                **quality(r, mask),
                            )
                        )
    for label, subset in [
        ("primary", r["primary"]),
        *[(dom, r["fixed"] & (d == dom)) for dom in DOMAINS],
        ("matrix_long", r["block"] == "base0"),
        ("zero", r["block"] == "zero"),
        ("random", r["block"] == "random"),
        *[(f"norm-{net}", r["block"] == "norm-" + net) for net in NETS],
        *[(f"fixed-{net}", r["block"] == "fixed-" + net) for net in NETS[1:]],
    ]:
        for e in np.unique(r["epoch"][subset]):
            if label in ["primary", *DOMAINS] and e > 15:
                continue
            active = subset & (r["epoch"] == e)
            for j, key in [(-1, "any"), *enumerate(CLASSES)]:
                t = active.copy()
                if j >= 0:
                    t &= ar == j
                loc = np.where(t)[0]
                ts = r["task"][loc]
                q = quality(r, t)
                low, high = ci(
                    ts, ok[loc] * 100.0, 50000 if label == "primary" else 5000
                )
                temporal.append(
                    dict(
                        panel=label,
                        activation=key,
                        epoch=e,
                        step=e * 60,
                        lo=low,
                        hi=high,
                        **q,
                    )
                )
                for opt in (-1, 0, 1):
                    if opt != -1 and label.startswith("norm-"):
                        continue
                    for init in (-1, 0, 1, 2, 3):
                        pos = loc
                        if opt >= 0:
                            pos = pos[r["sgd"][pos] == opt]
                        if init >= 0:
                            pos = pos[r["init"][pos] == init]
                        if not len(pos):
                            continue
                        raw = r["raw"][pos].reshape(-1, 10, 7)
                        dif = raw - r["raw"][r["initial_row"][pos]].reshape(-1, 10, 7)
                        pr = r["probe"][pos]
                        controls.append(
                            dict(
                                panel=label,
                                epoch=e,
                                step=e * 60,
                                activation=key,
                                optimizer_grid=opt,
                                init=init,
                                n=len(pos),
                                recovery=pct(ok[pos]),
                                constant=pct(~r["nonconstant"][pos]),
                                validation=r["score"][pos].mean(),
                                mean_weight=np.abs(dif[:, ::2, 0]).mean(),
                                var_weight=dif[:, ::2, 1].mean(),
                                absvar_weight=np.abs(dif[:, ::2, 1]).mean(),
                                mean_bias=np.abs(dif[:, 1::2, 0]).mean(),
                                var_bias=dif[:, 1::2, 1].mean(),
                                absvar_bias=np.abs(dif[:, 1::2, 1]).mean(),
                                low_derivative=100 * pr[:, :, 2].mean(),
                                low_derivative_last=100 * pr[:, -1, 2].mean(),
                                preact_rms=np.sqrt(pr[:, :, 1].mean()),
                            )
                        )
    for block in ("base0", "zero", "random"):
        for e in (0, 1, 5, 10, 15):
            sel = (r["block"] == block) & (r["epoch"] == e)
            for j, key in [(-1, "any"), *enumerate(CLASSES)]:
                loc = index(r, sel & ((ar == j) if j >= 0 else True))
                ref = index(
                    r,
                    (r["block"] == "base0")
                    & (r["epoch"] == e)
                    & ((ar == j) if j >= 0 else True),
                )
                gap = (ok[loc].astype(float) - ok[ref]) * 100
                bounds = ci(r["task"][loc], gap, 10000)
                consistency.append(
                    dict(
                        panel=block,
                        epoch=e,
                        activation=key,
                        n=len(loc),
                        hits=ok[loc].sum(),
                        recovery=pct(ok[loc]),
                        useful=u[loc].sum(),
                        useful_hits=(ok[loc] & u[loc]).sum(),
                        validation=r["score"][loc].mean(),
                        paired_delta=gap.mean(),
                        lo=bounds[0],
                        hi=bounds[1],
                    )
                )
    for name, rows in [
        ("matrix", cells),
        ("architecture-contrasts", contrasts),
        ("utility-bins", bins),
        ("quality-by-recipe", act_stats),
        ("timeline", temporal),
        ("mechanism-cells", controls),
        ("bias", consistency),
    ]:
        csvout("analysis/" + name + ".csv", rows)
    write_json("analysis/quality.json", result)
    print(
        "primary",
        [
            (k, v["n"], v["correct"], v["recovery"])
            for k, v in result["primary"].items()
            if "n" in v
        ],
    )
    for row in cells:
        print(
            *[
                row[k]
                for k in (
                    "domain",
                    "policy",
                    "arch",
                    "correct",
                    "useful",
                    "useful_hits",
                    "complete",
                    "complete_hits",
                )
            ]
        )


if __name__ == "__main__":
    main()
