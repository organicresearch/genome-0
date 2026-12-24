"""The frozen contrast, with a separate diagnostic against the older CPU refit."""

from pathlib import Path
import numpy as np
from methods import (
    read_json,
    write_json,
    csvout,
    truth,
    release,
    verified,
    summary,
    blocked,
    resampling,
    interval,
    strat_t,
    ci,
    holm,
)
from design import CLASSES, SEEDS


def core():
    assert (
        Path("locks/calibration.json").exists()
        and Path("locks/components.json").exists()
    )
    focus = truth("evaluation")
    pred = release("evaluation")
    y = focus["a"]
    task = focus["task"]
    domain = focus["domain"]
    q = focus["q"]
    mask = focus["role"] == "confirm"
    assert mask.sum() == 960 and len(y) == 1160
    assert len(set(task[mask])) == 48 and len(set(q[mask])) == 240
    primary = pred["pooled"].argmax(1)
    forest = pred["forest"].argmax(1)
    neural = pred["neural"].argmax(1)
    cpu = verified(
        "stats/classical/verify-236-3347.npz",
        read_json("stats/classical/verify-236-3347.json")["sha"],
    )["scores"][240:].argmax(1)
    v = (primary == y).astype(float)
    diff = (v - (forest == y)) * 100
    panel = {}
    for name, m in [
        ("overall", mask),
        ("tiny", domain == "tiny"),
        ("draw", domain == "draw"),
        ("cifar", ~mask),
    ]:
        cases = task[m]
        results = {}
        for k, pr in [
            ("Genome-0", primary),
            ("forest", forest),
            ("neural", neural),
            ("CPU", cpu),
        ]:
            ok = pr[m] == y[m]
            delta = (v[m] - ok) * 100
            results[k] = summary(y[m], pr[m]) | dict(
                interval=ci(cases, 100.0 * ok),
                genome_delta=delta.mean(),
                delta_ci=ci(cases, delta),
                wins=(delta > 0).sum(),
                losses=(delta < 0).sum(),
            )
        score = pred["pooled"][m]
        top2 = (np.argsort(-score, axis=1, kind="stable")[:, :2] == y[m, None]).any(1)
        panel[name] = dict(
            readers=results, top2=int(top2.sum()), top2_interval=ci(cases, top2 * 100.0)
        )
    keys, d = blocked(task[mask], diff[mask])
    assert np.all(np.unique(task[mask], return_counts=True)[1] == 20)
    idx = resampling(tuple(keys))
    by_start = np.stack(
        [[diff[q == j].mean() for j in sorted(set(q[task == k]))] for k in keys]
    )
    assert by_start.shape == (48, 5)
    np.testing.assert_allclose(d, by_start.mean(1))
    rng = np.random.default_rng(61604)
    hier = []
    for ii in np.array_split(idx, 50):
        jj = rng.integers(5, size=(*ii.shape, 5))
        hier.extend(by_start[ii[:, :, None], jj].mean((1, 2)))
    delta_ci = interval(d[idx].mean(1))
    strata = np.array([k.startswith("tiny") for k in keys])
    domain_mean = (d[idx][:, strata].mean(1) + d[idx][:, ~strata].mean(1)) / 2
    secondary = []
    for c, m in [("tiny", domain == "tiny"), ("draw", domain == "draw")] + [
        (a, mask & (y == i)) for i, a in enumerate(CLASSES)
    ]:
        cols, values = blocked(task[m], diff[m])
        secondary.append(
            dict(
                name=c,
                n=int(m.sum()),
                interval=ci(task[m], diff[m]),
                **strat_t(cols, values),
            )
        )
    for r, p in zip(
        secondary, holm([1 if r["p"] is None else r["p"] for r in secondary])
    ):
        r["holm"] = p
    pairs = []
    for seed in SEEDS:
        p = Path(f"stats/readers/121240-combo-{seed}")
        r = verified(p.with_suffix(".npz"), read_json(p.with_suffix(".json"))["sha"])
        a, b = (r[k][240:].argmax(1)[mask] for k in ("pooled", "forest"))
        u, z = (a == y[mask]), (b == y[mask])
        gap = (u.astype(float) - z) * 100
        pairs.append(
            dict(
                seed=seed,
                hits=u.sum(),
                trees=z.sum(),
                delta=gap.mean(),
                interval=ci(task[mask], gap),
                wins=int((gap > 0).sum()),
                losses=int((gap < 0).sum()),
            )
        )
    effects = [p["delta"] for p in pairs]
    gate = float(d.mean()) >= 3 and float(delta_ci[0]) > 0
    views = panel["overall"]["readers"]
    report = dict(
        panel=panel,
        estimand=dict(
            estimate=d.mean(),
            interval=delta_ci,
            hierarchical=interval(hier),
            sign_positive=(d > 0).sum(),
            ties=(d == 0).sum(),
            negative=(d < 0).sum(),
            sd=d.std(ddof=1),
            strat_t=strat_t(keys, d),
            equal_domain=(d[strata].mean() + d[~strata].mean()) / 2,
            equal_domain_ci=interval(domain_mean),
            leave_one_range=[np.min((d.sum() - d) / 47), np.max((d.sum() - d) / 47)],
        ),
        secondary=secondary,
        refits=pairs,
        seed_mean=np.mean(effects),
        seed_sd=np.std(effects, ddof=1),
        primary_pass=gate,
        worst_delta=views["Genome-0"]["minimum"] - views["forest"]["minimum"],
    )
    rows = []
    for k in sorted(set(task)):
        u = task == k
        rows.append(
            dict(
                task=k,
                domain=domain[u][0],
                n=u.sum(),
                genome=int(v[u].sum()),
                forest=int(sum(forest[u] == y[u])),
                cpu=int(sum(cpu[u] == y[u])),
                neural=int(sum(neural[u] == y[u])),
                wins=int(sum(diff[u] > 0)),
                losses=int(sum(diff[u] < 0)),
                gap=float(diff[u].mean()),
                **{c: float(diff[u & (y == i)].mean()) for i, c in enumerate(CLASSES)},
            )
        )
    csvout("analysis/paired-tasks.csv", rows)
    csvout(
        "analysis/primary-cases.csv",
        [
            dict(
                case=i,
                role=focus["role"][i],
                task=task[i],
                quartet=q[i],
                activation=CLASSES[y[i]],
                genome=CLASSES[primary[i]],
                forest=CLASSES[forest[i]],
                neural=CLASSES[neural[i]],
                cpu=CLASSES[cpu[i]],
                **{f"p_{lab}": pred["pooled"][i, j] for j, lab in enumerate(CLASSES)},
            )
            for i in range(len(y))
        ],
    )
    write_json("analysis/primary.json", report)
    print("Primary", report["estimand"])
    print("Replicates", effects, "pass", gate)
    for name, r in panel.items():
        print(
            name,
            [v["hits"] for v in r["readers"].values()],
            r["readers"]["forest"]["delta_ci"],
        )


if __name__ == "__main__":
    core()
