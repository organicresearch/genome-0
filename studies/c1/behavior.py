"""Behavioral and structural analyses. Members of an intervention family always move together."""

from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from methods import (
    verified,
    read_json,
    write_json,
    csvout,
    ci,
    resampling,
    interval,
    truth,
    release,
)
from design import CLASSES, SEEDS
from quality import data
from learn import resources, extra
import genome as g


def safe_mean(x):
    return float(np.mean(x)) if len(x) else None


def ratio(task, a, m):
    if m.sum() == 0:
        return None
    keys = np.unique(task)
    b = np.array([[a[(task == k) & m].sum(), m[task == k].sum()] for k in keys])
    res = b[resampling(tuple(keys), 10000)].sum(1)
    use = res[:, 1] > 0
    return interval(res[use, 0] / res[use, 1])


def flatten(sub, key):
    return np.concatenate([q[key] for q in sub])


def main():
    resources(1)
    blocks = ["dev", "base0", "base1", "base2", "base3"]
    reader = g.load_reader()
    static = data()
    parts = []
    scale = []
    maxdiff = []
    rechecks = []
    for name in blocks:
        r = read_json(f"runs/behavior-{name}.json")
        assert r["identity_bitwise"]
        rechecks.extend(r["recheck"])
        record = verified(f"outputs/behavior/{name}.npz", r["sha"])
        m = (static["block"] == name) & (static["epoch"] == 15)
        assert (static["row"][m] == np.arange(r["n"])).all()
        np.testing.assert_array_equal(record["summary"], static["raw"][m])
        h = {
            k: static[k][m]
            for k in (
                "task",
                "q",
                "a",
                "domain",
                "role",
                "p",
                "useful",
                "score",
                "nonconstant",
                "dominant",
            )
        }
        n = len(h["a"])
        i = np.arange(n)
        z = record["substitution"]
        ref = z[i, h["a"]]
        pred = z.argmax(-1)
        actual = ref.argmax(-1)
        label = np.repeat(np.arange(10), 40)
        assert z.shape == (n, 4, 400, 10)
        f = h["p"].argmax(1)
        h["accuracy"] = 100 * (actual == label).mean(1)
        h["guess"] = f
        h["match"] = f == h["a"]
        h["varied"] = np.ptp(actual, axis=1) > 0
        h["path"] = record["path"]
        h["raw"] = g.rounded(record["summary"])
        h["agree"] = 100 * (pred == actual[:, None]).mean(-1)
        h["ground"] = 100 * (pred == label).mean(-1)
        h["abslogit"] = np.abs(z.astype(float) - ref[:, None]).mean((-1, -2))
        # Margin of original winning class over the largest alternative, evaluated on both executions.
        top = np.take_along_axis(z, actual[:, None, :, None], axis=-1)[..., 0]
        alternative = np.where(
            np.arange(10)[None, None, None, :] == actual[:, None, :, None], -np.inf, z
        ).max(-1)
        margin = top - alternative
        h["margin"] = np.abs(margin - margin[i, h["a"]][:, None]).mean(-1)
        h["identity"] = np.ones(n, bool)
        perms = record["broken_z"].argmax(-1)
        votes = np.concatenate([actual[:, None, :], perms], axis=1)
        pop = np.stack([(votes == j).sum(1) for j in range(10)], axis=1)
        h["unavoidable"] = 9 - pop.max(1)
        h["multi_floor"] = 100 * h["unavoidable"].mean(1) / 9
        for kind in ("paired", "broken", "scale"):
            use = (h["a"] == 1) if kind == "scale" else np.ones(n, bool)
            t = record[kind + "_z"]
            diff = t - ref[use, None]
            k = record[kind + "_p"]
            y = record[kind + "_s"]
            marg = g.rounded(y.reshape(-1, 70)).reshape(y.shape)
            raw_changed = (marg != h["raw"][use, None]).any(-1)
            path_gap = np.abs(k - h["path"][use, None])
            scale_gap = (path_gap / (1 + np.abs(h["path"][use, None]))).max(2)
            changed = scale_gap > 1.0e-8
            if kind == "scale" or raw_changed.any():
                p2 = g.predict(marg.reshape(-1, 70), reader)["pooled"].reshape(
                    len(t), 8, 4
                )
                reader_change = p2.argmax(-1) != f[use, None]
                q_correct = p2.argmax(-1) == h["a"][use, None]
            else:
                reader_change = np.zeros_like(raw_changed)
                q_correct = np.repeat(h["match"][use, None], 8, axis=1)
            delta = t.argmax(-1) != actual[use, None, :]
            no_match = np.abs(diff) > 1.0e-4 + 1.0e-5 * np.abs(ref[use, None])
            info = dict(
                delta=delta.sum(-1),
                collision_error=(delta.sum(-1) * (~raw_changed)),
                marginal=raw_changed,
                linked=changed,
                maxpath=scale_gap,
                reader=reader_change,
                correct=q_correct,
                mae=np.abs(diff).mean((-1, -2)),
                max_abs=np.abs(diff).max((-1, -2)),
                exceeds=no_match.sum((-1, -2)),
                ground=100 * (t.argmax(-1) == label).mean(-1),
            )
            if kind != "scale":
                for key, u in info.items():
                    h[kind + "_" + key] = u
                if kind == "broken":
                    h["broken_path"] = k
                    h["broken_raw"] = marg
                else:
                    h["paired_path"] = k
                    h["paired_raw"] = marg
            else:
                scale.append(
                    dict(
                        task=h["task"][use],
                        role=h["role"][use],
                        useful=h["useful"][use],
                        match=h["match"][use],
                        **{"scale_" + key: v for key, v in info.items()},
                    )
                )
        parts.append(h)
        del record
    r = {k: flatten(parts, k) for k in parts[0]}
    s = {k: flatten(scale, k) for k in scale[0]}
    reference = truth("evaluation")
    source = reference["source_index"]
    np.testing.assert_array_equal(reference["a"], r["a"][source])
    np.testing.assert_array_equal(reference["q"], r["q"][source])
    np.testing.assert_array_equal(
        release("evaluation")["pooled"].argmax(1), r["guess"][source]
    )
    m = r["role"] == "confirm"
    assert m.sum() == 960
    targets = np.arange(len(m))
    good = r["useful"] & r["varied"]
    wrong = ~r["match"]
    results = []
    conditional = {}

    def subset(label, mask):
        loc = np.where(mask)[0]
        u = r["a"][mask]
        calcs = {}
        choices = [("Genome-0", r["guess"][mask]), ("oracle", u), ("uniform", None)] + [
            (nm, np.full(len(u), j)) for j, nm in enumerate(CLASSES)
        ]
        for method, j in choices:
            values = {}
            for k in ("agree", "ground", "abslogit", "margin"):
                v = r[k]
                values[k] = (
                    v.mean(1)
                    if j is None
                    else v[targets, r["guess"]]
                    if method == "Genome-0"
                    else v[targets, r["a"]]
                    if method == "oracle"
                    else v[:, CLASSES.index(method)]
                )
            result = dict(
                group=label,
                method=method,
                n=len(u),
                images=len(u) * 400,
                activation=100 * np.mean(j == u)
                if j is not None and len(u)
                else 25
                if j is None and len(u)
                else None,
                original=safe_mean(r["accuracy"][mask]),
                **{k: safe_mean(v[mask]) for k, v in values.items()},
            )
            results.append(result)
            if method == "Genome-0" and len(u):
                conditional[label] = {
                    **result,
                    **{
                        k + "_ci": ratio(r["task"][m], v[m], mask[m])
                        if np.any(mask & m)
                        else None
                        for k, v in values.items()
                    },
                    **{
                        k + "_sum": int(np.rint(values[k][mask].sum() * 4))
                        for k in ("agree", "ground")
                    },
                    "original_sum": int(np.rint(r["accuracy"][mask].sum() * 4)),
                }
            if method == "oracle" and len(u):
                assert result["agree"] == 100.0 and result["abslogit"] == 0

    for label, v in [
        ("all", m),
        ("wrong", m & wrong),
        ("useful", m & r["useful"]),
        ("useful_varied", m & good),
        ("useful_varied_wrong", m & good & wrong),
        ("weak", m & ~r["useful"]),
        ("constant", m & ~r["varied"]),
        ("constant_wrong", m & ~r["varied"] & wrong),
        ("variable", m & r["varied"]),
        ("repeat", r["role"] == "repeat"),
    ]:
        subset(label, v)
    for j, lab in enumerate(CLASSES):
        for name, h in [
            ("all", m),
            ("wrong", m & wrong),
            ("useful_varied", m & good),
            ("useful_varied_wrong", m & good & wrong),
        ]:
            subset(name + "_" + lab, h & (r["a"] == j))
    csvout("analysis/behavior.csv", results)
    csvout(
        "analysis/reconstruction-cases.csv",
        [
            dict(
                task=r["task"][i],
                quartet=r["q"][i],
                activation=CLASSES[r["a"][i]],
                predicted=CLASSES[r["guess"][i]],
                useful=int(r["useful"][i]),
                varied=int(r["varied"][i]),
                correct_images=round(4 * r["accuracy"][i]),
                recovered_images=round(4 * r["ground"][i, r["guess"][i]]),
                agreement=round(4 * r["agree"][i, r["guess"][i]]),
                mean_margin_error=r["margin"][i, r["guess"][i]],
                mean_logit_error=r["abslogit"][i, r["guess"][i]],
            )
            for i in np.flatnonzero(m)
        ],
    )
    sym = []
    configs = read_json("runs/behavior-base0.json")["configurations"]
    for kind in ("paired", "broken", "scale"):
        values = s if kind == "scale" else r
        for group, b in [
            ("all", values["role"] == "confirm"),
            ("useful", (values["role"] == "confirm") & values["useful"]),
            ("repeat", values["role"] == "repeat"),
        ]:
            for j, (layer, amount) in enumerate(configs[kind] + [[-1, -1]]):

                def get(key):
                    a = values[kind + "_" + key][b]
                    return a if j == 8 else a[:, j : j + 1]

                x = get("delta")
                task = values["task"][b]
                est = ci(task, 100 * x.mean(1) / 400, 10000)
                sym.append(
                    dict(
                        group=group,
                        kind=kind,
                        layer=layer + 1,
                        amount=amount,
                        n=b.sum(),
                        pairs=x.size,
                        decisions=x.size * 400,
                        flips=x.sum(),
                        rate=100 * x.mean() / 400,
                        lo=est[0],
                        hi=est[1],
                        mae=get("mae").mean(),
                        max_abs=get("max_abs").max(),
                        exceeds=get("exceeds").sum(),
                        summaries_changed=get("marginal").sum(),
                        path_changed=get("linked").sum(),
                        max_path=get("maxpath").max(),
                        pred_changed=get("reader").sum(),
                        correct=get("correct").sum(),
                        initial_correct=values["match"][b].sum(),
                        floor_pct=100 * get("collision_error").mean() / 800,
                        accuracy=get("ground").mean(),
                    )
                )
    csvout("analysis/symmetry.csv", sym)
    assert not r["broken_marginal"][m].any() and not r["paired_marginal"][m].any()
    assert not rechecks
    summary = dict(
        recheck=len(rechecks),
        behavior=conditional,
        controls=[v for v in sym if v["layer"] == 0],
        nine=dict(
            n=m.sum(),
            decisions=int(m.sum() * 400 * 9),
            errors=int(r["unavoidable"][m].sum()),
            floor=float(r["multi_floor"][m].mean()),
            interval=ci(r["task"][m], r["multi_floor"][m]),
        ),
    )
    write_json("analysis/behavior.json", summary)
    # Auxiliary task: decide which kind of wiring a single transformed checkpoint has.
    # Change relative to the source is intentionally not fed to this static readout.
    tr = (r["role"] == "temperature") | (r["role"] == "threshold")

    def examples(sel, mode):
        a, b = (r[k + "_" + mode][sel] for k in ("paired", "broken"))
        labels = np.tile(np.r_[np.zeros(8), np.ones(8)], len(a)).astype(int)
        return np.hstack([a, b]).reshape(-1, a.shape[2]), labels

    aux = {}
    for mode in ["raw", "path"]:
        train, y = examples(tr, mode)
        test, z = examples(m, mode)
        outputs = np.stack(
            [extra(seed).fit(train, y).predict_proba(test)[:, 1] for seed in SEEDS]
        )
        accuracy = 100 * ((outputs >= 0.5) == z).reshape(len(SEEDS), m.sum(), 16).mean(
            2
        )
        aux[mode] = dict(
            train_n=len(y),
            n=len(z),
            mean=accuracy.mean(),
            interval=ci(r["task"][m], accuracy.mean(0)),
            seed=accuracy.mean(1),
            auc=[roc_auc_score(z, a) for a in outputs],
        )
        np.savez_compressed(
            "stats/wiring-" + mode + ".npz", pred=outputs, y=z, tasks=r["task"][m]
        )
    write_json("analysis/static-wiring.json", aux)
    print("static", aux)
    for k in ["all", "wrong", "useful_varied", "useful_varied_wrong"]:
        print(k, [conditional[k][x] for x in ("n", "agree", "original", "ground")])
    print(summary["nine"])


if __name__ == "__main__":
    main()
