"""Reconstruct decisions on the six held-out 30-epoch groups without refitting."""

import csv
import numpy as np
from design import SEEDS, CLASSES
from extended import CONDITIONS
from methods import ci, verified, csvout, read_json, write_json
from quality import ratio_ci


def rows(k):
    with open("analysis/" + k + ".csv") as f:
        return list(csv.DictReader(f))


def main():
    frozen = {
        (r["cell"], r["q"], int(r["a"])): r
        for r in rows("policy-cases")
        if r["stage"] == "transfer"
    }
    probe = {
        (r["test"], r["fit"], r["q"], int(r["a"])): r
        for r in rows("policy-probes")
        if r["features"] == "design"
    }
    subject = []
    results = []
    sym = []
    diff = []
    for k in CONDITIONS:
        name = "replicate-" + k
        h = read_json("runs/behavior-" + name + ".json")
        assert h["identity_bitwise"] and all(item["fp64"] == 0 for item in h["recheck"])
        ref = verified("outputs/" + name + ".npz", h["cfg"]["sha"])
        w = verified("outputs/behavior/" + name + ".npz", h["sha"])
        assert np.array_equal(w["summary"], ref["stats"][:, -1])
        q = ref["q"]
        a = ref["a"].astype(int)
        ii = np.arange(len(a))
        task = np.array([v.split("-")[0] for v in q])
        meta = [frozen[k, i, j] for i, j in zip(q, a)]
        assert all(m["hash30"] == p.decode() for m, p in zip(meta, ref["hash30"]))
        fixed = np.array([int(r["pred"]) for r in meta])[None]

        def lookup(what):
            return np.array(
                [
                    [int(probe[k, what, i, j][str(s)]) for i, j in zip(q, a)]
                    for s in SEEDS
                ]
            )

        procedures = {
            "frozen": fixed,
            "same": lookup(k),
            "pooled": lookup("pooled"),
            "except": lookup("except-" + k),
            "oracle": a[None],
            "uniform": np.tile(np.arange(4)[:, None], (1, len(a))),
            **{c: np.full((1, len(a)), j) for j, c in enumerate(CLASSES)},
        }
        pred = w["substitution"].argmax(-1)
        original = pred[ii, a]
        truth = np.repeat(np.arange(10), 40)
        oracle = 100 * (original == truth).mean(1)
        accuracy = 100 * (pred == truth).mean(2)
        agree = 100 * (pred == original[:, None]).mean(2)
        v = w["substitution"]
        logits = v[ii, a]
        mae = np.abs(v - logits[:, None]).mean((2, 3), dtype="f8")
        for proc, b in procedures.items():
            matched = a == b
            rec = matched.mean(0) * 100
            acc = accuracy[ii, b].mean(0)
            agr = agree[ii, b].mean(0)
            gap = mae[ii, b].mean(0)
            if proc == "frozen":
                tracker = np.column_stack([rec, acc, agr])
            paired = np.column_stack([rec, acc, agr]) - tracker
            delta = paired.mean(0)
            lo, hi = ci(task, paired, reps=10000)
            diff.append(
                dict(
                    policy=k,
                    method=proc,
                    **{
                        field + suffix: v[j]
                        for j, field in enumerate(("rec", "acc", "agr"))
                        for suffix, v in [("Delta", delta), ("Lo", lo), ("Hi", hi)]
                    },
                )
            )
            for c, sel in [
                ("all", np.ones(len(a), bool)),
                *[(c, a == j) for j, c in enumerate(CLASSES)],
            ]:
                wrong = (~matched) & sel
                low, high = ci(
                    task[sel], np.column_stack([rec, acc, agr])[sel], reps=10000
                )
                results.append(
                    dict(
                        policy=k,
                        method=proc,
                        activation=c,
                        n=sel.sum(),
                        original=oracle[sel].mean(),
                        recovery=rec[sel].mean(),
                        acc=acc[sel].mean(),
                        agreement=agr[sel].mean(),
                        mae=gap[sel].mean(),
                        wrong_per_fit=wrong.sum() / len(matched),
                        agree_if_wrong=agree[ii, b][wrong].mean()
                        if wrong.any()
                        else None,
                        recLow=low[0],
                        recHigh=high[0],
                        accLow=low[1],
                        accHigh=high[1],
                        agreeLow=low[2],
                        agreeHigh=high[2],
                    )
                )
            for n in ii:
                subject.append(
                    dict(
                        policy=k,
                        method=proc,
                        q=q[n],
                        a=a[n],
                        recovered=rec[n],
                        original=oracle[n],
                        acc=acc[n],
                        agreement=agr[n],
                        mae=gap[n],
                    )
                )
        for op in ("paired", "broken"):
            after = w[op + "_z"]
            labels = after.argmax(-1)
            assert np.array_equal(
                np.broadcast_to(w["summary"][:, None], w[op + "_s"].shape).round(10),
                w[op + "_s"].round(10),
            ) or np.allclose(
                w[op + "_s"], w["summary"][:, None], rtol=1e-11, atol=1e-11
            )
            import genome as g

            assert np.all(g.rounded(w["summary"])[:, None] == g.rounded(w[op + "_s"]))
            m = labels != original[:, None]
            z = np.abs(after - logits[:, None])
            share = 100 * m.mean((1, 2))
            lo, hi = ci(task, share, reps=10000)
            ballots = np.concatenate([original[:, None], labels], axis=1)
            minority = 9 - np.stack([(ballots == j).sum(1) for j in range(10)], 1).max(
                1
            )
            sym.append(
                dict(
                    policy=k,
                    op=op,
                    n=m.size,
                    flips=m.sum(),
                    rate=share.mean(),
                    lo=lo,
                    hi=hi,
                    half=share.mean() / 2,
                    multi=100 * minority.mean() / 9,
                    maxerr=z.max(),
                    over_tol=(z > (1e-4 + 1e-5 * np.abs(logits[:, None]))).sum(),
                    rechecks=len(h["recheck"]),
                )
            )
    csvout("analysis/policy-reconstruction.csv", results)
    csvout("analysis/policy-changes.csv", diff)
    csvout("analysis/policy-reconstruction-cases.csv", subject)
    csvout("analysis/policy-symmetry.csv", sym)


if __name__ == "__main__":
    main()
