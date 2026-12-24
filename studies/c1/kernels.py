"""CPU-only, post-hoc exact kernel experiment. No tuning or development labels."""

import numpy as np, time, json, pickle, gc
from pathlib import Path
from sklearn.svm import SVC
from learn import fit_data, env, resources, sha
from vote import targets
from classical import pair
from methods import verified, read_json, write_json, csvout, truth, ci, summary
import genome as g


def design(d, n):
    x, y = fit_data()
    if d in (70, 236):
        tr = x[:n]
        te = np.vstack([targets(k) for k in ("development", "evaluation")])
        if d == 236:
            tr, te = g.design(tr), g.design(te)
    else:
        order = read_json("locks/lineage.json")["index"]
        tr = np.vstack(
            [
                verified(
                    f"inputs/rep/{k}.npz",
                    read_json(f"runs/extract-{k}.json")["features"],
                )["features"][:, :d]
                for k, v in order.items()
                if v["start"] < n
            ]
        )
        te = np.vstack(
            [
                verified(
                    f"inputs/blind/{k}.npz",
                    read_json("locks/custody.json")["reader"][k]["blind"],
                )["rep"][:, :d]
                for k in ("development", "evaluation")
            ]
        )
    assert tr.shape == (n, d) and te.shape == (1400, d)
    a, b = pair(tr.astype("f8"), te.astype("f8"))
    return a, b, y[:n]


def fit(n, d):
    out = Path(f"stats/kernels/{n}-{d}")
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.with_suffix(".json").exists():
        return
    a, b, y = design(d, n)
    print("start", n, d, flush=True)
    t = time.perf_counter()
    model = SVC(C=1.0, gamma=1 / d, kernel="rbf", cache_size=1536).fit(a, y)
    elapsed = time.perf_counter() - t
    t = time.perf_counter()
    p = model.predict(b)
    dur = time.perf_counter() - t
    same = None
    if n == 19850 and d in (70, 236):
        old = verified(
            "stats/heads-19850.npz", read_json("runs/heads-19850.json")["sha"]
        )
        same = int(
            (old[{70: "stats", 236: "design"}[d] + "-exact"].argmax(1) == p).sum()
        )
    np.savez_compressed(out.with_suffix(".npz"), pred=p)
    rec = dict(
        n=n,
        d=d,
        n_support=model.n_support_.tolist(),
        fit_s=elapsed,
        latency_s=dur,
        system=env(),
        bytes=len(pickle.dumps(model, protocol=5)),
        train=sha(a),
        test=sha(b),
        labels=sha(y),
        equal=same,
        sha=sha(out.with_suffix(".npz").read_bytes()),
    )
    write_json(out.with_suffix(".json"), rec)
    print("done", n, d, round(elapsed, 1), same, flush=True)


def score():
    from methods import release

    data = truth("evaluation")
    m = data["role"] == "confirm"
    task = data["task"][m]
    y = data["a"][m]
    fixed = release("evaluation")["pooled"].argmax(1)[m]
    results = []
    for n in (19850, 121240):
        for d in (70, 236, 80, 160):
            path = Path(f"stats/kernels/{n}-{d}")
            rec = read_json(path.with_suffix(".json"))
            p = verified(path.with_suffix(".npz"), rec["sha"])["pred"][240:][m]
            hit = p == y
            desc = summary(y, p)
            gap = 100 * ((fixed == y).astype(float) - hit)
            l, h = ci(task, 100 * hit)
            gl, gh = ci(task, gap)
            results.append(
                dict(
                    n=n,
                    d=d,
                    hits=desc["hits"],
                    mean=desc["accuracy"],
                    lwr=l,
                    upr=h,
                    macro_f1=desc["macro_f1"],
                    min_recall=desc["minimum"],
                    gelu=desc["recall"][0],
                    relu=desc["recall"][1],
                    sigmoid=desc["recall"][2],
                    tanh=desc["recall"][3],
                    gap=gap.mean(),
                    gap_lo=gl,
                    gap_hi=gh,
                )
            )
    csvout("analysis/kernel-sensitivity.csv", results)
    print([(r["d"], r["hits"]) for r in results])


if __name__ == "__main__":
    resources(1)
    for n in (19850, 121240):
        for d in (70, 236, 80, 160):
            fit(n, d)
            gc.collect()
    score()
