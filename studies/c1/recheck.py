"""Independent results check using only saved numerical outputs. Runs without PyTorch or Modal."""

import csv, hashlib, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def table(f):
    return list(csv.DictReader((ROOT / "analysis" / (f + ".csv")).open()))


def report(f):
    return json.loads((ROOT / (f + ".json")).read_text())


def close(a, b, tol=1e-7):
    if not math.isclose(float(a), float(b), abs_tol=tol, rel_tol=1e-8):
        raise AssertionError((a, b))


def verify():
    assert __debug__, "Assertions must be enabled"
    classes = ["gelu", "relu", "sigmoid", "tanh"]
    design = report("locks/design")
    tasks = design["tasks"]
    assert len(tasks) == 64 and len(design["quartets"]) == 350
    for s in ("tiny", "draw", "cifar"):
        c = [e for t in tasks.values() if t["domain"] == s for e in t["classes"]]
        assert len(c) == len(set(c))
    t1 = report("analysis/primary")
    raw = table("primary-cases")
    base = [r for r in raw if r["role"] == "confirm"]
    idx = [j for j, r in enumerate(raw) if r["role"] == "confirm"]
    truth = np.array([classes.index(r["activation"]) for r in base])
    assert len(raw) == 1160 and len(base) == 960
    assert Counter(truth) == {i: 240 for i in range(4)}
    grouped = defaultdict(list)
    starts = defaultdict(list)
    for i, r in enumerate(base):
        assert (
            tasks[r["task"]]["role"] == "confirm"
            and design["quartets"][r["quartet"]]["task"] == r["task"]
        )
        grouped[r["task"]].append(i)
        starts[r["quartet"]].append(i)
    assert len(starts) == 240 and all(
        set(truth[v]) == set(range(4)) and len(v) == 4 for v in starts.values()
    )
    assert len(grouped) == 48 and all(len(v) == 20 for v in grouped.values())
    probs = np.array([[float(r["p_" + c]) for c in classes] for r in base])
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6, rtol=1e-6)
    label = probs.argmax(1)
    assert all(r["genome"] == classes[v] for r, v in zip(base, label))
    hits = label == truth
    forest = np.array([r["forest"] == r["activation"] for r in base])
    assert [int(s.sum()) for s in [hits, forest, hits & ~forest, forest & ~hits]] == [
        775,
        735,
        93,
        53,
    ]
    confusion = np.zeros((4, 4), int)
    np.add.at(confusion, (truth, label), 1)
    assert (
        confusion.tolist() == t1["panel"]["overall"]["readers"]["Genome-0"]["confusion"]
    )
    assert (np.argsort(-probs, axis=1, kind="stable")[:, :2] == truth[:, None]).any(
        1
    ).sum() == 923
    tasks_sorted = sorted(grouped)
    order = np.array([grouped[k] for k in tasks_sorted])
    delta = hits.astype(float) - forest
    task_diff = delta[order].sum(1) * 5
    assert (sum(task_diff > 0), sum(task_diff == 0), sum(task_diff < 0)) == (28, 12, 8)
    close(task_diff.mean(), t1["estimand"]["estimate"])
    assert all(t.startswith("draw") for t in tasks_sorted[:30])
    assert all(t.startswith("tiny") for t in tasks_sorted[30:])
    rng = np.random.default_rng(61603)
    # Sample integer positions, without importing the study's bootstrap implementation.
    samples = np.c_[
        rng.integers(0, 30, size=(50000, 30)), rng.integers(30, 48, size=(50000, 18))
    ]
    weights = np.zeros((len(samples), 48), dtype=np.uint8)
    for col in samples.T:
        weights[np.arange(len(samples)), col] += 1
    weights = weights.astype(float) / 48
    ci = lambda row: np.quantile(weights @ row, [0.025, 0.975])
    limits = ci(task_diff)
    np.testing.assert_allclose(limits, t1["estimand"]["interval"])
    print(
        f"48 tasks, 240 matched starts. Correct {hits.sum()}/960 vs {forest.sum()}/960. Difference {task_diff.mean():.4f} points, interval [{limits[0]:.4f}, {limits[1]:.4f}]"
    )
    lock = report("locks/calibration")
    temp = lock["temp"]
    threshold = lock["chosen"]["cutoff"]
    cal = np.maximum(probs, 1e-12) ** (1 / temp)
    cal /= cal.sum(1, keepdims=True)
    kept = cal.max(1) >= threshold
    assert (sum(kept), sum(kept & ~hits)) == (606, 59)
    assert [int(sum((truth == i) & kept & ~hits)) for i in range(4)] == [58, 1, 0, 0]
    assert sum(r["accepted"] in ("1", "True") for r in table("unknown")) == 122
    print("Selective rule reproduced, including 58 errors on accepted GELU networks.")
    for size, count in [("19850", 39), ("121240", 64)]:
        data = np.load(
            ROOT / "stats" / ("predictions-" + size + ".npz"), allow_pickle=False
        )
        meta = table("benchmarks-" + size)
        assert (
            data["names"].tolist() == [r["method"] for r in meta] and len(meta) == count
        )
        pred = data["pred"][:, :, idx]
        perf = pred == truth
        by_task = 100 * perf.mean(1)[:, order].mean(-1)
        # Each row is an unweighted mean over seeds, followed by a task resample.
        intervals = np.quantile(weights @ by_task.T, [0.025, 0.975], axis=0)
        gaps = np.quantile(
            weights @ (100 * hits[order].mean(1)[:, None] - by_task.T),
            [0.025, 0.975],
            axis=0,
        )
        for i, r in enumerate(meta):
            rep = int(r["seeds"])
            pp = pred[i, :rep]
            close(100 * perf[i, :rep].mean(), r["mean"])
            if rep > 1:
                close(100 * perf[i, :rep].mean(1).std(ddof=1), r["sd"])
            for c, k in enumerate(classes):
                close(100 * perf[i, :rep, truth == c].mean(), r[k])
            fs = []
            worst = []
            for p in pp:
                cm = np.zeros((4, 4), int)
                np.add.at(cm, (truth, p), 1)
                fs.append((2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))).mean())
                worst.append((np.diag(cm) / cm.sum(1)).min())
            close(100 * np.mean(fs), r["macro_f1"])
            close(100 * np.mean(worst), r["minimum"])
            for j, k in enumerate(("lwr", "upr")):
                close(intervals[j, i], r[k])
            for j, k in enumerate(("gap_low", "gap_high")):
                close(gaps[j, i], r[k])
        print(
            "Matched cohort",
            size,
            ":",
            count,
            "method rows, predictions, F1, recalls and paired intervals verified.",
        )
    recon = table("reconstruction-cases")
    assert len(recon) == 960
    assert {(r["quartet"], r["activation"], r["predicted"]) for r in recon} == {
        (r["quartet"], r["activation"], r["genome"]) for r in base
    }
    assert sum(int(r["useful"]) for r in recon) == 595
    for group, flag in [
        ("all", lambda r: True),
        ("wrong", lambda r: r["activation"] != r["predicted"]),
    ]:
        aa = [r for r in recon if flag(r)]
        saved = report("analysis/behavior")["behavior"][group]
        for a, k in [
            ("agreement", "agree"),
            ("correct_images", "original"),
            ("recovered_images", "ground"),
        ]:
            close(sum(int(r[a]) for r in aa) / (4 * len(aa)), saved[k])
    sym = [r for r in table("symmetry") if r["group"] == "all" and int(r["layer"]) > 0]
    for key, n in [("paired", 0), ("broken", 2146917), ("scale", 0)]:
        rr = [r for r in sym if r["kind"] == key]
        assert len(rr) == 8 and sum(int(r["flips"]) for r in rr) == n
        if key != "scale":
            assert sum(int(r["summaries_changed"]) for r in rr) == 0
    print("Behavior, utility subset, and all 24 location/offset cells verified.")
    pool = table("policy-cases")
    assert len(pool) == 3000
    assert set(r["task"] for r in pool if r["stage"] == "reference").isdisjoint(
        r["task"] for r in pool if r["stage"] == "transfer"
    )
    cond = defaultdict(list)
    for r in pool:
        cond[r["stage"], r["q"], r["a"]].append(r)
    assert len(cond) == 500 and all(
        len(g) == 6 and len({(r["initial"], r["order30"]) for r in g}) == 1
        for g in cond.values()
    )
    for k, n in [("plain", 155), ("full", 76), ("grid", 170), ("gridnorm", 85)]:
        test = [r for r in pool if r["stage"] == "transfer" and r["cell"] == k]
        assert len(test) == 200 and sum(r["a"] == r["pred"] for r in test) == n
    probs = defaultdict(list)
    for r in table("policy-probes"):
        probs[r["features"], r["fit"], r["test"]].append(
            [int(r[str(s)] == r["a"]) for s in (4027, 8191, 13007, 20011, 30011)]
        )
    for r in table("policy-transfer"):
        a = probs[r["features"], r["fit"], r["test"]]
        assert len(a) == 200
        close(100 * np.mean(a), r["mean"])
    print(
        "All 96 cross-policy probe rows verified, with 200 task-held-out subjects per condition."
    )
    exact = ROOT / "analysis/kernel-sensitivity.csv"
    if exact.exists():
        for p in table("kernel-sensitivity"):
            pred = np.load(ROOT / f"stats/kernels/{p['n']}-{p['d']}.npz")["pred"][240:][
                idx
            ]
            assert sum(pred == truth) == int(p["hits"])
    return True


if __name__ == "__main__":
    verify()
    print("PASS")
