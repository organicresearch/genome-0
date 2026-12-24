"""Open the shuffled key only after a prediction digest exists. No model selection."""

from pathlib import Path
import csv, argparse, json
import numpy as np
from design import SEEDS, CLASSES
from study import ARMS, TASKS, write, plan
from extended import sha, filehash


def csvout(p, rows):
    with p.open("w", newline="") as f:
        c = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        c.writeheader()
        c.writerows(rows)


def interval(fn, ix):
    a = fn.reshape(20, 20).mean(1)
    low, high = np.percentile(a[ix].mean(1), [2.5, 97.5], method="linear")
    return dict(
        delta=round(float(a.mean()), 8),
        lo=round(float(low), 8),
        hi=round(float(high), 8),
    )


def analyze(bundle, output):
    signed = json.loads((bundle / "signed.json").read_bytes())
    meta = json.loads((bundle / "audit.json").read_bytes())
    assert signed["features"] == meta["features"] == filehash(bundle / "features.npz")
    assert signed["predictions"] == filehash(bundle / "predictions.npz")
    assert signed["utc"] >= meta["collected"]
    assert meta["key"] == filehash(bundle / "key.npz")
    with np.load(bundle / "predictions.npz", allow_pickle=False) as f:
        p = dict(f)
    assert {k: sha(v) for k, v in p.items()} == signed["arrays"]
    with np.load(bundle / "key.npz", allow_pickle=False) as f:
        r = dict(f)
    assert len(r["a"]) == 1600 and np.all((r["hits"] >= 0) & (r["hits"] <= 400))
    assert np.all((r["dominant"] >= 40) & (r["dominant"] <= 400))
    output.mkdir(exist_ok=True, parents=True)
    cases, summary, contrasts, by_task, recall, transfer = [], [], [], [], [], []
    values = {}
    rng = np.random.default_rng(61603)
    ix = np.hstack(
        [
            rng.choice(np.arange(o, o + 10), size=(50000, 10), replace=True)
            for o in (0, 10)
        ]
    )
    assert np.all(ix[:, :10] < 10) and np.all(ix[:, 10:] >= 10)
    q = np.repeat(list(plan()), 4)
    y = np.tile(np.arange(4), 100)
    tasknames = np.repeat(TASKS, 20)
    assert all(q[i].split("-")[0] == tasknames[i] for i in range(400))
    for arm in ARMS:
        use = np.flatnonzero(r["arm"] == arm)
        use = use[np.lexsort((r["a"][use], r["q"][use]))]
        assert np.array_equal(q, r["q"][use]) and np.array_equal(y, r["a"][use])
        if arm == "plain":
            first = use
        for col in ("initial", "order"):
            assert np.array_equal(r[col][first], r[col][use])
            assert len(set(r[col][use])) == 100
            assert (r[col][use].reshape(-1, 4) == r[col][use][::4, None]).all()
        initial = p["start"][use]
        assert (initial.reshape(100, 4, 4) == initial[::4, None, :]).all()
        assert np.array_equal(initial, p["start"][first])
        assert (initial.argmax(1) == y).sum() == 100
        pred = p["end"][use].argmax(1)
        image = r["hits"][use].astype(float) / 4
        const = r["dominant"][use] == 400
        ok = (pred == y).astype(float) * 100
        probe = {}
        for fit in ARMS:
            votes = np.stack([p[f"{fit}-{s}"][use].argmax(1) for s in SEEDS])
            accuracy = (votes == y).astype(float) * 100
            probe[fit] = accuracy
            transfer.append(
                dict(
                    test=arm,
                    fit=fit,
                    n=400,
                    mean=float(accuracy.mean()),
                    sd=float(accuracy.mean(1).std(ddof=1)),
                    **{
                        f"seed{s}": float(v)
                        for s, v in zip(SEEDS, accuracy.mean(1), strict=True)
                    },
                )
            )
        mean = probe[arm].mean(0)
        values[arm] = dict(
            frozen=ok, image=image, matched=mean, plainFit=probe["plain"].mean(0)
        )
        for h, t in enumerate(TASKS):
            subset = tasknames == t
            by_task.append(
                dict(
                    arm=arm,
                    task=t,
                    n=20,
                    constant=int(const[subset].sum()),
                    **{k: float(v[subset].mean()) for k, v in values[arm].items()},
                )
            )
        for dom, idx in [
            ("all", np.arange(400)),
            ("food", np.arange(200)),
            ("hasy", np.arange(200, 400)),
        ]:
            summary.append(
                dict(
                    arm=arm,
                    source=dom,
                    n=len(idx),
                    hits=int((pred[idx] == y[idx]).sum()),
                    init=int((initial[idx].argmax(1) == y[idx]).sum()),
                    constant=int(const[idx].sum()),
                    at_or_below_chance=int((image[idx] <= 10).sum()),
                    sd=float(probe[arm][:, idx].mean(1).std(ddof=1)),
                    **{k: float(v[idx].mean()) for k, v in values[arm].items()},
                )
            )
            for j, cls in enumerate(CLASSES):
                used = idx[y[idx] == j]
                recall.append(
                    dict(
                        arm=arm,
                        source=dom,
                        activation=cls,
                        n=len(used),
                        hits=int((pred[used] == j).sum()),
                        diagnostic_hits=int((probe[arm][:, used] > 0).sum()),
                        fits=5,
                        constant=int(const[used].sum()),
                        **{k: float(v[used].mean()) for k, v in values[arm].items()},
                    )
                )
        for j, z in enumerate(use):
            cases.append(
                dict(
                    row=int(z),
                    task=tasknames[j],
                    q=q[j],
                    arm=arm,
                    activation=CLASSES[y[j]],
                    initial=r["initial"][z].decode(),
                    order=r["order"][z].decode(),
                    final=r["final"][z].decode(),
                    valid_correct=int(r["hits"][z]),
                    valid_dominant=int(r["dominant"][z]),
                    start_pred=CLASSES[initial[j].argmax()],
                    reader=CLASSES[pred[j]],
                    **{
                        key: CLASSES[v[z].argmax()]
                        for key, v in p.items()
                        if key not in ("end", "start")
                    },
                )
            )
    for arm in ("full", "center", "rms"):
        for metric in ("frozen", "image", "matched"):
            d = values["plain"][metric] - values[arm][metric]
            contrasts.append(
                dict(
                    metric=metric,
                    left="plain",
                    right=arm,
                    unit="pp",
                    **interval(d, ix),
                    food=float(d[:200].mean()),
                    hasy=float(d[200:].mean()),
                )
            )
    for arm in ARMS:
        for base in ("frozen", "plainFit"):
            d = values[arm]["matched"] - values[arm][base]
            contrasts.append(
                dict(
                    metric=arm,
                    left="matched",
                    right=base,
                    unit="pp",
                    **interval(d, ix),
                    food=float(d[:200].mean()),
                    hasy=float(d[200:].mean()),
                )
            )
    for name, rows in [
        ("cases", cases),
        ("summary", summary),
        ("recall", recall),
        ("contrasts", contrasts),
        ("tasks", by_task),
        ("transfer", transfer),
    ]:
        csvout(output / (name + ".csv"), rows)
    primary = contrasts[0]
    result = (
        "decline"
        if primary["lo"] > 0
        else "reversal"
        if primary["hi"] < 0
        else "inconclusive"
    )
    write(
        output / "primary.json",
        dict(
            primary=primary,
            status=result,
            n=1600,
            matched=100,
            resamples=50000,
            seed=61603,
            task_index=sha(ix),
            prediction_record=filehash(bundle / "signed.json"),
        ),
    )
    print("Primary", primary, result)
    for s in summary:
        if s["source"] == "all":
            print(s)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    analyze(a.bundle, a.output)
