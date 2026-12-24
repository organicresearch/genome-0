"""Calibration and model ranking use development subjects only."""

from pathlib import Path
import numpy as np, json, sys
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from vote import primary_file
from learn import sha


def tscale(p, t):
    return softmax(np.log(p.clip(1e-12, 1.0)) / t, axis=1)


def data():
    k = "development"
    f = Path("outputs/truth") / (k + ".npz")
    assert (
        sha(f.read_bytes())
        == json.load(open("locks/custody.json"))["reader"][k]["identity"]
    )
    with np.load(f) as q:
        assert set(q["role"]) == {"temperature", "threshold"}
        return q["a"], q["role"] == "temperature"


def fit():
    y, dev = data()
    p = primary_file("development")["pooled"]

    def loss(t):
        return -np.log(tscale(p[dev], t)[np.arange(dev.sum()), y[dev]]).mean()

    r = minimize_scalar(
        loss, bounds=(0.1, 10.0), method="bounded", options={"xatol": 1e-9}
    )
    assert r.success
    probs = tscale(p[~dev], r.x)
    truth = y[~dev]
    conf = probs.max(1)
    acc = probs.argmax(1) == truth

    def metrics(c):
        m = conf >= c
        return dict(
            cutoff=float(c),
            answered=int(m.sum()),
            risk=float(1 - acc[m].mean()) if m.any() else None,
            coverage=[float(m[truth == k].mean()) for k in range(4)],
        )

    candidates = [metrics(c) for c in np.unique(conf)]
    viable = [
        v for v in candidates if v["risk"] <= 0.1 + 1e-12 and min(v["coverage"]) >= 0.25
    ]
    chosen = viable[0] if viable else metrics(0.8)
    record = dict(
        sha=sha(p),
        n_fit=int(dev.sum()),
        n_choose=int((~dev).sum()),
        temp=float(r.x),
        unscaled=float(loss(1.0)),
        scaled=float(loss(r.x)),
        feasible=bool(viable),
        chosen=chosen,
        n_feasible=len(viable),
        curve=candidates,
    )
    path = Path("locks/calibration.json")
    if not path.exists():
        path.write_text(json.dumps(record, indent=1))
    else:
        assert json.load(path.open()) == record
    print({k: v for k, v in record.items() if k != "curve"})


if __name__ == "__main__":
    fit()
