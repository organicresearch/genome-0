"""Paired inference. Task labels, never row indices, define the independent blocks."""

from pathlib import Path
from functools import lru_cache
import json, csv, hashlib
import numpy as np
from scipy.stats import t as student
from scipy.special import softmax


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)

    def conv(q):
        if isinstance(q, np.ndarray):
            return q.tolist()
        if isinstance(q, np.generic):
            return q.item()
        raise TypeError(str(type(q)))

    p.write_text(json.dumps(x, indent=1, default=conv, allow_nan=False) + "\n")


def csvout(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def filehash(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(path, sha=None):
    if sha is not None:
        assert filehash(path) == sha, path
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def truth(role):
    m = read_json("locks/custody.json")["reader"][role]
    return verified(f"outputs/truth/{role}.npz", m["identity"])


def release(role):
    m = read_json(f"locks/{role}-release.json")
    return verified(f"stats/release-{role}.npz", m["sha"])


def summary(y, pred):
    matrix = np.bincount(4 * y.astype(int) + pred, minlength=16).reshape(4, 4)
    correct = np.diag(matrix)
    n = matrix.sum(1)
    recall = correct / n.clip(1)
    f1 = 2 * correct / (n + matrix.sum(0)).clip(1)
    return dict(
        n=int(n.sum()),
        hits=int(correct.sum()),
        accuracy=100 * correct.sum() / n.sum(),
        macro_f1=100 * f1.mean(),
        minimum=100 * recall.min(),
        recall=100 * recall,
        counts=n,
        confusion=matrix,
    )


def strat(t):
    return t.rstrip("0123456789")


def blocked(tasks, x):
    keys = np.unique(tasks)
    return keys, np.stack([x[tasks == t].mean(axis=0) for t in keys])


@lru_cache(10)
def resampling(names, reps=50000, seed=61603):
    rng = np.random.default_rng(seed)
    domains = np.array([strat(t) for t in names])
    return np.hstack(
        [
            rng.choice(
                np.flatnonzero(domains == s),
                size=(reps, int(sum(domains == s))),
                replace=True,
            )
            for s in sorted(set(domains))
        ]
    ).astype(np.int16)


def interval(vals):
    return np.percentile(vals, [2.5, 97.5], axis=0)


def ci(tasks, x, reps=50000, seed=61603):
    keys, values = blocked(tasks, np.array(x, float))
    return interval(values[resampling(tuple(keys), reps, seed)].mean(1))


def strat_t(names, values):
    domains = np.array([strat(t) for t in names])
    vs = []
    dfs = []
    for d in np.unique(domains):
        rows = values[domains == d]
        vs.append(len(rows) * np.var(rows, ddof=1) / len(values) ** 2)
        dfs.append(len(rows) - 1)
    se = float(np.sqrt(sum(vs)))
    avg = values.mean()
    if se == 0:
        return dict(mean=avg, se=se, df=None, p=1.0 if avg == 0 else None, ci=None)
    df = sum(vs) ** 2 / sum(v * v / d for v, d in zip(vs, dfs))
    return dict(
        mean=avg,
        se=se,
        df=df,
        p=2 * student.sf(abs(avg / se), df),
        ci=avg + student.ppf([0.025, 0.975], df) * se,
    )


def holm(ps):
    order = np.argsort(ps, kind="stable")
    return np.minimum(
        1, np.maximum.accumulate(np.asarray(ps)[order] * np.arange(len(ps), 0, -1))
    )[np.argsort(order)]


def posteriors(p, temp):
    return softmax(np.log(np.clip(p, 1.0e-12, 1.0)) / temp, axis=1)
