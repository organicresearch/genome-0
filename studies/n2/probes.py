"""Lock the diagnostic estimators against pre-existing C1 data without accessing N2."""

import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from design import SEEDS
from extended import filehash, sha, assignment
from study import ARMS, HERE, write, stamps
import genome as g


def reference(c1, out):
    for line in (HERE / "C1.sha256").read_text().splitlines():
        h, k = line.split()
        assert filehash(c1 / k) == h, k
    dataset = {}
    for u, mode in enumerate(("ref", "old")):
        for arm in ARMS:
            name = (
                {"full": "norm-cnn"}.get(arm, "extend-" + arm)
                if u == 0
                else "replicate-" + arm
            )
            qs = sorted(assignment()["extend-plain" if u == 0 else "replicate-plain"])
            p = c1 / "outputs" / (name + ".npz")
            assert (
                filehash(p)
                == json.loads((c1 / "runs" / (name + ".json")).read_bytes())["sha"]
            )
            with np.load(p, allow_pickle=False) as f:
                ix = np.lexsort((f["a"], f["q"]))
                q = f["q"][ix]
                a = f["a"][ix]
                assert np.array_equal(q, np.repeat(qs, 4)) and np.array_equal(
                    a, np.tile(np.arange(4), len(qs))
                )
                dataset[mode + "-" + arm] = g.rounded(f["stats"][ix, -1])
                if arm == "plain":
                    for key in ("q", "a", "initial", "order30"):
                        dataset[mode + "-" + key] = f[key][ix]
                for key in ("q", "a", "initial", "order30"):
                    assert np.array_equal(dataset[mode + "-" + key], f[key][ix])
    for k in ("q", "initial", "order30"):
        assert set(dataset["old-" + k]).isdisjoint(set(dataset["ref-" + k]))
    keys = {
        (q, int(a)): j
        for j, (q, a) in enumerate(zip(dataset["old-q"], dataset["old-a"], strict=True))
    }
    z = np.full((4, 4, 5, 200), -1, dtype="i1")
    with (c1 / "analysis/policy-probes.csv").open() as f:
        for r in csv.DictReader(f):
            if (
                r["features"] != "design"
                or r["fit"] not in ARMS
                or r["test"] not in ARMS
            ):
                continue
            i, j = ARMS.index(r["fit"]), ARMS.index(r["test"])
            h = keys[(r["q"], int(r["a"]))]
            assert (z[i, j, :, h] == -1).all()
            z[i, j, :, h] = [int(r[str(v)]) for v in SEEDS]
    assert z.min() >= 0 and z.max() < 4
    dataset["previous"] = z
    np.savez_compressed(out, **dataset)


def fit(r):
    # Exactly learn.extra, with n_jobs set to 1 as in followup.py.
    readers = {}
    digests = {}
    train = r["ref-a"].astype(int)
    assert len(train) == 300 and len(set(r["ref-q"])) == 75
    old = g.design(np.vstack([r["old-" + k] for k in ARMS]))
    for i, arm in enumerate(ARMS):
        x = g.design(r["ref-" + arm])
        for j, s in enumerate(SEEDS):
            key = arm + "-" + str(s)
            model = ExtraTreesClassifier(
                n_estimators=96,
                min_samples_leaf=3,
                max_depth=21,
                max_features="sqrt",
                random_state=s,
                n_jobs=1,
            ).fit(x, train)
            p = model.predict(old).reshape(4, 200)
            assert np.array_equal(p, r["previous"][i, :, j]), key
            h = hashlib.sha256()
            for tree in model.estimators_:
                for a in (
                    "children_left",
                    "children_right",
                    "feature",
                    "threshold",
                    "value",
                ):
                    h.update(np.ascontiguousarray(getattr(tree.tree_, a)))
            digests[key] = h.hexdigest()
            readers[key] = model
    note = dict(
        hash=digests,
        inputs={k: sha(r[k]) for k in r.keys()},
        historic_decisions=int(r["previous"].size),
        sklearn=sklearn.__version__,
        np=np.__version__,
    )
    return readers, note


def locked(fn, record):
    with np.load(fn, allow_pickle=False) as r:
        readers, note = fit(dict(r))
    assert note == json.loads(record.read_bytes())["frozen"]
    return readers


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--extract",
        type=Path,
        help="Optional source C1 folder. Otherwise use supplied reference.npz",
    )
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    fn = a.dest / "reference.npz"
    record = a.dest / "probe-lock.json"
    if a.extract:
        assert not fn.exists() and not record.exists()
        reference(a.extract, fn)
    if not record.exists():
        with np.load(fn, allow_pickle=False) as r:
            _, note = fit(dict(r))
        write(
            record,
            dict(frozen=note, created=stamps(), trainer=filehash(HERE / "probes.py")),
        )
    print(
        "Locked",
        len(locked(fn, record)),
        "forests. All 16,000 historical decisions reproduced.",
        flush=True,
    )
