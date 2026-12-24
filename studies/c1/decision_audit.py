"""Audit all class decisions from assessed logits. --extract uses private tensor logs."""

from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

ACT = ["gelu", "relu", "sigmoid", "tanh"]


def records(key):
    with open("analysis/" + key + ".csv") as f:
        return list(csv.DictReader(f))


def capture():
    precision = {}
    digests = json.load(open("analysis/receipts.json"))["verified"]
    dest = Path("stats/decisions")
    dest.mkdir(exist_ok=True)
    for p in sorted(Path("outputs/behavior").glob("*.npz")):
        qpath = Path("outputs") / p.name
        for f in (p, qpath):
            assert hashlib.sha256(f.read_bytes()).hexdigest() == digests[str(f)]
        core = "replicate" not in p.name
        with np.load(qpath) as q, np.load(p) as b:
            lab = q["a"]
            d = dict(q=q["q"], a=lab)
            np.testing.assert_array_equal(
                b["summary"], q["stats"][:, 4 if core else -1]
            )
            for k in ("paired", "broken"):
                # In real arithmetic the 70 statistics are identical. The order of addition can change in float64.
                raw = b[k + "_s"]
                source = b["summary"][:, None]
                err = float(np.max(np.abs(raw - source)))
                precision[p.stem + "-" + k] = err
                assert err < 1e-14
                rounded = lambda x: np.fromiter(
                    (float(f"{u:.4g}") for u in x.flat), float
                ).reshape(x.shape)
                assert (rounded(raw) == rounded(source)).all()
            for k in ("substitution", "paired_z", "broken_z") + (
                ("scale_z",) if core else ()
            ):
                x = b[k]
                assert np.isfinite(x).all() and x.shape[-2:] == (400, 10)
                d[k] = x.argmax(-1).astype("uint8")
            np.savez_compressed(dest / p.name, **d)

    Path("stats/decisions/float64.json").write_text(
        json.dumps(precision, sort_keys=True, indent=1)
    )


def verify():
    base = {
        (r["quartet"], ACT.index(r["activation"])): r
        for r in records("reconstruction-cases")
    }
    policy = {
        (r["policy"], r["q"], int(r["a"])): r
        for r in records("policy-reconstruction-cases")
        if r["method"] == "frozen"
    }
    preds = {
        (r["cell"], r["q"], int(r["a"])): int(r["pred"])
        for r in records("policy-cases")
        if r["stage"] == "transfer"
    }
    sq = {(r["policy"], r["op"]): int(r["flips"]) for r in records("policy-symmetry")}
    assert len(base) == 960 and len(policy) == 1200
    valid = set()
    cells = {k: np.zeros(8, dtype=int) for k in ("paired", "broken", "scale")}
    errors = 0
    answer_key = np.arange(400) // 40
    files = sorted(Path("stats/decisions").glob("*.npz"))
    assert len(files) == 11
    for p in files:
        with np.load(p) as record:
            z = record["substitution"]
            a = record["a"]
            q = record["q"]
            n = len(a)
            actual = z[np.arange(n), a]
            arm = p.stem.removeprefix("replicate-")
            test = p.stem.startswith("replicate-")
            keep = (
                np.ones(n, bool)
                if test
                else np.array([(u, i) in base for u, i in zip(q, a)])
            )
            for idx in np.where(keep)[0]:
                key = (q[idx], a[idx])
                if test:
                    key = (arm, *key)
                    r = policy[key]
                    j = preds[key]
                else:
                    r = base[key]
                    j = ACT.index(r["predicted"])
                assert key not in valid
                valid.add(key)
                y = actual[idx]
                yp = z[idx, j]
                vals = [
                    (y == answer_key).sum(),
                    (yp == answer_key).sum(),
                    (y == yp).sum(),
                ]
                if test:
                    np.testing.assert_allclose(
                        np.array(vals) / 4,
                        [float(r[c]) for c in ("original", "acc", "agreement")],
                    )
                else:
                    assert vals == [
                        int(r[c])
                        for c in ("correct_images", "recovered_images", "agreement")
                    ]
            for op in ("paired", "broken") + (("scale",) if not test else ()):
                subset = a == 1 if op == "scale" else np.ones(n, bool)
                dif = (record[op + "_z"] != actual[subset, None, :])[keep[subset]]
                if test:
                    assert int(dif.sum()) == sq.pop((arm, op))
                else:
                    cells[op] += dif.sum((0, 2))
                    # Plurality over nine equally likely candidate networks, with no argmax tie convention needed.
                    if op == "broken" and keep.any():
                        joint = np.concatenate(
                            (actual[:, None, :], record["broken_z"]), 1
                        )[keep]
                        largest = np.maximum.reduce(
                            [(joint == c).sum(1) for c in range(10)]
                        )
                        errors += (9 - largest).sum()
    assert not sq and valid == set(base) | set(policy)
    assert (
        errors == 1872253 == json.load(open("analysis/behavior.json"))["nine"]["errors"]
    )
    for r in records("symmetry"):
        if r["group"] != "all" or int(r["layer"]) == 0:
            continue
        k = r["kind"]
        offset = (2, 4) if k == "scale" else (1, 3)
        i = 2 * (int(r["layer"]) - 1) + offset.index(int(r["amount"]))
        assert int(r["flips"]) == cells[k][i]
    assert (
        cells["broken"].sum() == 2146917
        and not cells["paired"].sum()
        and not cells["scale"].sum()
    )
    print(
        json.dumps(
            dict(
                primary=len(base),
                policy=len(policy),
                mismatches={k: int(v.sum()) for k, v in cells.items()},
                nine_way_errors=int(errors),
            )
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    if sys.argv[1:] == ["--extract"]:
        capture()
    else:
        assert not sys.argv[1:]
    verify()
