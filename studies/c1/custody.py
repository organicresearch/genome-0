"""Separate reader inputs from identities, responses and subject diagnostics on disk."""

import csv, gzip, json, os, hashlib, time, sys
from pathlib import Path
import numpy as np
from design import seed, read, DOMAINS, CLASSES
from archive_reader import stats
from learn import sha
import genome as g
import rep

P = Path(__file__).resolve().parent
D = Path(os.environ.get("A", P.parents[1] / "reconstruction")) / "reconstructed"


def write(f, **kw):
    f = Path(f)
    f.parent.mkdir(exist_ok=True, parents=True)
    if f.exists():
        with np.load(f, allow_pickle=False) as old:
            assert set(kw) == set(old.files)
            for k, v in kw.items():
                np.testing.assert_array_equal(old[k], v)
    else:
        np.savez_compressed(f, **kw)
    return sha(f.read_bytes())


def hit(x):
    return len(set(x))


def validated(k):
    manifest = json.loads(Path(f"runs/{k}.json").read_bytes())
    name = Path(f"outputs/{k}.npz")
    assert manifest["sha"] == sha(name.read_bytes())
    with np.load(name) as f:
        r = dict(f)
    d = read()
    assert len(r["q"]) == manifest["n"]
    assert set(r["q"]) == set(json.load(open("locks/batches.json"))[k])
    for q in set(r["q"]):
        i = np.where(r["q"] == q)[0]
        assert len(i) == 4 and sorted(r["a"][i] % 4) == list(range(4))
        assert hit(r["initial"][i]) == hit(r["order15"][i]) == hit(r["masks15"][i]) == 1
        np.testing.assert_equal(
            r["stats"][i, 0], np.repeat(r["stats"][i[:1], 0], 4, axis=0)
        )
    assert (
        (r["hits"] >= 0).all()
        and (r["hits"] <= 400).all()
        and np.isfinite(r["stats"]).all()
    )
    return r


def lock(name, record):
    f = Path("locks") / (name + ".json")
    if f.exists():
        assert json.loads(f.read_text()) == record
    else:
        f.write_text(json.dumps(record, indent=1))


def base():
    t = time.monotonic()
    d = read()
    dims = json.load(open("inputs/counts.json"))["sources"]["cifar-large"]["layout"]
    blocks = [validated(n) for n in ("dev", "base0", "base1", "base2", "base3")]
    qs = np.concatenate([r["q"] for r in blocks])
    assert len(qs) == 1400 and hit(qs) == 350
    hs = np.concatenate([r["initial"] for r in blocks])
    fs = np.concatenate([r["hash15"] for r in blocks])
    assert hit(hs) == 350 and hit(fs) == 1400 and not set(fs) & set(hs)
    x = np.concatenate([r["flat15"] for r in blocks])
    y = np.concatenate([r["a"] for r in blocks])
    z = np.vstack([stats(x[j : j + 128], dims) for j in range(0, len(x), 128)])
    np.testing.assert_array_equal(z, np.vstack([r["stats"][:, 4] for r in blocks]))
    assert all(sha(v) == h.decode() for v, h in zip(x, fs, strict=True))
    sortedx = np.column_stack(
        [
            np.sort(w, axis=1)
            for w in np.split(x, np.cumsum([np.prod(s) for s in dims])[:-1], axis=1)
        ]
    )
    ss = {sha(v) for v in sortedx}
    assert len(ss) == 1400
    hashes = {h.decode() for h in set(hs) | set(fs)} | ss
    ct = 0
    with gzip.open(D / "census.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            ct += 1
            assert not {r["flat_sha"], r["initial_sha"], r["sorted_sha"]} & hashes
    assert ct == 399386
    stats_time = time.monotonic() - t
    tasks = np.array([d["quartets"][q]["task"] for q in qs])
    role = np.array([d["tasks"][k]["role"] for k in tasks])
    domain = np.array([d["tasks"][k]["domain"] for k in tasks])
    assert [
        int(sum(role == k)) for k in ("temperature", "threshold", "confirm", "repeat")
    ] == [120, 120, 960, 200]
    report = dict(
        rows=ct,
        subjects=len(qs),
        starts=len(set(hs)),
        final=len(set(fs)),
        sorted_final=len(ss),
        cross_role_matches=0,
        reader={},
    )
    for k, mask in {
        "development": np.isin(role, ["temperature", "threshold"]),
        "evaluation": np.isin(role, ["confirm", "repeat"]),
    }.items():
        ix = np.random.default_rng(seed("permute", k)).permutation(np.flatnonzero(mask))
        t = time.monotonic()
        raw = x[ix]
        zz = rep.batches(raw, dims)
        f_rep = time.monotonic() - t
        t = time.monotonic()
        check = np.vstack(
            [stats(raw[j : j + 128], dims) for j in range(0, len(raw), 128)]
        )
        np.testing.assert_equal(check, z[ix])
        dt = time.monotonic() - t
        t = time.monotonic()
        zz4 = g.rounded(check)
        d4 = g.design(zz4)
        design_t = time.monotonic() - t
        blind = write(
            f"inputs/blind/{k}.npz", flat=raw, stats=check, rep=zz.astype("f4")
        )
        ident = write(
            f"outputs/truth/{k}.npz",
            q=qs[ix],
            a=y[ix],
            domain=domain[ix],
            role=role[ix],
            task=tasks[ix],
            source_index=ix,
            flat_sha=fs[ix],
        )
        report["reader"][k] = dict(
            rows=len(ix),
            blind=blind,
            identity=ident,
            anonymous_x=sha(raw),
            stats=sha(zz4),
            design=sha(d4),
        )
        if k == "evaluation":
            dt0 = dict(
                n=len(ix), summary_s=dt, round_design_s=design_t, prior_path_s=f_rep
            )
    lock("custody", report)
    if not Path("runs/featurization.json").exists():
        Path("runs/featurization.json").write_text(
            json.dumps(dict(verify_s=stats_time, **dt0), indent=1)
        )
    print(
        "Verified original and sorted final tensors, summaries, roles and archived records",
        len(qs),
        ct,
    )


if __name__ == "__main__":
    base()
