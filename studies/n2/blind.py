"""Independently match stored starts and schedules. Release only anonymous features to prediction."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
import torch
import extended as e
from study import ARMS, HERE, plan, write, stamps
from design import seed
import genome as g
from probes import locked


def collect(runs, reference, work):
    settings = json.loads((runs / "settings.json").read_bytes())
    records = plan()
    assert settings["schedule"] == e.sha(json.dumps(records, sort_keys=True).encode())
    for k, name in [
        ("trainer", "extended.py"),
        ("runner", "study.py"),
        ("plan", "PLAN.md"),
    ]:
        assert settings[k] == e.filehash(HERE / name)
    n = settings["batch"]
    seen, historical = [], set()
    with np.load(reference / "reference.npz", allow_pickle=False) as old:
        for col in ["initial", "order30"]:
            for prefix in ["ref", "old"]:
                historical.update(old[prefix + "-" + col].tolist())
    for i in range(0, 100, n):
        qs = list(records)[i : i + n]
        rs = [records[q] for q in qs]
        before = e.starts("cnn", "constant", rs, "cpu")
        first, _ = e.fingerprints(before)
        assert historical.isdisjoint(set(first))
        order = []
        for r in rs:
            h = hashlib.sha256()
            rng = np.random.default_rng(r["schedule"])
            for _ in range(30):
                h.update(rng.permutation(3840).astype("i4"))
            order.append(h.hexdigest().encode())
        assert historical.isdisjoint(set(order))
        for arm in ARMS:
            for a in range(4):
                code = f"{i:03}-{arm}-{a}"
                path = runs / (code + ".npz")
                stamp = json.loads((runs / (code + ".json")).read_bytes())
                assert (
                    stamp["block"] == code
                    and stamp["size"] == n
                    and e.filehash(path) == stamp["sha256"]
                )
                with np.load(path, allow_pickle=False) as f:
                    assert f["q"].tolist() == qs and (f["a"] == a).all()
                    assert np.array_equal(f["initial"], first)
                    assert np.array_equal(f["order30"], order)
                    flat = f["flat30"]
                    assert np.isfinite(flat).all()
                    assert np.array_equal(
                        f["hash30"], [e.sha(t).encode() for t in flat]
                    )
                    assert np.array_equal(
                        f["sorted30"], [e.sha(np.sort(t)).encode() for t in flat]
                    )
                    stats = f["stats"]
                    assert np.array_equal(stats[:, 0], e.stats(before))
                    tensors = e.restore(torch.from_numpy(flat))
                    assert np.array_equal(stats[:, -1], e.stats(tensors))
                    assert np.array_equal(
                        stats[:, -1], np.hstack([g.seven(t.numpy()) for t in tensors])
                    )
                    for j, q in enumerate(qs):
                        seen.append(
                            dict(
                                q=q,
                                arm=arm,
                                a=a,
                                initial=first[j],
                                order=order[j],
                                final=f["hash30"][j],
                                sorted=f["sorted30"][j],
                                hits=f["hits"][j, -1],
                                dominant=f["dominant"][j, -1],
                                start=stats[j, 0],
                                end=stats[j, -1],
                            )
                        )
    assert len(seen) == 1600
    assert (
        len({x["q"] for x in seen})
        == len({x["initial"] for x in seen})
        == len({x["order"] for x in seen})
        == 100
    )
    assert len({(x["q"], x["arm"], x["a"]) for x in seen}) == 1600
    rng = np.random.default_rng(seed("N2", "shuffle-subjects"))
    x = [seen[z] for z in rng.permutation(len(seen))]
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        work / "features.npz",
        **{k: g.rounded(np.stack([s[k] for s in x])) for k in ["start", "end"]},
    )
    np.savez_compressed(
        work / "key.npz",
        **{k: np.array([s[k] for s in x]) for k in x[0] if k not in ("start", "end")},
    )
    write(
        work / "audit.json",
        dict(
            collected=stamps(),
            settings=settings,
            rows=len(x),
            starts=100,
            block_size=16,
            initial_verified=True,
            schedules_recomputed=True,
            tensor_statistics_recomputed=True,
            features=e.filehash(work / "features.npz"),
            key=e.filehash(work / "key.npz"),
        ),
    )
    print("Independent CPU check complete. 100 matched blocks, 1,600 shuffled records.")


def infer(features, reference, archive):
    torch.set_num_threads(1)
    g.ARCHIVE = archive
    model = g.load_reader()
    estimators = locked(reference / "reference.npz", reference / "probe-lock.json")
    with np.load(features, allow_pickle=False) as f:
        assert sorted(f.files) == ["end", "start"]
        x = f["end"]
        assert f["start"].shape == x.shape == (1600, 70)
        out = {k: g.predict(f[k], model)["pooled"] for k in ("start", "end")}
        xp = g.design(x)
        for k, clf in estimators.items():
            out[k] = clf.predict_proba(xp)
    assert all(
        v.shape == (1600, 4)
        and np.isfinite(v).all()
        and np.allclose(v.sum(1), 1, atol=1e-5)
        for v in out.values()
    )
    return out


def predict(features, reference, archive, outdir):
    assert not (outdir / "signed.json").exists()
    outdir.mkdir(parents=True, exist_ok=True)
    outputs = infer(features, reference, archive)
    dest = outdir / "predictions.npz"
    np.savez_compressed(dest, **outputs)
    write(
        outdir / "signed.json",
        dict(
            utc=stamps(),
            model=e.filehash(archive),
            features=e.filehash(features),
            probes=e.filehash(reference / "probe-lock.json"),
            script=e.filehash(HERE / "blind.py"),
            predictions=e.filehash(dest),
            arrays={k: e.sha(v) for k, v in outputs.items()},
        ),
    )
    print("Predictions locked", e.filehash(dest))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    commands = p.add_subparsers(required=True, dest="mode")
    for name, names in [
        ("collect", ["runs", "reference", "work"]),
        ("predict", ["features", "reference", "archive", "outdir"]),
    ]:
        m = commands.add_parser(name)
        for k in names:
            m.add_argument(k, type=Path)
    args = vars(p.parse_args())
    action = args.pop("mode")
    (collect if action == "collect" else predict)(**args)
