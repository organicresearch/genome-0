"""Audit and optionally refit the supervised heads from retained numerical representations.
No remote service calls. 'check' needs a CPU. 'train' uses the original CUDA routine.
"""

import json, argparse, zipfile, gc
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from threadpoolctl import threadpool_limits
import genome, matched, learn, design, archive_reader
from methods import filehash

ROOT = Path(__file__).resolve().parent


def record(p):
    return json.loads((ROOT / p).read_bytes())


def raw(archive):
    name = "cifar-large"
    meta = record("runs/extract-cifar-large.json")
    cfg = meta["cfg"]
    source = record("inputs/sources.json")[name]
    assert (
        archive.stat().st_size == source["size"]
        and filehash(archive) == source["sha256"]
    )
    index = ROOT / "inputs/index/cifar-large.npz"
    assert filehash(index) == cfg["lock"]["sha"]
    with np.load(index, allow_pickle=False) as r:
        prefix, epoch, hashes = r["prefix"], r["epoch"], r["hashes"]
    assert len(prefix) == 19850
    x = np.empty((19850, 10853), dtype="f4")
    with zipfile.ZipFile(archive) as z:
        names = [
            p.removesuffix("params.json")
            for p in z.namelist()
            if p.endswith("/params.json") and not p.startswith("__MACOSX/")
        ]
        table = {archive_reader.digest(n): n for n in names}
        assert len(table) == len(names)
        for i, (p, j, h) in enumerate(zip(prefix, epoch, hashes, strict=True)):
            tensors, _ = archive_reader.decode(
                archive_reader.read(
                    z, table[p.decode()] + f"checkpoint_{int(j):06d}/checkpoints"
                )
            )
            assert [list(t.shape) for t in tensors] == cfg["layout"]
            x[i] = np.concatenate([t.ravel() for t in tensors])
            assert matched.digest(x[i]) == h.decode()
    assert np.isfinite(x).all() and matched.digest(x) == meta["tensor_sha"]
    return x


def read(p, key, h):
    p = ROOT / p
    assert filehash(p) == h, p
    with np.load(p, allow_pickle=False) as a:
        return a[key]


def inputs(cfg, arm, x, archive):
    names = list(cfg["origins"])
    targets = ["development", "evaluation"]

    def blind(key):
        return np.vstack(
            [read(f"inputs/blind/{k}.npz", key, cfg["targets"][k]) for k in targets]
        )

    if arm == "raw":
        return raw(archive), blind("flat")
    if arm in ["theta", "mean"]:
        sl = slice(0, 128) if arm == "mean" else slice(None)

        def collect(parts):
            return np.vstack(
                [
                    read(f"inputs/prior/{k}.npz", "z", cfg["encoders"][k])[:, sl]
                    for k in parts
                ]
            )

        return collect(names), collect(targets)
    t = genome.rounded(blind("stats"))
    if arm == "stats":
        return x, t
    if arm == "design":
        return genome.design(x), genome.design(t)
    u = np.vstack(
        [
            read(f"inputs/rep/{k}.npz", "features", cfg["origins"][k]["rep"])
            for k in names
        ]
    )
    v = blind("rep")
    if arm == "eil80":
        return u[:, :80], v[:, :80]
    if arm == "path":
        return u[:, 160:], v[:, 160:]
    if arm == "augmented":
        return np.hstack([genome.design(x), u[:, 160:]]), np.hstack(
            [genome.design(t), v[:, 160:]]
        )
    raise ValueError(arm)


def run(args):
    if args.action == "train" and not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA device.")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    threadpool_limits(limits=2, user_api="blas")
    import os

    os.environ["A"] = str(ROOT.parent / "reconstruction")
    x, y = learn.fit_data()
    report = {}
    for n in (19850, 121240):
        rec = record(f"runs/heads-{n}.json")
        assert filehash(ROOT / f"stats/heads-{n}.npz") == rec["sha"]
        with np.load(ROOT / f"stats/heads-{n}.npz", allow_pickle=False) as old:
            for arm, ref in rec["rows"].items():
                if arm == "raw" and args.archive is None:
                    continue
                cfg = ref["cfg"]
                assert cfg["n"] == n
                assert matched.digest(y[:n]) == ref["labels"]
                for meta in cfg["origins"].values():
                    assert matched.digest(y[meta["start"] : meta["end"]]) == meta["y"]
                xx, tt = inputs(cfg, arm, x[:n], args.archive)
                assert xx.shape == (n, ref["d"]) and tt.shape == (1400, ref["d"])
                a, b, params = matched.normalize(xx, tt)
                del xx, tt
                checks = {
                    k: matched.digest(z) == ref[k]
                    for k, z in (("train", a), ("test", b), ("mean", params))
                }
                result = dict(n=n, d=ref["d"], equal_hashes=checks)
                if arm != "raw" and args.ridge:
                    pred = (
                        RidgeClassifier(alpha=10, solver="cholesky")
                        .fit(a, y[:n])
                        .decision_function(b)
                    )
                    assert np.isfinite(pred).all() and pred.shape == (1400, 4)
                    fn = args.out / f"{n}-{arm}-ridge.npz"
                    np.savez_compressed(fn, scores=pred)
                    result["scores_sha256"] = filehash(fn)
                    result["ridge_equal_argmax"] = int(
                        (pred.argmax(1) == old[f"{arm}-ridge"].argmax(1)).sum()
                    )
                if args.action == "train":
                    results = {}
                    for seed in design.SEEDS:
                        logits, stats = matched.common(a, y[:n], b, seed)
                        assert np.isfinite(logits).all() and logits.shape == (1400, 4)
                        stats["equal_argmax"] = int(
                            (logits.argmax(1) == old[f"{arm}-{seed}"].argmax(1)).sum()
                        )
                        results[str(seed)] = stats
                        np.savez_compressed(
                            args.out / f"{n}-{arm}-{seed}.npz", scores=logits
                        )
                    result["seeds"] = results
                report[f"{n}-{arm}"] = result
                print(n, arm, result, flush=True)
                del a, b, params
                gc.collect()
    assert len(report) == 14 + int(args.archive is not None)
    (args.out / "comparison.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions disabled")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["check", "train"])
    ap.add_argument("out", type=Path, help="New output directory")
    ap.add_argument(
        "--archive",
        type=Path,
        help="Original large CIFAR model zoo rand.zip. Enables the raw-weight comparison.",
    )
    ap.add_argument(
        "--ridge", action="store_true", help="Refit linear ridge heads on CPU"
    )
    run(ap.parse_args())
