"""Standalone reconstruction of the adapters. Work in a disposable c1 directory.
Raw weights are produced only in local scratch storage. This script never downloads anything.
"""

from pathlib import Path
import argparse, zipfile
import numpy as np
import torch
import archive_reader as ar, prior_encoder, rep
from methods import read_json, filehash, verified

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "reconstruction"
SOURCES = read_json(ROOT / "inputs/sources.json")


def extract(k, root):
    note = read_json(ROOT / f"runs/extract-{k}.json")
    cfg = note["cfg"]
    spec = cfg["source"]
    assert spec == SOURCES[k]
    archive = DATA / "archives" / (spec["kind"] + ".zip")
    assert (
        archive.stat().st_size == spec["size"] and filehash(archive) == spec["sha256"]
    )
    sel = verified(ROOT / "inputs/index" / (k + ".npz"), cfg["lock"]["sha"])
    layout = cfg["layout"]
    x = np.empty((note["rows"], sum(np.prod(s) for s in layout)), dtype=np.float32)
    with zipfile.ZipFile(archive) as z:
        names = [
            k.removesuffix("params.json")
            for k in z.namelist()
            if k.endswith("/params.json") and not k.startswith("__MACOSX/")
        ]
        codes = {ar.digest(t): t for t in names}
        assert len(codes) == len(names)
        for j, (name, e, h) in enumerate(
            zip(sel["prefix"], sel["epoch"], sel["hashes"], strict=True)
        ):
            w, _ = ar.decode(
                ar.read(
                    z, codes[name.decode()] + f"checkpoint_{int(e):06d}/checkpoints"
                )
            )
            assert [list(v.shape) for v in w] == layout
            x[j] = np.concatenate([v.ravel() for v in w])
            assert ar.sha(x[j]) == h.decode()
    assert ar.sha(x) == note["tensor_sha"] and np.isfinite(x).all()
    stats = np.vstack([ar.stats(x[i : i + 256], layout) for i in range(0, len(x), 256)])
    assert ar.sha(stats) == cfg["lock"]["x"]
    target = root / k / "flat.npy"
    target.parent.mkdir(exist_ok=True, parents=True)
    np.save(target, x)
    f = ROOT / "inputs/rep" / (k + ".npz")
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, features=rep.batches(x, layout).astype("f4"))
    if filehash(f) != note["features"]:
        raise ValueError(
            f"{k}: representation bytes differ. Inspect numeric and archive differences before historical replay."
        )


def theta(k, root, model):
    r = read_json(ROOT / f"runs/prior-{k}.json")
    source = ROOT / "inputs/blind" if r["cfg"]["target"] else root
    rewritten = dict(r["cfg"], code=filehash(Path(prior_encoder.__file__)))
    prior_encoder.run(
        rewritten,
        lambda: None,
        source=source,
        encoded=root / "encoded",
        theta_root=model,
    )
    path = root / "encoded" / k / "prior.npz"
    assert filehash(path) == r["sha"], (
        f"{k}: encoder result differs from recorded forecast inputs"
    )
    dest = ROOT / "inputs/prior" / (k + ".npz")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        dest.write_bytes(path.read_bytes())
    assert filehash(dest) == r["sha"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["extract", "theta"])
    p.add_argument("scratch", type=Path)
    p.add_argument("--theta-root", type=Path)
    p.add_argument("--only", choices=[*SOURCES, "development", "evaluation"])
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.stage == "theta" and a.theta_root is None:
        p.error("Provide the parent of the verified model revision")
    ids = list(SOURCES) + (["development", "evaluation"] if a.stage == "theta" else [])
    if a.only:
        if a.only not in ids:
            p.error("choose an archive for extraction")
        ids = [a.only]
    for k in ids:
        if a.stage == "extract":
            extract(k, a.scratch)
        else:
            theta(k, a.scratch, a.theta_root)
        print("Verified", a.stage, k, flush=True)
