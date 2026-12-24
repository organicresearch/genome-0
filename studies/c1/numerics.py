"""Separate exact reproducibility, GPU-specific effects and numerical tolerance sensitivity."""

import os
from pathlib import Path
from safetensors.numpy import load_file
import numpy as np
from methods import verified, read_json, write_json, csvout, filehash
import genome as g
from quality import data


def main():
    x = verified("inputs/rep/linux.npz", read_json("runs/check-linux.json")["sha"])
    t = g.select(g.load_reader(), "tree")
    assert set(t) == set(x)
    dimensions = {}
    for k in t:
        assert np.array_equal(t[k], x[k]) and t[k].dtype == x[k].dtype, k
        dimensions[k] = list(t[k].shape)
    old = load_file(Path(os.environ["R"]) / "inputs/theta.safetensors")["z"]
    new = verified("inputs/prior/cifar-large.npz")["z"]
    for k, v in [("h100", new), ("l4", old)]:
        f = "inputs/rep/" + k + ".npy"
        assert filehash(f) == read_json(f"runs/check-{k}.json")["sha"]
        assert np.array_equal(np.load(f), v[:32])
    first = old.astype("f8")
    second = new.astype("f8")
    cos = (first * second).sum(1) / (
        np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    )
    write_json(
        "analysis/platform.json",
        dict(
            forest=dimensions,
            mac_platform=os.uname().machine,
            theta=dict(
                shape=old.shape,
                exact_rows=(first == second).all(1).sum(),
                same_gpu_rows=32,
                mae=np.abs(first - second).mean(),
                max_error=np.abs(first - second).max(),
                mean_cos=cos.mean(),
                min_cos=cos.min(),
                l4=filehash(Path(os.environ["R"]) / "inputs/theta.safetensors"),
                h100=filehash("inputs/prior/cifar-large.npz"),
            ),
        ),
    )
    r = data()
    rows = []
    gaps = {k: [] for k in ["paired", "broken", "scale"]}
    for block in ["base0", "base1", "base2", "base3"]:
        f = f"outputs/behavior/{block}.npz"
        assert filehash(f) == read_json(f"runs/behavior-{block}.json")["sha"]
        idx = (r["block"] == block) & (r["epoch"] == 15)
        with np.load(f) as bundle:
            a = r["a"][idx]
            mask = r["primary"][idx]
            for k in gaps:
                u = a == 1 if k == "scale" else np.ones(len(a), bool)
                base = bundle["path"][u, None]
                gap = np.abs(bundle[k + "_p"] - base) / (1 + np.abs(base))
                gaps[k].append(gap[mask[u]].reshape(-1, 96))
    for k, p in gaps.items():
        vals = np.vstack(p)
        assert len(vals) == (1920 if k == "scale" else 7680)
        for group, keep in [
            ("all", np.ones(96, bool)),
            ("without-skew", np.arange(96) % 8 != 2),
            ("skew-only", np.arange(96) % 8 == 2),
        ]:
            dif = vals[:, keep].max(1)
            for tol in [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]:
                rows.append(
                    dict(
                        arm=k,
                        set=group,
                        tolerance=tol,
                        n=len(dif),
                        flagged=(dif > tol).sum(),
                        minimum=dif.min(),
                        median=np.median(dif),
                        maximum=dif.max(),
                    )
                )
    csvout("analysis/path-numerics.csv", rows)


if __name__ == "__main__":
    main()
