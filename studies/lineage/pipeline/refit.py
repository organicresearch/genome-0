"""Independent CPU fit. Load evaluation panels and the historical model only after serialization."""

import csv
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load, load_file, save_file
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from torch import nn

import genome as g
from assemble import BASE, sha
from forest import export

D = BASE / "reconstructed"
torch.set_num_threads(2)
threadpool_limits(limits=1, user_api="blas")


def fit():
    start = time.time()
    d = np.load(D / "fit.npz")
    x = g.design(d["x"])
    y = d["y"]
    assert sha(d["x"]) == "f1cd17ae2dd472c1f7efa2da3ab5d0a89e4b2d861a23ced779bf192efee5c502"
    assert sha(y) == "25dfbbf674c93bbbec4834b3306dac031adc3f8249d0a16034623ff0d3a34fd3"
    med = np.median(x, axis=0)
    mad = np.maximum(1e-7, np.median(abs(x - med), axis=0))
    a = np.arcsinh((x - med) / mad)
    p = dict(center=med, mad=mad, mu=a.mean(0), sd=a.std(0).clip(0.01))
    del a
    xx = torch.from_numpy(g.normalized(x, p))
    yy = torch.tensor(y, dtype=torch.long)
    out = {"nn." + k: v for k, v in p.items()}
    for seed in g.SEEDS:
        torch.manual_seed(seed)
        net = g.build(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.018)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 36, eta_min=8e-5)
        for epoch in range(36):
            for ix in torch.randperm(len(x)).split(768):
                b = xx[ix]
                loss = nn.functional.cross_entropy(
                    net(b + 0.025 * torch.randn_like(b)), yy[ix], label_smoothing=0.01
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
            sch.step()
        out.update({f"nn.{seed}.{k}": v.numpy() for k, v in net.state_dict().items()})
        print("trained", seed, time.time() - start, flush=True)
    tree = ExtraTreesClassifier(
        n_estimators=96,
        min_samples_leaf=3,
        max_depth=21,
        max_features="sqrt",
        random_state=3347,
        n_jobs=3,
    ).fit(x, y)
    out.update({"tree." + k: v for k, v in export(tree).items()})
    save_file(out, D / "cpu-refit.safetensors")
    print("frozen", time.time() - start, flush=True)


def score(release, old=None):
    result = {}
    fname = D / "cpu-refit.safetensors"
    result["sha256"] = sha(fname.read_bytes())
    result["release"] = sha(release.read_bytes())
    assert result["release"] == "8cef6bd898581b6036d77f6ecbf17d3ffb8999a1b3b018e040026e3d8cfa58d6"
    fresh = load_file(fname)
    orig = load(gzip.decompress(release.read_bytes()))
    result["max_abs_norm"] = {
        k: float(abs(fresh["nn." + k] - orig["nn." + k]).max())
        for k in ("mu", "sd", "mad", "center")
    }
    result["tree_identical"] = {
        k: sha(fresh[k]) == sha(v) for k, v in orig.items() if k.startswith("tree.")
    }
    pred = []
    for panel in ("cifar100", "cifar10"):
        x = load_file(BASE / "panels" / (panel + ".safetensors"))["stats"]
        rows = list(csv.DictReader(open(BASE / "panels" / (panel + ".csv"))))
        y = np.array([g.CLASSES.index(r["truth"]) for r in rows])
        ref = g.predict(x, orig)["pooled"]
        scores = g.predict(x, fresh)["pooled"]
        assert [g.CLASSES[i] for i in ref.argmax(1)] == [r["genome"] for r in rows]
        pred.append(scores)
        result[panel] = dict(
            n=len(y),
            release=int(sum(ref.argmax(1) == y)),
            cpu=int(sum(scores.argmax(1) == y)),
            changed=int(sum(scores.argmax(1) != ref.argmax(1))),
        )
        np.savez_compressed(D / (panel + ".npz"), release=ref, refit=scores, truth=y)
    if old:
        a = np.vstack(pred)
        b = np.load(old)
        result["earlier_cpu"] = dict(
            changed=int(sum(a.argmax(1) != b.argmax(1))), max_abs=float(abs(a - b).max())
        )
    print(result)
    (D / "refit.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    elif sys.argv[1] == "score":
        score(*map(Path, sys.argv[2:]))
    else:
        raise ValueError("fit or score")
