"""Training only. No evaluation labels or inputs are loaded for these fits."""

import hashlib, json, time, resource, platform, sys, os, gc
from pathlib import Path
import numpy as np, torch, sklearn
from torch import nn
from sklearn.ensemble import ExtraTreesClassifier as ExtraTrees
from safetensors.numpy import save_file
from threadpoolctl import threadpool_limits
import genome as g, forest
from design import SEEDS

ROOT = Path(__file__).resolve().parent
FIT = ROOT / "stats/models"


def sha(x):
    return hashlib.sha256(
        np.ascontiguousarray(x) if isinstance(x, np.ndarray) else x
    ).hexdigest()


def fit_data():
    f = (
        Path(os.environ.get("A", ROOT.parents[1] / "reconstruction"))
        / "reconstructed/fit.npz"
    )
    with np.load(f) as d:
        x, y = d["x"], d["y"]
        assert (
            sha(x) == "f1cd17ae2dd472c1f7efa2da3ab5d0a89e4b2d861a23ced779bf192efee5c502"
        )
        assert (
            sha(y) == "25dfbbf674c93bbbec4834b3306dac031adc3f8249d0a16034623ff0d3a34fd3"
        )
        assert (d["src"][:19850] == 0).all() and (d["src"][19850:] != 0).all()
    return x, y


def resources(nt=2):
    torch.set_num_threads(nt)
    threadpool_limits(limits=1, user_api="blas")
    threadpool_limits(limits=nt, user_api="openmp")


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def env():
    return dict(
        platform=platform.platform(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        threads=torch.get_num_threads(),
        peak_process_MiB=rss(),
    )


def norm(x):
    med = np.median(x, axis=0)
    mad = np.maximum(1e-7, np.median(abs(x - med), axis=0))
    a = np.arcsinh((x - med) / mad)
    return dict(center=med, mad=mad, mu=a.mean(0), sd=a.std(0).clip(0.01))


def dense(d):
    return nn.Sequential(
        nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 4)
    )


def neural(xx, yy, s, full):
    torch.manual_seed(s)
    model = (g.build if full else dense)(xx.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.018)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 36, eta_min=0.00008)
    for _ in range(36):
        for ix in torch.randperm(len(yy)).split(768):
            a = xx[ix]
            if full:
                a = a + 0.025 * torch.randn_like(a)
            loss = nn.functional.cross_entropy(
                model(a), yy[ix], label_smoothing=0.01 if full else 0.0
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
    return {k: v.numpy() for k, v in model.state_dict().items()}


def extra(seed):
    return ExtraTrees(
        n_estimators=96,
        min_samples_leaf=3,
        max_depth=21,
        max_features="sqrt",
        random_state=seed,
        n_jobs=3,
    )


def refit(mode):
    FIT.mkdir(parents=True, exist_ok=True)
    resources()
    x, y = fit_data()
    for size in [19850, len(y)]:
        if mode == "confirm":
            arms = ["combo"]
        elif mode == "plain":
            arms = ["70", "236"]
        else:
            raise ValueError(mode)
        for arm in arms:
            start = time.perf_counter()
            z = g.design(x[:size]) if arm != "70" else x[:size]
            p = norm(z)
            xx = torch.from_numpy(g.normalized(z, p))
            yy = torch.tensor(y[:size], dtype=torch.long)
            prep = time.perf_counter() - start
            for s in SEEDS:
                name = f"{size}-{arm}-{s}"
                f = FIT / (name + ".safetensors")
                if f.with_suffix(".json").exists():
                    assert (
                        sha(f.read_bytes())
                        == json.loads(f.with_suffix(".json").read_text())["sha"]
                    )
                    continue
                print(name, flush=True)
                start = time.perf_counter()
                log = {}
                out = {"nn." + k: v for k, v in p.items()}
                for i, key in enumerate(g.SEEDS if arm == "combo" else ["mlp"]):
                    t = time.perf_counter()
                    out.update(
                        {
                            f"nn.{key}.{k}": v
                            for k, v in neural(xx, yy, s + i, arm == "combo").items()
                        }
                    )
                    log[str(s + i)] = time.perf_counter() - t
                if arm == "combo":
                    t = time.perf_counter()
                    et = extra(s).fit(z, y[:size])
                    log["forest"] = time.perf_counter() - t
                    out.update({"tree." + k: v for k, v in forest.export(et).items()})
                    log["tree_bytes"] = sum(
                        v.nbytes for k, v in out.items() if k.startswith("tree.")
                    )
                    del et
                save_file(out, f)
                t = time.perf_counter() - start
                r = dict(
                    artifact=name,
                    fit_with_save_s=t,
                    fit=log,
                    preprocessing_s=prep,
                    bytes=f.stat().st_size,
                    sha=sha(f.read_bytes()),
                    environment=env(),
                    labels=sha(y[:size]),
                    design=sha(z),
                )
                f.with_suffix(".json").write_text(json.dumps(r, indent=1))
                print("locked", name, t, r["sha"], flush=True)
                del out
                gc.collect()
            del z, p, xx, yy


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        refit(mode)
