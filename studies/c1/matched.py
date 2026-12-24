"""Repeated common-head comparison for different representations. Targets are unlabeled."""

import torch, numpy as np, json, time, hashlib, gc, resource
from torch import nn
from pathlib import Path
from sklearn.linear_model import RidgeClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import genome as g
from design import SEEDS

ROOT = Path("/features")


def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v)).hexdigest()


def check(p, h):
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == h, p


def normalize(x, t):
    out = np.empty(x.shape, dtype="f4")
    held = np.empty(t.shape, dtype="f4")
    params = []
    for j in range(0, x.shape[1], 128):
        lo = slice(j, j + 128)
        c = x[:, lo].astype("f8")
        med = np.median(c, axis=0)
        mad = np.maximum(1e-7, np.median(abs(c - med), axis=0))
        a = np.arcsinh((c - med) / mad)
        p = dict(center=med, mad=mad, mu=a.mean(0), sd=a.std(0).clip(0.01))
        out[:, lo] = g.normalized(c, p)
        held[:, lo] = g.normalized(t[:, lo].astype("f8"), p)
        params.append(np.stack(list(p.values())))
    return out, held, np.hstack(params)


def common(x, y, t, s):
    torch.manual_seed(s)
    train = torch.from_numpy(x).cuda()
    labels = torch.tensor(y, dtype=torch.long, device="cuda")
    test = torch.from_numpy(t).cuda()
    model = nn.Sequential(
        nn.Linear(x.shape[1], 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.018)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 36, eta_min=0.00008)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    for _ in range(36):
        for idx in torch.randperm(len(y)).cuda().split(768):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(train[idx]), labels[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
    torch.cuda.synchronize()
    t1 = time.monotonic()
    with torch.no_grad():
        p = model.eval()(test).softmax(1).cpu().numpy()
    latency = time.monotonic() - t1
    return p, dict(
        fit_s=t1 - t0,
        latency_s=latency,
        seed=s,
        params=sum(v.numel() for v in model.parameters()),
        hash=digest(
            torch.cat([v.detach().flatten() for v in model.parameters()]).cpu().numpy()
        ),
    )


def read_prior(k, cfg):
    p = ROOT / k / "prior.npz"
    check(p, cfg["encoders"][k])
    with np.load(p) as f:
        return f["z"]


def run(cfg, commit):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    threadpool_limits(limits=2, user_api="blas")
    start = time.monotonic()
    n = cfg["n"]
    root = ROOT / f"readouts/{n}"
    root.mkdir(exist_ok=True, parents=True)
    with np.load(ROOT / "check" / "fit.npz") as f:
        x, y = f["x"], f["y"]
    assert (
        digest(x) == "f1cd17ae2dd472c1f7efa2da3ab5d0a89e4b2d861a23ced779bf192efee5c502"
        and digest(y)
        == "25dfbbf674c93bbbec4834b3306dac031adc3f8249d0a16034623ff0d3a34fd3"
    )
    x = x[:n]
    y = y[:n]
    names = list(cfg["origins"])
    assert cfg["origins"][names[-1]]["end"] == n
    for k, v in cfg["origins"].items():
        assert digest(y[v["start"] : v["end"]]) == v["y"]

    def targets(key):
        rows = []
        for k in ["development", "evaluation"]:
            p = ROOT / "check" / "blind" / (k + ".npz")
            check(p, cfg["targets"][k])
            with np.load(p) as f:
                rows.append(f[key])
        return np.vstack(rows)

    t = g.rounded(targets("stats"))

    def source(arm):
        if arm == "stats":
            return x, t
        if arm == "design":
            return g.design(x), g.design(t)
        if arm == "raw":
            assert n == 19850
            v = np.load("/raw/cifar-large/flat.npy")
            assert digest(v) == cfg["origins"]["cifar-large"]["flat"]
            return v, targets("flat")
        if arm in ("path", "eil80", "augmented"):
            rows = []
            for k in names:
                p = Path("/raw") / k / "features.npz"
                check(p, cfg["origins"][k]["rep"])
                with np.load(p) as f:
                    rows.append(f["features"])
            u = np.vstack(rows)
            v = targets("rep")
            if arm == "eil80":
                return u[:, :80], v[:, :80]
            if arm == "path":
                return u[:, 160:], v[:, 160:]
            return np.hstack([g.design(x), u[:, 160:]]), np.hstack(
                [g.design(t), v[:, 160:]]
            )
        if arm in ("theta", "mean"):
            view = slice(0, 128) if arm == "mean" else slice(None)
            return (
                np.vstack([read_prior(k, cfg)[:, view] for k in subset])
                for subset in (names, ["development", "evaluation"])
            )
        raise ValueError(arm)

    preds = {}
    records = {}
    for arm in cfg["arms"]:
        output = root / (arm + ".npz")
        note = root / (arm + ".json")
        if not note.exists():
            torch.cuda.reset_peak_memory_stats()
            ta = time.monotonic()
            tr, te = source(arm)
            assert len(tr) == n and len(te) == 1400 and tr.shape[1] == te.shape[1]
            tx = time.monotonic()
            a, b, params = normalize(tr, te)
            del tr, te
            record = dict(
                n=n,
                d=a.shape[1],
                train=digest(a),
                test=digest(b),
                mean=digest(params),
                preprocess_s=time.monotonic() - tx,
                load_s=tx - ta,
                seed_rows=[],
                labels=digest(y),
                cfg=cfg,
            )
            out = {}
            if arm != "raw":
                t0 = time.monotonic()
                clf = RidgeClassifier(alpha=10, solver="cholesky").fit(a, y)
                t1 = time.monotonic()
                out["ridge"] = clf.decision_function(b)
                record["ridge"] = dict(
                    seconds=t1 - t0,
                    latency_s=time.monotonic() - t1,
                    params=clf.coef_.size + clf.intercept_.size,
                )
                del clf
            if n == 19850 and arm in ("stats", "design"):
                t0 = time.monotonic()
                clf = SVC(
                    C=1.0, gamma=1 / a.shape[1], kernel="rbf", cache_size=1800
                ).fit(a, y)
                t1 = time.monotonic()
                pred = clf.predict(b)
                out["exact"] = np.eye(4)[pred]
                record["exact"] = dict(
                    seconds=t1 - t0,
                    latency_s=time.monotonic() - t1,
                    support=int(clf.n_support_.sum()),
                )
                del clf
            for seed in SEEDS:
                out[str(seed)], metrics = common(a, y, b, seed)
                record["seed_rows"].append(metrics)
            del a, b
            gc.collect()
            for v in out.values():
                assert np.isfinite(v).all() and v.shape == (1400, 4)
            np.savez_compressed(output, **out)
            record.update(
                total_s=time.monotonic() - ta,
                peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                peak_vram=torch.cuda.max_memory_allocated(),
                hash=hashlib.sha256(output.read_bytes()).hexdigest(),
            )
            note.write_text(json.dumps(record))
            commit()
            print(n, arm, round(record["total_s"], 2), flush=True)
        record = json.loads(note.read_bytes())
        assert record["cfg"] == cfg
        check(output, record["hash"])
        records[arm] = record
        with np.load(output) as f:
            preds.update({f"{arm}-{k}": v for k, v in f.items()})
    np.savez_compressed(root / "scores.npz", **preds)
    receipt = dict(
        n=n,
        rows=records,
        total_s=time.monotonic() - start,
        sha=hashlib.sha256((root / "scores.npz").read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
    )
    (root / "all.json").write_text(json.dumps(receipt))
    commit()
    return hashlib.sha256((root / "all.json").read_bytes()).hexdigest()
