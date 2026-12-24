"""Fixed classical models, grouped learning curves and feature-removal controls."""

import json, sys, pickle, time, warnings, resource, gc
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.kernel_approximation import RBFSampler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
from learn import resources, extra, sha, fit_data, env, norm
from vote import targets, output, primary_file
from design import SEEDS
import genome as g

OUT = Path("stats/classical")


def emit(k, p, info):
    dest = OUT / (k + ".npz")
    h = output(dest, dict(scores=p))
    with (OUT / (k + ".json")).open("x") as f:
        json.dump(
            dict(name=k, sha=h, system=env(), **info), f, indent=1, allow_nan=False
        )
    print(k, round(info["seconds"], 2), flush=True)


def fit(k, a, b, y, model, extra_record=None):
    if (OUT / (k + ".json")).exists():
        return
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(a, y)
    elapsed = time.perf_counter() - start
    reports = [str(w.message)[:240] for w in caught]
    if reports:
        print("warnings", k, reports, flush=True)
    t = time.perf_counter()
    p = (
        model.predict_proba(b)
        if hasattr(model, "predict_proba")
        else model.decision_function(b)
    )
    latency = time.perf_counter() - t
    assert np.array_equal(model.classes_, np.arange(4))
    size = len(
        pickle.dumps(model, protocol=5)
    )  # size measurement only, never persisted or read
    emit(
        k,
        p,
        dict(
            seconds=elapsed,
            latency_s=latency,
            n=len(y),
            d=a.shape[1],
            bytes=size,
            train=sha(a),
            evaluation=sha(b),
            labels=sha(y),
            warnings=reports,
            extra=extra_record,
        ),
    )


def pair(x, t):
    par = norm(x)
    return tuple(g.normalized(a, par).astype("f8") for a in (x, t))


def normfit(name, a, b, yy):
    u, v = pair(a, b)
    fit(name + "-logit", u, v, yy, LogisticRegression(C=1, max_iter=1200))
    fit(name + "-svm", u, v, yy, LinearSVC(C=1, dual=False, max_iter=4000))
    for seed in SEEDS:
        fit(
            name + f"-rbf-{seed}",
            u,
            v,
            yy,
            make_pipeline(
                RBFSampler(gamma=1 / a.shape[1], n_components=256, random_state=seed),
                LogisticRegression(max_iter=1200),
            ),
        )


def controls():
    x, y = fit_data()
    t = np.vstack([targets(k) for k in ("development", "evaluation")])
    # Distinguish the archived forest and the independently retrained CPU estimator.
    fit("verify-236-3347", g.design(x), g.design(t), y, extra(3347))
    a = np.load(OUT / "verify-236-3347.npz")["scores"]
    b = np.vstack([primary_file(k)["forest"] for k in ("development", "evaluation")])
    import os
    from safetensors.numpy import load_file

    prior = (
        Path(
            os.environ.get("A", Path(__file__).resolve().parents[2] / "reconstruction")
        )
        / "reconstructed/cpu-refit.safetensors"
    )
    assert (
        sha(prior.read_bytes())
        == "1f52653b06650d5d836277c3941c5895b989fea77aa901a5cce9af8420e55c01"
    )
    recovered = g.evaluate(g.select(load_file(prior), "tree"), g.design(t))
    assert np.allclose(a, recovered, rtol=1.0e-5, atol=1.0e-7) and np.array_equal(
        a.argmax(1), recovered.argmax(1)
    )
    Path("locks/components.json").write_text(
        json.dumps(
            dict(
                max_abs=float(abs(a - b).max()),
                vs_prior_cpu=float(abs(a - recovered).max()),
                changed=int(sum(a.argmax(1) != b.argmax(1))),
                n=len(a),
                fresh=sha(a),
                frozen=sha(b),
            ),
            indent=1,
        )
    )
    for n in (121240, 19850):
        for d in ("70", "236"):
            a, b = (x[:n], t) if d == "70" else (g.design(x[:n]), g.design(t))
            name = str(n) + "-" + d
            if d == "70":
                for s in SEEDS:
                    fit(name + f"-et-{s}", a, b, y[:n], extra(s))
            normfit(name, a, b, y[:n])
            for s in SEEDS:
                fit(
                    name + f"-boost-{s}",
                    a,
                    b,
                    y[:n],
                    HistGradientBoostingClassifier(
                        max_iter=50,
                        max_leaf_nodes=15,
                        early_stopping=False,
                        random_state=s,
                    ),
                )
            del a, b
            gc.collect()


def ablations():
    x, y = fit_data()
    orig = np.vstack(
        [
            np.load(f"inputs/blind/{k}.npz")["stats"]
            for k in ("development", "evaluation")
        ]
    )
    t = g.rounded(orig)
    i = np.arange(70)
    sel = dict(
        weights=i % 14 < 7,
        bias=i % 14 >= 7,
        moments=i % 7 < 2,
        quantiles=i % 7 >= 2,
        early=i < 42,
        late=i >= 42,
    )
    for j in range(5):
        sel["layer" + str(j + 1)] = i // 14 == j
    for name, mask in sel.items():
        for s in SEEDS:
            fit(f"abl-{name}-{s}", x[:, mask], t[:, mask], y, extra(s))
    z = g.design(x)
    w = g.design(t)
    cross = np.r_[170:178, 183:196]
    relative = np.r_[80:85, 86:95:2, 165:170, 178:192, 196:236]
    for name, remove in [
        ("nocross", cross),
        ("noref", relative),
        ("neither", np.union1d(cross, relative)),
    ]:
        mask = ~np.isin(np.arange(236), remove)
        a = z[:, mask]
        b = w[:, mask]
        for s in SEEDS:
            fit(f"abl-{name}-{s}", a, b, y, extra(s))
        del a, b
    del z, w
    for precision in (0, 4, 2):

        def quant(q):
            if precision == 0:
                return q
            m = np.where(q == 0, 1, abs(q))
            p = np.power(10.0, precision - 1 - np.floor(np.log10(m)))
            # Use exact public f-string conversion at rare half-way boundaries.
            c = q * p
            near = np.abs(np.abs(c - np.round(c)) - 0.5) < 1e-7
            # Resolve binary floating-point ties explicitly and keep decimal re-parsing exact.
            return np.fromiter(
                (float(format(v, "." + str(precision) + "g")) for v in q.ravel()),
                dtype="f8",
                count=q.size,
            ).reshape(q.shape)

        a, b = g.design(quant(x)), g.design(quant(orig))
        for s in SEEDS:
            fit(f"abl-precision{precision}-{s}", a, b, y, extra(s))
        del a, b
    link = np.load("inputs/links.npz")
    gr = link["group"]
    u = np.unique(gr)
    tr, first, index = np.unique(
        link["trajectory"], return_index=True, return_inverse=True
    )
    assert len(u) == 13740 and len(tr) == 13864 and np.array_equal(y[first][index], y)
    for s in SEEDS:
        perm = np.random.default_rng(s).permutation(u)
        shuffled = np.random.default_rng(s).permutation(y[first])[index]
        fit(
            f"abl-shuffle-{s}",
            x,
            t,
            shuffled,
            extra(s),
            {"unit": "trajectory", "assignment": sha(shuffled)},
        )
        for size in (10, 25, 50):
            ids = perm[: len(u) * size // 100]
            mask = np.isin(gr, ids)
            info = dict(
                groups=len(ids), rows=int(mask.sum()), selection=sha(np.where(mask)[0])
            )
            for d in (70, 236):
                a, b = (x[mask], t) if d == 70 else (g.design(x[mask]), g.design(t))
                fit(f"curve-{d}-{size}-{s}", a, b, y[mask], extra(s), info)


def raw(n):
    x, y = fit_data()
    order = json.load(open("locks/lineage.json"))["index"]

    def features(k):
        path = Path(f"inputs/rep/{k}.npz")
        assert (
            sha(path.read_bytes())
            == json.load(open(f"runs/extract-{k}.json"))["features"]
        )
        return np.load(path)["features"].astype("f8")

    tr = np.vstack([features(k) for k, row in order.items() if row["start"] < n])
    test = np.vstack(
        [np.load(f"inputs/blind/{k}.npz")["rep"] for k in ("development", "evaluation")]
    ).astype("f8")
    assert tr.shape == (n, 256)
    for name, sl in [
        ("eil80", slice(0, 80)),
        ("eil160", slice(0, 160)),
        ("path", slice(160, 256)),
        ("connected", None),
    ]:
        if sl is None:
            a = np.hstack([g.design(x[:n]), tr[:, 160:]])
            b = np.hstack(
                [
                    g.design(
                        np.vstack([targets(k) for k in ("development", "evaluation")])
                    ),
                    test[:, 160:],
                ]
            )
        else:
            a, b = tr[:, sl], test[:, sl]
        u, v = pair(a, b)
        fit(f"{n}-{name}-svm", u, v, y[:n], LinearSVC(C=1, dual=False, max_iter=4000))
        del u, v
        for s in SEEDS:
            fit(f"{n}-{name}-et-{s}", a, b, y[:n], extra(s))
        del a, b


if __name__ == "__main__":
    resources(2)
    OUT.mkdir(exist_ok=True, parents=True)
    for mode in sys.argv[1:]:
        if mode == "core":
            controls()
        elif mode == "ablate":
            ablations()
        elif mode == "raw":
            raw(19850)
        elif mode == "large":
            raw(121240)
        else:
            raise ValueError(mode)
