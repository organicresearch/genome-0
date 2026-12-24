"""Forecast from numerical inputs only. No target identity, quality or label import."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
from learn import sha, resources, env, FIT, dense
from safetensors.numpy import load_file
import genome as g


def targets(role):
    assert role in ("development", "evaluation")
    path = Path("inputs/blind") / (role + ".npz")
    expected = json.loads(Path("locks/custody.json").read_text())["reader"][role]
    assert sha(path.read_bytes()) == expected["blind"]
    with np.load(path) as f:
        x = g.rounded(f["stats"])
        assert sha(x) == expected["stats"] and sha(g.design(x)) == expected["design"]
        return x


def output(folder, values):
    folder.parent.mkdir(exist_ok=True, parents=True)
    for k, p in values.items():
        assert p.ndim == 2 and p.shape[1] == 4 and np.isfinite(p).all()
    if folder.exists():
        with np.load(folder) as b:
            assert set(values) == set(b.files)
            for k, v in values.items():
                np.testing.assert_array_equal(b[k], v)
    else:
        np.savez_compressed(folder, **values)
    return sha(folder.read_bytes())


def save(f, r):
    if not f.exists():
        with f.open("x") as out:
            json.dump(r, out, indent=1, allow_nan=False)
    else:
        assert json.loads(f.read_text())["sha"] == r["sha"]


def release(role):
    if role == "evaluation":
        assert Path("locks/calibration.json").is_file()
    resources(1)
    x = targets(role)
    t = time.perf_counter()
    model = g.load_reader()
    load = time.perf_counter() - t
    p = g.predict(x, model)
    h = output(Path("stats") / ("release-" + role + ".npz"), p)
    ti = {}
    for name, func in [
        ("all", lambda: g.predict(x, model)),
        ("forest", lambda: g.evaluate(g.select(model, "tree"), g.design(x))),
        ("neural", lambda: g.infer_nn(g.design(x), g.select(model, "nn"))),
    ]:
        dt = []
        for _ in range(5):
            t = time.perf_counter()
            func()
            dt.append(time.perf_counter() - t)
        ti[name] = dt
    save(
        Path("locks") / (role + "-release.json"),
        dict(
            sha=h,
            x=sha(x),
            n=len(x),
            release=g.SHA,
            times_s=ti,
            load_s=load,
            environment=env(),
        ),
    )
    print("Forecast hash", role, h, flush=True)


def primary_file(role):
    p = Path("stats") / ("release-" + role + ".npz")
    assert (
        sha(p.read_bytes()) == json.load(open("locks/" + role + "-release.json"))["sha"]
    )
    with np.load(p) as f:
        return dict(f)


@torch.inference_mode()
def fitted(arm, x, state):
    if arm == "combo":
        return g.predict(x, state)
    assert arm in ("70", "236")
    z = g.design(x) if arm == "236" else x
    t = torch.from_numpy(g.normalized(z, g.select(state, "nn")))
    model = dense(t.shape[1]).eval()
    model.load_state_dict(
        {k: torch.from_numpy(v) for k, v in g.select(state, "nn.mlp").items()}
    )
    return {"mlp": model(t).softmax(1).numpy()}


def score_models():
    resources(1)
    x = np.vstack([targets(r) for r in ["development", "evaluation"]])
    out = Path("stats/readers")
    out.mkdir(exist_ok=True)
    for path in sorted(FIT.glob("*.json")):
        k = path.stem
        if (out / (k + ".json")).exists():
            continue
        n, arm, s = k.split("-")
        stamp = json.load(path.open())
        model = path.with_suffix(".safetensors")
        assert sha(model.read_bytes()) == stamp["sha"]
        state = load_file(model)
        t = time.perf_counter()
        preds = fitted(arm, x, state)
        elapsed = time.perf_counter() - t
        h = output(out / (k + ".npz"), preds)
        save(
            out / (k + ".json"),
            dict(sha=h, fit=stamp, latency_s=elapsed, n=len(x), x=sha(x)),
        )
        print(k, h[:12], flush=True)


if __name__ == "__main__":
    for role in sys.argv[1:]:
        if role == "fits":
            score_models()
        else:
            release(role)
