"""Identity generation, device-neutral subject training and resume for G0-N2."""

from pathlib import Path
import argparse, json, platform, time
from datetime import datetime, timezone
import numpy as np
import torch
import extended as e
from design import seed, GRID

HERE = Path(__file__).resolve().parent
ARMS = ("plain", "center", "rms", "full")
TASKS = tuple(f"{d}{i:02}" for d in ("food", "hasy") for i in range(10))
COUNTS = (384, 40)


def stamps():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write(p, obj):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=1) + "\n")
    t.replace(p)


def plan():
    rng = np.random.default_rng(seed("N2", "grid"))
    recipe = np.concatenate([rng.permutation(32) for _ in range(4)])
    rows = {}
    for task in TASKS:
        for j in range(5):
            q = f"{task}-s{j:02}"
            rows[q] = dict(
                task=task,
                start=j,
                weight=seed("N2", "weights", q),
                bias=seed("N2", "bias", q),
                schedule=seed("N2", "schedule", q),
                grid=GRID[recipe[len(rows)]],
            )
    for field in ("weight", "schedule"):
        assert len({r[field] for r in rows.values()}) == 100
    return rows


def dataset(pics, tasks, backend):
    xs, vs, index = [], [], {}
    for c in sorted(tasks):
        x = (
            torch.from_numpy(pics[TASKS.index(c)]).to(
                device=backend, dtype=torch.float32
            )
            / 255
        )
        tr = x[:, :384].flatten(0, 1)
        sd, mu = torch.std_mean(tr, (0, 2, 3), correction=0, keepdim=True)
        assert (sd > 0).all()
        index[c] = len(index)
        xs.append((tr - mu) / sd)
        vs.append((x[:, 384:424].flatten(0, 1) - mu) / sd)
    return torch.stack(xs), torch.stack(vs), index


def train(inputs, dest, backend, size):
    assert backend in ("cpu", "mps", "cuda") and size in (5, 10, 20, 25, 50)
    e.setup()
    if backend == "cpu":
        torch.set_num_threads(5)
    start = time.monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    data = json.loads((inputs / "tasks.json").read_bytes())
    with np.load(inputs / "bank.npz", allow_pickle=False) as f:
        pics = f["x"]
    assert e.sha(pics) == data["bank"] and pics.shape == (20, 10, 424, 3, 32, 32)
    assert [r["task"] for r in data["groups"][::10]] == list(TASKS)
    recipes = plan()
    config = dict(
        backend=backend,
        batch=size,
        reader=None,
        torch=str(torch.__version__),
        np=np.__version__,
        python=platform.python_version(),
        bank=data["bank"],
        trainer=e.filehash(HERE / "extended.py"),
        runner=e.filehash(HERE / "study.py"),
        plan=e.filehash(HERE / "PLAN.md"),
        schedule=e.sha(json.dumps(recipes, sort_keys=True).encode()),
        accelerator=torch.cuda.get_device_name()
        if backend == "cuda"
        else platform.machine(),
        cudnn=torch.backends.cudnn.version() if backend == "cuda" else None,
    )
    manifest = dest / "settings.json"
    if manifest.exists():
        assert json.loads(manifest.read_bytes()) == config
    else:
        write(manifest, config)
    for i in range(0, 100, size):
        qs = list(recipes)[i : i + size]
        rs = [recipes[q] for q in qs]
        ds = dataset(pics, {r["task"] for r in rs}, backend)
        for policy in ARMS:
            cfg = e.config("replicate-" + policy)
            assert cfg["norm"] and cfg["epochs"] == 30 and cfg["transform"] == policy
            for a in range(4):
                code = f"{i:03}-{policy}-{a}"
                store = dest / (code + ".npz")
                receipt = dest / (code + ".json")
                if receipt.exists():
                    assert (
                        e.filehash(store) == json.loads(receipt.read_bytes())["sha256"]
                    )
                    continue
                started = stamps()
                then = time.monotonic()
                r = e.train(qs, rs, a, ds, cfg)
                if backend == "mps":
                    torch.mps.synchronize()
                if backend == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - then
                for key, x in r.items():
                    if x.dtype.kind == "f" and not np.isfinite(x).all():
                        raise ArithmeticError(
                            f"Nonfinite {key} in {code}. Stop for investigation."
                        )
                assert r["stats"].shape == (size, 7, 70) and r["flat30"].shape == (
                    size,
                    10853,
                )
                assert r["q"].tolist() == qs and (r["a"] == a).all()
                with store.with_suffix(".part").open("wb") as f:
                    np.savez(f, **r)
                store.with_suffix(".part").replace(store)
                write(
                    receipt,
                    dict(
                        sha256=e.filehash(store),
                        size=size,
                        block=code,
                        start=started,
                        end=stamps(),
                        fit_seconds=elapsed,
                    ),
                )
                print(
                    code,
                    size,
                    round(elapsed, 2),
                    "s | cumulative seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        del ds
    print("All subject fits recorded", stamps(), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    p.add_argument("--batch", type=int, default=20)
    a = p.parse_args()
    train(a.inputs, a.dest, a.device, a.batch)
