"""Matched activation interventions. Custodian only. No reader or test labels from the archive."""

from pathlib import Path
from collections import defaultdict
import os, json, time, math, platform, hashlib
import numpy as np
import torch
from torch.nn import functional as F
from torch import nn
from design import plan, panels, seed, NTRAIN, NVAL, NTEST, DOMAINS

INIT = (
    nn.init.kaiming_normal_,
    nn.init.kaiming_uniform_,
    nn.init.xavier_normal_,
    nn.init.xavier_uniform_,
)
ACT = (
    F.gelu,
    F.relu,
    torch.sigmoid,
    torch.tanh,
    lambda z: F.leaky_relu(z, 0.1),
    F.silu,
    None,
    lambda z: z,
)


def sha(z):
    if isinstance(z, torch.Tensor):
        z = z.detach().cpu().numpy()
    if isinstance(z, np.ndarray):
        z = np.ascontiguousarray(z)
    return hashlib.sha256(z).hexdigest()


def filehash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


CONDITIONS = ("grid", "gridnorm", "plain", "center", "rms", "full")


def extra_plan():
    from design import GRID

    d = plan()
    names = [f"tiny{i:02}" for i in range(7, 12)] + [
        f"draw{i:02}" for i in range(9, 14)
    ]
    rng = np.random.default_rng(seed("follow", "grid"))
    recipe = np.hstack([rng.permutation(32) for _ in range(2)])
    for i, k in enumerate(names):
        assert d["tasks"][k]["role"] == "confirm" and not d["tasks"][k]["matrix"]
        for j in range(5):
            q = f"{k}-r{j:02}"
            d["quartets"][q] = dict(
                task=k,
                start=j,
                weight=seed("follow", "weights", q),
                bias=seed("follow", "bias", q),
                schedule=seed("follow", "schedule", q),
                grid=GRID[recipe[i * 5 + j]],
            )
    return d


def assignment():
    train = panels(plan())["long"]
    d = extra_plan()
    test = [q for q in d["quartets"] if "-r" in q]
    assert len(train) == 75 and len(test) == 50
    return {
        **{"extend-" + k: train for k in CONDITIONS[1:-1]},
        **{"replicate-" + k: test for k in CONDITIONS},
    }


def config(name):
    arm = name.split("-")[1]
    assert name in assignment()
    return dict(
        arch="cnn",
        bias="constant",
        norm=arm not in ("grid", "gridnorm"),
        transform=arm,
        epochs=30,
        unknown=False,
    )


def shapes(arch):
    if arch in ("dense", "rdense"):
        return [(32, 192), (32, 32), (32, 32), (32, 32), (10, 32)]
    assert arch in ("cnn", "rcnn", "wide")
    w = 2 if arch == "wide" else 1
    return [
        (16 * w, 3, 3, 3),
        (32 * w, 16 * w, 3, 3),
        (15 * w, 32 * w, 3, 3),
        (20 * w, 60 * w),
        (10, 20 * w),
    ]


def vector(p):
    return torch.cat([w.flatten(1) for w in p], 1)


def restore(v, arch="cnn"):
    dims = [r for s in shapes(arch) for r in (s, (s[0],))]
    return [
        a.reshape(len(v), *s)
        for s, a in zip(dims, v.split([math.prod(s) for s in dims], 1), strict=True)
    ]


def starts(arch, bias, rs, dev):
    def one(r):
        g = torch.Generator().manual_seed(r["weight"])
        h = torch.Generator().manual_seed(r["bias"])
        fields = []
        for shape in shapes(arch):
            w = torch.empty(shape)
            INIT[r["grid"][0]](w, generator=g)
            b = torch.full((shape[0],), 0.01 if bias == "constant" else 0.0)
            if bias == "random":
                limit = math.prod(shape[1:]) ** -0.5
                b.uniform_(-limit, limit, generator=h)
            fields.extend([w, b])
        return fields

    return [
        nn.Parameter(torch.stack(f).to(dev))
        for f in zip(*(one(r) for r in rs), strict=True)
    ]


def affine(w, b, z):
    return torch.baddbmm(b[:, None, :], z, w.transpose(1, 2))


def forward(p, x, a, arch="cnn", norm=False, drop=None, probe=None):
    n, b = x.shape[:2]

    def act(z, j):
        if norm in ("gridnorm", "full"):
            z = F.layer_norm(z, z.shape[2:])
        elif norm in ("center", "rms"):
            reduce = tuple(range(2, z.ndim))
            if norm == "center":
                z = z - z.mean(reduce, keepdim=True)
            else:
                z = z * torch.rsqrt(z.square().mean(reduce, keepdim=True) + 1.0e-5)
        else:
            assert norm in ("grid", "plain")
        k = j % 2 if a == 6 else a
        out = ACT[k](z)
        if probe is not None:
            u = z.detach()
            slope = (
                out * (1 - out)
                if k == 2
                else 1 - out.square()
                if k == 3
                else (u > 0)
                if k == 1
                else 0.5 * (1 + torch.erf(u / 2**0.5))
                + u * torch.exp(-u.square() / 2) / math.sqrt(2 * math.pi)
                if k == 0
                else torch.ones_like(u)
            )
            probe.append(
                torch.stack(
                    [
                        u.flatten(1).mean(1),
                        u.flatten(1).square().mean(1),
                        (slope.float().abs() < 0.05).flatten(1).float().mean(1),
                    ],
                    1,
                )
            )
        if drop is not None:
            keep = F.dropout(out, p=0.5, training=True)
            out = torch.where(drop.view(n, *([1] * (out.ndim - 1))), keep, out)
        return out

    if arch in ("dense", "rdense"):
        z = F.avg_pool2d(x.flatten(0, 1), 4).reshape(n, b, -1)
        for i in range(4):
            t = affine(p[2 * i], p[2 * i + 1], z)
            if i > 0 and arch == "rdense":
                t = t + z
            z = act(t, i)
    else:
        z = x
        for i in range(3):
            w, bias = p[2 * i : 2 * i + 2]
            inp = z.transpose(0, 1).reshape(b, -1, *z.shape[-2:])
            t = F.max_pool2d(
                F.conv2d(inp, w.flatten(0, 1), bias.flatten(), groups=n), 2
            )
            t = t.view(b, n, w.shape[1], *t.shape[-2:]).transpose(0, 1)
            if i > 0 and arch == "rcnn":
                skip = F.avg_pool2d(z.flatten(0, 1)[:, :, 1:-1, 1:-1], 2)
                skip = skip.reshape(n, b, -1, *t.shape[-2:])
                if t.shape[2] > skip.shape[2]:
                    skip = F.pad(skip, (0, 0, 0, 0, 0, t.shape[2] - skip.shape[2]))
                t = t + skip[:, :, : t.shape[2]]
            z = act(t, i)
        z = act(affine(p[6], p[7], z.flatten(2)), 3)
    return affine(p[8], p[9], z)


def bank(cfg, tasks, root, dev, part="train"):
    xs = []
    vs = []
    ts = []
    index = {}
    m = plan()["tasks"]
    for dom in DOMAINS:
        ids = [k for k, t in m.items() if t["domain"] == dom]
        if not any(k in tasks for k in ids):
            continue
        path = root / "media" / (dom + ".npz")
        assert filehash(path) == cfg["banks"][dom]
        with np.load(path) as f:
            pics = f["x"]
        for i, k in enumerate(ids):
            if k not in tasks:
                continue
            x = torch.from_numpy(pics[i]).to(device=dev, dtype=torch.float32) / 255
            if x.size(2) == 1:
                x = x.expand(-1, -1, 3, -1, -1)
            tr = x[:, :NTRAIN].flatten(0, 1)
            sd, mu = torch.std_mean(tr, (0, 2, 3), correction=0, keepdim=True)
            index[k] = len(index)
            if part == "train":
                xs.append((tr - mu) / sd)
                vs.append((x[:, NTRAIN : NTRAIN + NVAL].flatten(0, 1) - mu) / sd)
            else:
                ts.append((x[:, NTRAIN + NVAL :].flatten(0, 1) - mu) / sd)
        del pics
    assert set(index) == tasks
    if part == "train":
        return torch.stack(xs), torch.stack(vs), index
    return torch.stack(ts), index


def stats(p):
    z = []
    for t in p:
        flat = t.detach().cpu().numpy().reshape(len(t), -1).astype("f8")
        z.extend(
            [
                flat.mean(1),
                flat.var(1),
                *np.percentile(flat, [0, 25, 50, 75, 100], axis=1, method="linear"),
            ]
        )
    return np.column_stack(z)


def fingerprints(p):
    v = vector(p).detach().cpu().numpy()
    return np.array([sha(u) for u in v], dtype="S64"), np.array(
        [sha(u) for u in np.sort(v, axis=1)], dtype="S64"
    )


@torch.no_grad()
def observe(p, val, tids, a, cfg):
    results = []
    sensors = []
    for offset in range(0, val.shape[1], 80):
        probe = []
        y = forward(
            p,
            val[tids, offset : offset + 80],
            a,
            cfg["arch"],
            cfg["transform"],
            probe=probe,
        )
        results.append(y)
        sensors.append(torch.stack(probe, 1))
    z = torch.cat(results, 1)
    assert torch.isfinite(z).all()
    truth = torch.arange(10, device=z.device).repeat_interleave(NVAL)
    loss = F.cross_entropy(
        z.transpose(1, 2).contiguous(), truth.expand(len(z), -1), reduction="none"
    )
    counts = F.one_hot(z.argmax(-1), 10).sum(1)
    return dict(
        stats=stats(p),
        hits=(z.argmax(-1) == truth[None]).sum(1).cpu().numpy().astype("i2"),
        dominant=counts.amax(-1).cpu().numpy().astype("i2"),
        loss=loss.mean(1).cpu().numpy(),
        preact=torch.stack(sensors).mean(0).cpu().numpy(),
    )


def train(qs, rs, a, tensors, cfg, *, epochs=None):
    x, val, index = tensors
    dev = x.device
    p = starts(cfg["arch"], cfg["bias"], rs, dev)
    initial, ist = fingerprints(p)
    tids = torch.tensor([index[r["task"]] for r in rs], device=dev)
    normalized = cfg["norm"]
    sgd = rs[0]["grid"][2]
    assert normalized or all(r["grid"][2] == sgd for r in rs)
    drop = (
        None
        if normalized
        else torch.tensor([bool(r["grid"][1]) for r in rs], device=dev)
    )
    wd = torch.tensor([0.01 if r["grid"][3] else 0.001 for r in rs], device=dev)
    groups = [(w, wd.view(-1, *([1] * (w.ndim - 1)))) for w in p]
    kwargs = {"fused": dev.type == "cuda"}
    if normalized:
        opt = torch.optim.AdamW(p, lr=0.003, weight_decay=0.001, **kwargs)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, cfg["epochs"], eta_min=0.0001
        )
    else:
        opt = (
            torch.optim.SGD(p, lr=0.001, momentum=0.9, **kwargs)
            if sgd
            else torch.optim.Adam(p, lr=0.001, **kwargs)
        )
    torch.manual_seed(seed("dropout", list(qs)))
    rngs = [np.random.default_rng(r["schedule"]) for r in rs]
    times = defaultdict(list)
    special = {}
    orders = [hashlib.sha256() for _ in rs]
    outcome = {}
    max_epoch = epochs or cfg["epochs"]
    for e in range(max_epoch + 1):
        if e:
            seq = np.stack([r.permutation(10 * NTRAIN).astype("i4") for r in rngs])
            for h, ids in zip(orders, seq, strict=True):
                h.update(ids)
            for ix in torch.as_tensor(seq, device=dev, dtype=torch.long).split(
                64, dim=1
            ):
                opt.zero_grad(set_to_none=True)
                z = forward(
                    p, x[tids[:, None], ix], a, cfg["arch"], cfg["transform"], drop
                )
                loss = (
                    F.cross_entropy(
                        z.flatten(0, 1),
                        torch.div(ix, NTRAIN, rounding_mode="floor").flatten(),
                        reduction="sum",
                    )
                    / ix.shape[1]
                )
                loss.backward()
                with torch.no_grad():
                    n2 = sum(w.grad.flatten(1).square().sum(1) for w in p)
                    factor = 10 / n2.sqrt().clamp_min(10)
                    for w, scale in groups:
                        w.grad.mul_(factor.view(-1, *([1] * (w.ndim - 1))))
                        if not normalized:
                            w.grad.addcmul_(w, scale)
                opt.step()
            if normalized:
                schedule.step()
        if e in {0, 1, 5, 10, 15, 25, 30, max_epoch}:
            for key, v in observe(p, val, tids, a, cfg).items():
                times[key].append(v)
            if e == 15 or e == max_epoch:
                fp, sorted_fp = fingerprints(p)
                outcome.update({f"hash{e}": fp, f"sorted{e}": sorted_fp})
                state = (
                    torch.cuda.get_rng_state()
                    if dev.type == "cuda"
                    else torch.get_rng_state()
                )
                outcome[f"masks{e}"] = np.array([sha(state)] * len(rs), dtype="S64")
                outcome[f"order{e}"] = np.array(
                    [h.hexdigest() for h in orders], dtype="S64"
                )
                if cfg["arch"] == "cnn" and e == 30 and cfg["bias"] == "constant":
                    special[f"flat{e}"] = vector(p).detach().cpu().numpy().copy()
    return {
        **{k: np.stack(v, 1) for k, v in times.items()},
        **special,
        **outcome,
        "initial": initial,
        "initial_sorted": ist,
        "q": np.array(qs, dtype="U16"),
        "a": np.full(len(rs), a, dtype="i1"),
    }


def setup():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run(cfg, root, commit):
    setup()
    t = time.monotonic()
    p = extra_plan()
    name = cfg["name"]
    qs = assignment()[name]
    c = config(name)
    tasks = {p["quartets"][q]["task"] for q in qs}
    data = bank(cfg, tasks, root, "cuda")
    assert cfg["allocation"] == sha(json.dumps(qs).encode())
    groups = (
        [qs]
        if c["norm"]
        else [[q for q in qs if p["quartets"][q]["grid"][2] == s] for s in (0, 1)]
    )
    folder = root / "subject" / name
    folder.mkdir(parents=True, exist_ok=True)
    logs = []
    parts = []
    for h, batch in enumerate(groups):
        rs = [p["quartets"][q] for q in batch]
        for i in range(4):
            a = i + 4 * int(c["unknown"])
            path = folder / f"{h}-{a}.npz"
            receipt = path.with_suffix(".json")
            if not receipt.exists():
                before = time.monotonic()
                r = train(batch, rs, a, data, c)
                np.savez(path, **r)
                stamp = dict(
                    n=len(rs),
                    a=a,
                    sec=time.monotonic() - before,
                    hash=filehash(path),
                    cfg=cfg,
                )
                receipt.write_text(json.dumps(stamp))
                commit()
                print(
                    name, h, a, len(batch), round(time.monotonic() - t, 2), flush=True
                )
            note = json.loads(receipt.read_text())
            assert note["hash"] == filehash(path) and note["cfg"] == cfg
            logs.append(note)
            with np.load(path) as f:
                parts.append(dict(f))
    out = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    for key, arr in out.items():
        if arr.dtype.kind == "f":
            assert np.isfinite(arr).all(), key
    n = len(out["q"])
    assert n == len(qs) * 4
    for q in qs:
        ii = np.where(out["q"] == q)[0]
        assert len(ii) == 4 and len(set(out["a"][ii])) == 4
        for k in (
            "initial",
            "order15",
            "masks15",
            f"order{c['epochs']}",
            f"masks{c['epochs']}",
        ):
            assert len(np.unique(out[k][ii])) == 1, (q, k)
    path = folder / "all.npz"
    np.savez_compressed(path, **out)
    r = dict(
        settings=c,
        n=n,
        gpu=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
        sec=time.monotonic() - t,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        np=np.__version__,
        python=platform.python_version(),
        sha=filehash(path),
        bytes=path.stat().st_size,
        parts=logs,
    )
    (folder / "all.json").write_text(json.dumps(r))
    commit()
    return r
