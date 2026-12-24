"""G0-T. Fully grouped, disjoint attention networks. Input is a verified bank of source images."""

import time, platform, math, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from extended import (
    assignment,
    extra_plan,
    bank,
    setup,
    vector,
    stats,
    filehash,
    sha,
    fingerprints,
)
from design import seed, CLASSES

D = 16
SHAPES = [(D, 192)] + [(3 * D, D), (D, D), (2 * D, D), (D, 2 * D)] * 4 + [(10, D)]
ROLES = (3, 7, 11, 15, 17)
PARAMETERS = sum((d + 1) * k for k, d in SHAPES)
POS = 0.2 * torch.eye(16)


def plan():
    p = assignment()
    v = p["extend-plain"] + p["replicate-plain"]
    qr = extra_plan()["quartets"]
    specs = []
    for j, k in enumerate(v):
        specs.append(
            dict(
                q=k,
                task=qr[k]["task"],
                stage="transfer" if j >= 75 else "reference",
                init=seed("g7", "weight", k),
                order=seed("g7", "order", k),
            )
        )
    return specs


def params(rows, dev):
    w = []
    for row in rows:
        gen = torch.Generator(device="cpu").manual_seed(row["init"])
        r = []
        for k, d in SHAPES:
            r.extend(
                (
                    nn.init.xavier_uniform_(torch.empty(k, d), generator=gen),
                    torch.full((k,), 0.01),
                )
            )
        w.append(r)
    return [nn.Parameter(torch.stack(c).to(dev)) for c in zip(*w)]


def patch(x):
    # Row-major nonoverlapping patches, with identical ordering for all subjects.
    return (
        x.unfold(-2, 8, 8)
        .unfold(-2, 8, 8)
        .movedim(-5, -3)
        .reshape(*x.shape[:-3], 16, 192)
    )


def layer(x):
    return F.layer_norm(x, (x.shape[-1],), eps=1.0e-5)


def project(x, p, i):
    w, b = p[2 * i : 2 * i + 2]
    y = torch.baddbmm(b[:, None], x.reshape(len(w), -1, w.shape[-1]), w.transpose(1, 2))
    return y.view(*x.shape[:-1], w.shape[1])


def forward(x, p, a, norm, pos):
    z = project(x, p, 0) + pos
    for i in (1, 5, 9, 13):
        q, k, v = project(layer(z), p, i).chunk(3, -1)
        prob = torch.softmax((q @ k.transpose(-1, -2)) * 0.25, -1)
        z = z + project(prob @ v, p, i + 1)
        mid = project(layer(z), p, i + 2)
        if norm:
            mid = layer(mid)
        z = z + project([F.gelu, F.relu, torch.sigmoid, torch.tanh][a](mid), p, i + 3)
    return project(layer(z).mean(-2), p, 17)


@torch.no_grad()
def measure(rows, p, val, tid, a, norm, pos):
    logits = torch.cat(
        [forward(val[tid, j : j + 50], p, a, norm, pos) for j in range(0, 400, 50)], 1
    )
    assert torch.isfinite(logits).all()
    y = torch.arange(10, device=val.device).repeat_interleave(40)
    pred = logits.argmax(-1)
    count = F.one_hot(pred, 10).sum(1)
    loss = (
        F.cross_entropy(logits.flatten(0, 1), y.repeat(len(p[0])), reduction="none")
        .view(len(p[0]), 400)
        .mean(1)
    )
    return dict(
        hits=(pred == y).sum(1).cpu().numpy().astype("i2"),
        loss=loss.cpu().numpy(),
        dominant=count.amax(-1).cpu().numpy().astype("i2"),
        stats=stats(p),
        decisions=pred.cpu().numpy().astype("u1"),
    )


def orders(rows, epochs=15):
    return np.array(
        [
            [
                np.random.default_rng(seed("epoch", r["order"], e)).permutation(3840)
                for r in rows
            ]
            for e in range(epochs)
        ],
        dtype=np.int32,
    )


def train(rows, arrays, seq, a, norm, epochs=15):
    start = time.monotonic()
    x, val, idx = arrays
    dev = x.device
    pos = POS.to(dev)
    ids = torch.tensor([idx[r["task"]] for r in rows], device=dev)
    p = params(rows, dev)
    initial, _ = fingerprints(p)
    opt = torch.optim.AdamW(p, lr=0.003, weight_decay=0.001, fused=dev.type == "cuda")
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    hist = [measure(rows, p, val, ids, a, norm, pos)]
    for e in range(epochs):
        for ix in seq[e].split(128, 1):
            opt.zero_grad(set_to_none=True)
            logits = forward(x[ids[:, None], ix], p, a, norm, pos)
            loss = (
                F.cross_entropy(
                    logits.flatten(0, 1),
                    torch.div(ix, 384, rounding_mode="floor").flatten(),
                    reduction="sum",
                )
                / ix.shape[1]
            )
            loss.backward()
            with torch.no_grad():
                sq = sum(t.grad.flatten(1).square().sum(1) for t in p)
                factor = 10 / sq.sqrt().clamp_min(10)
                for t in p:
                    t.grad.mul_(factor.view(-1, *([1] * (t.ndim - 1))))
            opt.step()
        sch.step()
        if e + 1 in {1, 5, 15}:
            hist.append(measure(rows, p, val, ids, a, norm, pos))
    final = vector(p).detach().cpu().numpy()
    assert final.shape == (len(rows), PARAMETERS) and np.isfinite(final).all()
    hashes, _ = fingerprints(p)
    result = {k: np.stack([s[k] for s in hist], axis=1) for k in hist[0]}
    result.update(initial=initial, final=final, hashes=hashes)
    return result, time.monotonic() - start


def run(cfg, root, commit):
    t = time.monotonic()
    setup()
    rows = plan()
    assert cfg["rows"] == rows and len(rows) == 125
    dev = "cuda"
    x, val, idx = bank(cfg, {r["task"] for r in rows}, root, dev)
    x = patch(x)
    val = patch(val)
    seq = orders(rows)
    digest = sha(seq)
    orders_dev = torch.tensor(seq, dtype=torch.long, device=dev)
    report = dict(
        n=1000,
        parameters=PARAMETERS,
        cfg=cfg,
        shapes=SHAPES,
        order=digest,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        np=np.__version__,
        python=platform.python_version(),
        panels=[],
    )
    folder = root / "trans"
    folder.mkdir()
    print("ready", len(rows), PARAMETERS, round(time.monotonic() - t, 1), flush=True)
    ref = None
    for norm in (False, True):
        for a in range(4):
            d, sec = train(rows, (x, val, idx), orders_dev, a, norm)
            if ref is None:
                ref = d["stats"][:, 0]
            assert np.array_equal(ref, d["stats"][:, 0])
            key = f"v{int(norm)}-{a}"
            f = folder / (key + ".npz")
            np.savez_compressed(f, **d)
            report["panels"].append(
                dict(k=key, a=a, norm=norm, sha=filehash(f), sec=sec, n=len(rows))
            )
            print(
                "complete",
                key,
                round(sec, 2),
                round(time.monotonic() - t, 1),
                flush=True,
            )
    report.update(sec=time.monotonic() - t, peak=torch.cuda.max_memory_allocated())
    meta = folder / "report.json"
    meta.write_text(json.dumps(report))
    commit()
    return filehash(meta)
