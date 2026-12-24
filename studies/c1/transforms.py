"""Held-out images, candidate substitutions, channel interventions and diagnostics."""

import time, json, platform
from pathlib import Path
import torch, numpy as np
import subjects as s
from design import plan
from rep import paths


def change(p, kind, j=0, amount=1):
    u = p.copy()
    if kind == "identity":
        return [t.clone() for t in p]
    w, b, nextw = p[2 * j : 2 * j + 3]
    n, c = b.shape
    view = nextw.reshape(n, nextw.shape[1], c, -1)
    if kind in ("broken", "paired"):
        u[2 * j] = w.roll(amount, 1)
        u[2 * j + 1] = b.roll(amount, 1)
        if kind == "paired":
            u[2 * j + 2] = view.roll(amount, 2).reshape_as(nextw)
    elif kind == "scale":
        factor = torch.where(
            torch.arange(c, device=b.device) % 2 == 0, float(amount), 1.0 / amount
        ).to(b.dtype)
        u[2 * j] = w * factor.view(1, c, *([1] * (w.ndim - 2)))
        u[2 * j + 1] = b * factor
        u[2 * j + 2] = (view / factor[None, None, :, None]).reshape_as(nextw)
    else:
        raise ValueError(kind)
    return u


def configurations(kind):
    if kind == "identity":
        return [(0, 0)]
    return [(j, d) for j in range(4) for d in ((2, 4) if kind == "scale" else (1, 3))]


def pathview(p):
    return paths([v.detach().cpu().numpy() for v in p])


def execute(p, x, a):
    z = torch.cat([s.forward(p, t, a) for t in x.split(80, 1)], 1)
    assert torch.isfinite(z).all()
    return z


def rounded(x):
    return np.fromiter(
        (float(format(v, ".4g")) for v in x.flat), dtype="f8", count=x.size
    ).reshape(x.shape)


@torch.no_grad()
def test(p, x, a):
    z = torch.stack([execute(p, x, b) for b in range(4)], 1)
    ref = z[:, a].contiguous()
    stats = s.stats(p)
    path = pathview(p)
    answer = {"substitution": z.cpu().numpy(), "summary": stats, "path": path}
    repeated = execute(change(p, "identity"), x, a)
    assert torch.equal(repeated, ref)
    doubles = []
    for kind in ["paired", "broken"] + (["scale"] if a == 1 else []):
        logits = []
        features = []
        linked = []
        for j, d in configurations(kind):
            u = change(p, kind, j, d)
            new = s.stats(u)
            if kind != "scale":
                for w, v in zip(p, u, strict=True):
                    if w is not v:
                        assert torch.equal(
                            torch.sort(w.flatten(1), 1).values,
                            torch.sort(v.flatten(1), 1).values,
                        )
            scores = execute(u, x, a)
            if kind != "broken":
                mask = (ref.argmax(-1) != scores.argmax(-1)) | (
                    ~torch.isclose(ref, scores, atol=1.0e-4, rtol=1.0e-5).all(-1)
                )
                for i in torch.where(mask.any(1))[0].tolist():
                    # Original five-layer graph, exact stored FP32 inputs and tensors promoted to FP64.
                    ii = mask[i]
                    xx = x[i : i + 1, ii].double()
                    orig = execute([w[i : i + 1].double() for w in p], xx, a)
                    chk = execute([w[i : i + 1].double() for w in u], xx, a)
                    doubles.append(
                        dict(
                            a=a,
                            kind=kind,
                            j=j,
                            d=d,
                            local=i,
                            images=torch.where(ii)[0].tolist(),
                            fp32=int(
                                (
                                    ref[i, ii].argmax(-1) != scores[i, ii].argmax(-1)
                                ).sum()
                            ),
                            fp64=int((orig.argmax(-1) != chk.argmax(-1)).sum()),
                            max_err=float((orig - chk).abs().max()),
                            margin32=(
                                ref[i, ii].topk(2).values.diff(dim=-1).abs().flatten()
                            ).tolist(),
                            original64=orig[0].cpu().tolist(),
                            changed64=chk[0].cpu().tolist(),
                        )
                    )
            logits.append(scores.cpu().numpy())
            features.append(new)
            linked.append(pathview(u))
        answer[kind + "_z"] = np.stack(logits, 1)
        answer[kind + "_s"] = np.stack(features, 1)
        answer[kind + "_p"] = np.stack(linked, 1)
    return answer, doubles


def run(cfg, root, commit):
    s.setup()
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    name = cfg["name"]
    p = root / "subject" / name / "all.npz"
    assert s.filehash(p) == cfg["sha"]
    with np.load(p) as f:
        q, a, w = f["q"], f["a"], f["flat15"]
        ss = f["stats"][:, 4]
    d = plan()
    tasks = [d["quartets"][k]["task"] for k in q]
    pics, idx = s.bank(cfg, set(tasks), root, "cuda", part="test")
    log = []
    groups = []
    parts = []
    for act in range(4):
        ids = np.flatnonzero(a == act)
        for sub in np.array_split(ids, 2):
            x = pics[[idx[tasks[i]] for i in sub]]
            u = s.restore(torch.from_numpy(w[sub]).cuda())
            evidence, rows = test(u, x, act)
            for r in rows:
                r["row"] = int(sub[r.pop("local")])
            np.testing.assert_array_equal(ss[sub], evidence["summary"])
            log.extend(rows)
            groups.append(sub)
            parts.append(evidence)
        print(name, act, round(time.monotonic() - start, 2), flush=True)
    gathered = {}
    for key in set().union(*(set(z) for z in parts)):
        sub = np.concatenate(
            [h for h, z in zip(groups, parts, strict=True) if key in z]
        )
        gathered[key] = np.concatenate([z[key] for z in parts if key in z])[
            np.argsort(sub)
        ]
    assert gathered["substitution"].shape == (len(w), 4, 400, 10)
    assert gathered["scale_z"].shape == (len(w) // 4, 8, 400, 10)
    destination = root / "behavior"
    destination.mkdir(exist_ok=True, parents=True)
    data = destination / (name + ".npz")
    np.savez_compressed(data, **gathered)
    info = dict(
        name=name,
        n=len(q),
        cfg=cfg,
        seconds=time.monotonic() - start,
        gpu=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
        torch=str(torch.__version__),
        sha=s.filehash(data),
        bytes=data.stat().st_size,
        recheck=log,
        identity_bitwise=True,
        configurations={k: configurations(k) for k in ("paired", "broken", "scale")},
    )
    receipt = data.with_suffix(".json")
    receipt.write_text(json.dumps(info))
    commit()
    return s.filehash(receipt)
