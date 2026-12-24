"""Held-out images, candidate substitutions, channel interventions and diagnostics."""

import time, json, platform
from pathlib import Path
import torch, numpy as np
import extended as s
from extended import extra_plan as plan


from transforms import change, configurations, pathview


def execute(p, x, a, policy):
    z = torch.cat([s.forward(p, t, a, norm=policy) for t in x.split(80, 1)], 1)
    assert torch.isfinite(z).all()
    return z


@torch.no_grad()
def test(p, x, a, policy):
    z = torch.stack([execute(p, x, b, policy) for b in range(4)], 1)
    ref = z[:, a].contiguous()
    stats = s.stats(p)
    path = pathview(p)
    answer = {"substitution": z.cpu().numpy(), "summary": stats, "path": path}
    repeated = execute(change(p, "identity"), x, a, policy)
    assert torch.equal(repeated, ref)
    doubles = []
    for kind in ["paired", "broken"]:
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
            scores = execute(u, x, a, policy)
            if kind != "broken":
                mask = (ref.argmax(-1) != scores.argmax(-1)) | (
                    ~torch.isclose(ref, scores, atol=1.0e-4, rtol=1.0e-5).all(-1)
                )
                for i in torch.where(mask.any(1))[0].tolist():
                    # Original five-layer graph, exact stored FP32 inputs and tensors promoted to FP64.
                    ii = mask[i]
                    xx = x[i : i + 1, ii].double()
                    orig = execute([w[i : i + 1].double() for w in p], xx, a, policy)
                    chk = execute([w[i : i + 1].double() for w in u], xx, a, policy)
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
        q, a, w = f["q"], f["a"], f["flat30"]
        ss = f["stats"][:, -1]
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
            evidence, rows = test(u, x, act, name.split("-")[1])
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
    assert gathered["paired_z"].shape == (len(w), 8, 400, 10)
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
        configurations={k: configurations(k) for k in ("paired", "broken")},
    )
    receipt = data.with_suffix(".json")
    receipt.write_text(json.dumps(info))
    commit()
    return s.filehash(receipt)
