"""Pinned offline Theta mean adapter and token-equivalence checks."""

import time, hashlib, json, resource, platform
import numpy as np, torch
from pathlib import Path


def checksum(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


REPO = "weightspacelabs/theta-200M"
REVISION = "f7e7f518f777035b8cb0dedf835603145c3caedf"
FILES = {
    "config.json": (
        110,
        "2a89eb34d448f22d9832545ac3268d98dccdc65919d43df2cb0ad271b8699b59",
    ),
    "model/config.json": (
        41,
        "3414d57c9febcd84e1485aa9ef6be6df58cd1f34dc2bc3bf9462e55c7a5ca39d",
    ),
    "preprocessing/lape_config.json": (
        440,
        "4329e20491cbc5316718cf5aefb74ee56d650403607564e90349a0e015e15170",
    ),
    "model/model.safetensors": (
        864820232,
        "b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc",
    ),
}


def checked(path, size, sha):
    return path.is_file() and path.stat().st_size == size and checksum(path) == sha


def verify(root):
    for name, (size, sha) in FILES.items():
        if not checked(root / name, size, sha):
            raise ValueError("Unverified Theta file")
    if {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} != set(FILES):
        raise ValueError("Unexpected files in Theta directory")


def pipeline(root: Path, device):
    from safetensors.torch import load_file
    from theta import ThetaConfig, ThetaModel, WeightSpacePipeline
    from theta.pipeline_weight_space import PIPELINE_CONFIG

    directory = root / REVISION
    verify(directory)
    config = json.loads((directory / "model/config.json").read_text())
    model = ThetaModel(ThetaConfig(**config))
    state = load_file(directory / "model/model.safetensors", device="cpu")
    model.load_state_dict(state, strict=True)
    del state
    model.requires_grad_(False).eval().to(device)
    return WeightSpacePipeline(
        model=model,
        lape_config=json.loads(
            (directory / "preprocessing/lape_config.json").read_text()
        ),
        **PIPELINE_CONFIG,
        use_amp=device == "cuda",
    )


KEYS = [f"module_list.{i}.{s}" for i in (0, 4, 8, 13, 16) for s in ("weight", "bias")]


def state(v, dims):
    return dict(
        zip(
            KEYS,
            [
                u.reshape(*d)
                for u, d in zip(
                    v.split([int(np.prod(d)) for d in dims]), dims, strict=True
                )
            ],
            strict=True,
        )
    )


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


@torch.inference_mode()
def run(
    cfg,
    commit,
    *,
    source=Path("/source"),
    encoded=Path("/encoded"),
    theta_root=Path("/theta"),
):
    """Only filesystem roots are parameterized for the standalone release."""
    torch.set_num_threads(1)
    t = time.monotonic()
    k = cfg["name"]
    root = encoded / k
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / "receipt.json"
    if receipt.exists():
        assert json.loads(receipt.read_bytes())["cfg"] == cfg
        return checksum(receipt)
    dims = cfg["layout"]
    if cfg["target"]:
        with np.load(source / (k + ".npz")) as f:
            x = f["flat"]
    else:
        x = np.load(source / k / "flat.npy")
    assert sha(x) == cfg["x"] and x.dtype == np.float32 and x.shape[0] == cfg["n"]
    pipe = pipeline(theta_root, "cuda")
    net = pipe.model.autoencoder
    count = sum(
        v.numel()
        for m in (net.encoder, net.sampler.fc_mean, net.signal_modules["encoder"])
        for v in m.parameters()
    )
    assert (
        count == 104763648
        and sum(v.numel() for v in pipe.model.parameters()) == 216198784
    )
    null = {key: torch.zeros(512) for key in KEYS}

    def window(v):
        rows = pipe.prepare_state(state(v, dims), lape=null)
        assert len(rows) == 1 and int(rows[0].mask.sum()) == x.shape[1]
        return rows[0]

    w = window(torch.arange(1, x.shape[1] + 1, dtype=torch.float32))
    indices = w.tokens.long()
    assert (
        torch.equal(indices[w.mask].sort().values, torch.arange(1, x.shape[1] + 1))
        and not indices[~w.mask].any()
    )
    active = w.mask.any(-1)
    coords = w.pos[active, 0]
    assert sorted(set(coords.tolist())) == list(range(10))

    # Use the exact same padded encoder input as the package. Validate the gather map at multiple positions.
    def pack(v):
        return torch.nn.functional.pad(v, (1, 0))[:, indices]

    for i in sorted(set([0, 1, len(x) // 2, len(x) - 1])):
        v = torch.from_numpy(x[i])
        r = window(v)
        assert (
            torch.equal(r.tokens, pack(v[None])[0])
            and torch.equal(r.mask, w.mask)
            and torch.equal(r.pos, w.pos)
        )
        assert set(r.signals) == set(w.signals) and all(
            torch.equal(r.signals[l], w.signals[l]) for l in w.signals
        )
    start = time.monotonic()
    out = []
    records = []
    for j in range(0, len(x), 2048):
        file = root / f"{j:06d}.npy"
        done = file.with_suffix(".json")
        if not done.exists():
            chunk = x[j : j + 2048]
            pooled = []
            t0 = time.monotonic()
            for b in range(0, len(chunk), 32):
                q = pack(torch.from_numpy(chunk[b : b + 32]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    means = pipe.model.encode(
                        list(q.unbind(0)),
                        [w.pos] * len(q),
                        signals=[w.signals] * len(q),
                        batch_size=len(q),
                    )
                z = torch.stack([v[active] for v in means]).float()
                assert z.shape == (len(q), len(coords), 128)
                pooled.append(
                    torch.cat(
                        [z.mean(1), z.std(1, correction=0)]
                        + [z[:, coords == l].mean(1) for l in range(10)],
                        -1,
                    ).numpy()
                )
            arr = np.vstack(pooled)
            assert np.isfinite(arr).all()
            np.save(file, arr)
            rec = dict(
                start=j,
                n=len(arr),
                duration=time.monotonic() - t0,
                sha=checksum(file),
                input=sha(chunk),
                code=cfg["code"],
            )
            done.write_text(json.dumps(rec))
            commit()
            print(k, j, len(arr), round(time.monotonic() - t, 2), flush=True)
        rec = json.loads(done.read_text())
        assert (
            rec["code"] == cfg["code"]
            and rec["sha"] == checksum(file)
            and rec["input"] == sha(x[j : j + 2048])
        )
        records.append(rec)
        out.append(np.load(file))
    ans = np.vstack(out)
    assert ans.shape == (len(x), 1536)
    np.savez_compressed(root / "prior.npz", z=ans)
    rec = dict(
        cfg=cfg,
        layout_positions=len(coords),
        window=int(len(w.mask)),
        encoding_s=sum(r["duration"] for r in records),
        total_s=time.monotonic() - t,
        load_s=start - t,
        encoder=count,
        pretrained=216198784,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        peak=torch.cuda.max_memory_allocated(),
        process_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        sha=checksum(root / "prior.npz"),
        bytes=(root / "prior.npz").stat().st_size,
        revision=REVISION,
        records=records,
    )
    receipt.write_text(json.dumps(rec))
    commit()
    return checksum(receipt)
