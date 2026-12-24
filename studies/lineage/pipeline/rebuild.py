"""Reconstruct from original model-zoo ZIPs alone. Archive digests are mandatory."""

import hashlib
import io
import json
import pickle
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save

FIELDS = (
    "model::nlin",
    "model::init_type",
    "model::dropout",
    "optim::optimizer",
    "optim::lr",
    "optim::wd",
)


def encoded(q):
    return json.dumps(q, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(np.ascontiguousarray(b) if isinstance(b, np.ndarray) else b).hexdigest()


def digest(v):
    return sha(encoded(v))


def read(z, key, limit=500000):
    info = z.getinfo(key)
    if info.file_size > limit or info.is_dir():
        raise ValueError("bad size")
    return z.read(info)


def decode(buf):
    d = torch.load(io.BytesIO(buf), weights_only=True, map_location="cpu")
    if type(d) not in (dict, __import__("collections").OrderedDict) or len(d) != 10:
        raise ValueError("state")
    if not all(
        type(k) is str
        and re.fullmatch(r"module_list\.\d+\.(weight|bias)", k)
        and type(v) is torch.Tensor
        and v.dtype == torch.float32
        and v.layout == torch.strided
        for k, v in d.items()
    ):
        raise ValueError("invalid")
    ids = sorted(set(int(k.split(".")[1]) for k in d))
    keys = [f"module_list.{i}.{key}" for i in ids for key in ("weight", "bias")]
    if len(ids) != 5 or set(keys) != set(d) or sum(t.numel() for t in d.values()) > 100000:
        raise ValueError("schema")
    return [d[k].numpy().copy() for k in keys], keys


def stats(flat, layout):
    out = []
    for t in np.split(flat, np.cumsum([np.prod(v) for v in layout])[:-1], axis=1):
        x = t.astype("f8")
        out.append(
            np.column_stack(
                (
                    x.mean(1),
                    x.var(1),
                    np.percentile(x, [0, 25, 50, 75, 100], axis=1, method="linear").T,
                )
            )
        )
    return np.hstack(out)


def split(x, rows, ids):
    ids = np.asarray(ids)
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    seen = {}
    for i, r in enumerate(rows):
        merge(seen.setdefault(("seed", r["seed"]), i), i)
        for e, a, b, file, valid in r["ckpt"]:
            if e and valid != "ok":
                continue
            for key in [("canonical", a), ("sorted", b)]:
                merge(seen.setdefault(key, i), i)
    seed = 202612193
    col = np.random.default_rng(seed).choice(x.shape[1], 512, replace=False)
    proj = torch.nn.functional.normalize(torch.from_numpy(x[:, col].copy()), dim=-1)
    norm = torch.nn.functional.normalize(torch.from_numpy(x), dim=-1)
    ix = torch.from_numpy(ids)
    candidates = links = 0
    for i in range(0, len(x), 512):
        slab = proj[i : i + 512] @ proj.T
        slab[ix[i : i + 512, None] <= ix[None, :]] = -1
        u, v = torch.where(slab >= 0.90)
        u += i
        candidates += len(u)
        for a, b in zip(u.split(512), v.split(512)):
            if not len(a):
                continue
            keep = (norm[a] * norm[b]).sum(-1) >= 0.995
            for l, j in zip(ix[a[keep]].tolist(), ix[b[keep]].tolist()):
                merge(l, j)
                links += 1
    del norm
    roots = [root(i) for i in ids.tolist()]
    order = np.random.default_rng(seed).permutation(sorted(set(roots)))
    folds = np.split(order, [round(0.7 * len(order)), round(0.85 * len(order))])
    owner = {int(g): k for k, f in zip(("train", "dev", "test"), folds) for g in f}
    result = {}
    for role in ("train", "dev", "test"):
        mask = np.array([owner[i] == role for i in roots])
        result[role] = sha(save({"x": x[mask]}))
    return dict(
        candidates=candidates,
        confirmed=links,
        groups=len(order),
        input=result,
        families={
            r["id"]: [root(i), owner[root(i)]] for i, r in enumerate(rows) if i in set(ids.tolist())
        },
    )


def scan(path, s):
    torch.set_num_threads(1)
    t0 = time.time()
    for alg in ["sha256", "md5"]:
        with Path(path).open("rb") as f:
            assert hashlib.file_digest(f, alg).hexdigest() == s[alg]
    assert Path(path).stat().st_size == s["size"]
    large = s["kind"] == "rand"
    rows = []
    reject = Counter()
    batches = []
    pending = []
    ids = []
    whole = []
    with zipfile.ZipFile(path) as z:
        prefix = sorted(
            p.removesuffix("params.json")
            for p in z.namelist()
            if p.endswith("/params.json") and not p.startswith("__MACOSX/")
        )
        assert len(set(prefix)) == len(prefix) and 100 <= len(prefix) <= 10000
        ref, keys = decode(read(z, prefix[0] + "checkpoint_000000/checkpoints"))
        layout = [list(q.shape) for q in ref]
        print(s["kind"], "verified", len(prefix), layout, flush=True)
        for j, k in enumerate(prefix):
            p = json.loads(read(z, k + "params.json"))
            task = [str(p[f]) for f in FIELDS]
            r = dict(id=digest(k), task=task, seed=digest(p["seed"]), ckpt=[])
            if large:
                logs = [json.loads(q) for q in read(z, k + "result.json", 2**22).splitlines()]
                assert [q["training_iteration"] for q in logs] == list(range(51)) and len(
                    {q["trial_id"] for q in logs}
                ) == 1
                r["metrics"] = []
            for e in range(26):
                reason = "ok"
                a = b = file = ""
                try:
                    buf = read(z, k + f"checkpoint_{e:06d}/checkpoints")
                    file = sha(buf)
                    parts, names = decode(buf)
                    if [list(v.shape) for v in parts] != layout or (large and names != keys):
                        raise ValueError("shape")
                except KeyError:
                    reason = "missing"
                except (
                    ValueError,
                    RuntimeError,
                    pickle.UnpicklingError,
                    TypeError,
                    EOFError,
                    zipfile.BadZipFile,
                ):
                    reason = "malformed"
                if reason == "ok":
                    flat = np.concatenate([v.ravel() for v in parts])
                    if not np.isfinite(flat).all():
                        reason = "nonfinite"
                    elif abs(flat).max() > 100:
                        reason = "extreme"
                    a = sha(flat)
                    b = sha(np.concatenate([np.sort(v.ravel()) for v in parts]))
                    if large:
                        rec = logs[e]
                        assert all(rec["config"][k0] == p[k0] for k0 in (*FIELDS[:-1], "seed"))
                        q = np.array([rec["train_acc"], rec["test_acc"]], dtype="f8")
                        good = np.isfinite(q).all() and (q >= 0).all() and (q <= 1).all()
                        r["metrics"].append(q.tolist() if good else None)
                        if reason == "ok" and not good:
                            reason = "metrics"
                    if reason == "ok" and (not large or e):
                        pending.append(flat)
                        if large:
                            ids.append(j)
                            whole.append(flat)
                        if len(pending) == 256:
                            batches.append(stats(np.stack(pending), layout))
                            pending.clear()
                if reason != "ok":
                    reject[reason] += 1
                r["ckpt"].append([e, a, b, file, reason])
            rows.append(r)
            if (j + 1) % 512 == 0:
                print(s["kind"], j + 1, int(time.time() - t0), flush=True)
    if pending:
        batches.append(stats(np.stack(pending), layout))
    X = np.vstack(batches)
    meta = dict(
        source=s,
        rows=rows,
        layout=layout,
        keys=keys,
        reject=reject,
        total=len(X),
        summary=sha(X),
        torch=torch.__version__,
        numpy=np.__version__,
    )
    if large:
        matrix = np.stack(whole)
        whole.clear()
        meta["split"] = split(matrix, rows, ids)
        print("split", meta["split"]["groups"], meta["split"]["confirmed"], flush=True)
    meta["seconds"] = time.time() - t0
    print("complete", s["kind"], len(X), reject, meta["seconds"], flush=True)
    result = io.BytesIO()
    np.savez_compressed(result, X=X, metadata=np.frombuffer(encoded(meta), dtype="u1"))
    return result.getvalue()


if __name__ == "__main__":
    name = sys.argv[1]
    s = json.loads(Path(__file__).with_name("sources.json").read_text())[name]
    Path(sys.argv[3]).write_bytes(scan(sys.argv[2], s))
