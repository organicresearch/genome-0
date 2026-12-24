"""Reconstruct from original model-zoo ZIPs alone. Archive digests are mandatory."""

import hashlib
import io
import json
import re

import numpy as np
import torch

FIELDS = (
    "model::nlin",
    "model::init_type",
    "model::dropout",
    "optim::optimizer",
    "optim::lr",
    "optim::wd",
)


def encoded(q):
    return json.dumps(
        q, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(b):
    return hashlib.sha256(
        np.ascontiguousarray(b) if isinstance(b, np.ndarray) else b
    ).hexdigest()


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
    if (
        len(ids) != 5
        or set(keys) != set(d)
        or sum(t.numel() for t in d.values()) > 100000
    ):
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
