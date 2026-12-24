"""Predict the shared hidden activation of each CNN3 classifier in a SafeTensors file."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.numpy import load
from torch import nn

ARCHIVE = Path(__file__).resolve().parent / "recovery.safetensors.gz"
SHAPES = ((16, 3, 3, 3), (32, 16, 3, 3), (15, 32, 3, 3), (20, 60), (10, 20))
CLASSES = ("gelu", "relu", "sigmoid", "tanh")
SEEDS = (1297, 1709, 1801)


def seven(a):
    """Summarize each model separately, keeping the batch dimension."""
    x = a.reshape(len(a), -1).astype("f8")
    return np.column_stack(
        (
            x.mean(1),
            x.var(1),
            np.percentile(x, [0, 25, 50, 75, 100], axis=1, method="linear").T,
        )
    )


def rounded(x):
    return np.array([float(f"{v:.4g}") for v in x.flat], dtype="f8").reshape(x.shape)


def balance(parts):
    """Work in float64 before the existing four-significant-figure step."""
    a, b, c, *rest = parts
    a, b, c = (v.astype(np.float64) for v in (a, b, c))
    if (
        a.shape[1:] != (16, 3, 3, 3)
        or b.shape != a.shape[:2]
        or c.shape != (len(a), 32, 16, 3, 3)
    ):
        raise ValueError("Expected CNN3")
    incoming = np.sqrt(np.square(a).sum((2, 3, 4)))
    outgoing = np.sqrt(np.square(c).mean((1, 3, 4)) * np.prod(c.shape[2:]))
    if not (np.isfinite(incoming + outgoing) & (incoming > 0) & (outgoing > 0)).all():
        raise ValueError("Undefined channel scale")
    return rescale([a, b, c, *rest], np.sqrt(outgoing / incoming))


def rescale(parts, multipliers=None):
    a, b, c, *rest = parts
    if multipliers is None:
        multipliers = np.broadcast_to(np.array([4.0, 0.25] * 8), b.shape)
    if (
        multipliers.shape != b.shape
        or (multipliers <= 0).any()
        or not np.isfinite(multipliers).all()
    ):
        raise ValueError("Positive scale required")
    return [
        a * multipliers[:, :, None, None, None],
        b * multipliers,
        c / multipliers[:, None, :, None, None],
        *rest,
    ]


def design(x):
    """Expand the 70 rounded statistics into the 236 features used during training."""
    if x.ndim != 2 or x.shape[1] != 70 or not np.isfinite(x).all() or not len(x):
        raise ValueError("Expected complete records of 70 weight statistics")
    a = x.reshape(-1, 10, 7).astype("f8")
    m, v, lo, q1, q2, q3, hi = a.transpose(2, 0, 1)
    if (v < 0).any():
        raise ValueError("Negative variance")
    sd = np.sqrt(v).clip(min=1.0e-9)
    delta = m.copy()
    # Odd rows are biases. Measure their drift from the training initializer.
    delta[:, 1::2] -= 0.01
    bias = delta[:, 1::2]
    radius = np.hypot(bias, sd[:, 1::2])
    spread = np.log(sd)
    centre = (q2 - m) / sd
    left = (lo - m) / sd
    right = (hi - m) / sd
    scale = np.log(radius)
    layers = [
        x,
        spread,
        scale,
        delta / sd,
        centre,
        left,
        right,
        (q3 - q1) / sd,
        (q3 + q1 - 2 * q2) / sd,
        left + right,
        np.abs(left + right),
        bias / radius,
        np.diff(spread[:, ::2]),
        np.diff(spread[:, 1::2]),
        spread[:, ::2] - scale,
        scale - scale.mean(1, keepdims=True),
        scale[:, :-1] - scale[:, 1:],
        np.diff((m / sd)[:, ::2]),
        (q2[:, 1::2] - 0.01) / radius,
        (lo[:, 1::2] - 0.01) / radius,
        (hi[:, 1::2] - 0.01) / radius,
    ]
    for t in (lo, q1, q2, q3, hi):
        layers.append(np.log(np.abs(t[:, 1::2] - 0.01).clip(min=1.0e-10)))
    z = np.hstack(layers)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite input")
    return z


def build(w):
    return nn.Sequential(
        nn.Linear(w, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.12),
        nn.Linear(256, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Dropout(0.08),
        nn.Linear(128, 4),
    )


def normalized(x, p):
    a = np.arcsinh((x - p["center"]) / p["mad"])
    return ((a - p["mu"]) / p["sd"]).clip(-6, 6).astype("f4")


def select(model, name):
    return {k[len(name) + 1 :]: v for k, v in model.items() if k.startswith(name + ".")}


@torch.inference_mode()
def infer_nn(x, params):
    t = torch.from_numpy(normalized(x, params))
    model = build(t.shape[1]).eval()
    results = []
    for seed in SEEDS:
        model.load_state_dict(
            {k: torch.from_numpy(v) for k, v in select(params, str(seed)).items()}
        )
        results.append(torch.cat([model(x).softmax(1) for x in t.split(4096)]).numpy())
    return np.mean(results, axis=0)


def evaluate(p, x):
    """Walk all 96 trees together. Both child indices of a leaf point to itself."""
    x = np.asarray(x, dtype=np.float32)
    root = p["roots"]
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Need a finite matrix")
    chunks = []
    for i in range(0, len(x), 1024):
        block = x[i : i + 1024]
        rows = np.arange(len(block))[:, None]
        active = np.broadcast_to(root, (len(block), len(root)))
        for _ in range(80):
            go = block[rows, p["feat"][active]] > p["cut"][active]
            nxt = p["idx"][active, go.astype(int)]
            if np.array_equal(nxt, active):
                break
            active = nxt
        else:
            raise ValueError("Unterminated tree")
        chunks.append(p["prob"][active].mean(1, dtype=np.float64))
    return np.vstack(chunks)


def predict(x, params):
    features = design(x)
    net = infer_nn(features, select(params, "nn"))
    tree = evaluate(select(params, "tree"), features)
    avg = (net + tree) * 0.5
    if (
        avg.shape != (len(x), 4)
        or not np.isfinite(avg).all()
        or not np.allclose(avg.sum(1), 1, atol=0.00001)
    ):
        raise ValueError("Invalid posterior")
    return {"neural": net, "forest": tree, "pooled": avg}


SHA = "8cef6bd898581b6036d77f6ecbf17d3ffb8999a1b3b018e040026e3d8cfa58d6"
MAX_INPUT = 128 * 1024**2


def load_reader():
    data = ARCHIVE.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Genome-0 model checksum mismatch")
    return load(gzip.decompress(data))


def read_records(arrays, *, balanced=False):
    if not arrays or any(
        a.ndim < 2 or a.dtype.kind != "f" or not np.isfinite(a).all()
        for a in arrays.values()
    ):
        raise ValueError("Expected batched finite floating point tensors")
    n = len(next(iter(arrays.values())))
    if not 1 <= n <= 4096 or any(len(a) != n for a in arrays.values()):
        raise ValueError("Use 1 to 4096 aligned rows")
    dims = [shape for s in SHAPES for shape in (s, (s[0],))]
    if set(arrays) == {"stats"}:
        if balanced:
            raise ValueError("Balancing requires actual connected weights")
        x = arrays["stats"]
        if (
            x.shape != (n, 70)
            or (x[:, 1::7] < 0).any()
            or (np.diff(x.reshape(n, 10, 7)[:, :, 2:], axis=2) < 0).any()
        ):
            raise ValueError("Invalid summary rows")
    else:
        if set(arrays) == {"flat"}:
            if arrays["flat"].shape != (n, 10853):
                raise ValueError("Expected exactly 10853 CNN3 parameters")
            raw = np.split(
                arrays["flat"], np.cumsum([np.prod(s) for s in dims])[:-1], axis=1
            )
            parts = [v.reshape(n, *s) for v, s in zip(raw, dims, strict=True)]
        elif set(arrays) == set(map(str, range(10))):
            parts = [arrays[str(i)] for i in range(10)]
            if any(q.shape != (n, *s) for q, s in zip(parts, dims, strict=True)):
                raise ValueError(
                    "Incorrect CNN3 tensor layout or missing batch dimension"
                )
        else:
            raise ValueError("Provide flat, stats, or ten consecutive CNN3 tensors")
        if balanced:
            parts = balance(parts)
        x = np.hstack([seven(t) for t in parts])
    result = rounded(x)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite summary after rounding")
    return result


def infer(arrays, *, balanced=False, reader=None):
    """Return one row of uncalibrated scores per classifier, in CLASSES order."""
    x = read_records(arrays, balanced=balanced)
    with torch.random.fork_rng(devices=[]):
        return predict(x, load_reader() if reader is None else reader)["pooled"]


def describe(scores):
    items = []
    for v in scores:
        order = np.argsort(-v, kind="stable")
        items.append(
            {
                "activation": CLASSES[order[0]],
                "next_choice": CLASSES[order[1]],
                "top_score": float(v[order[0]]),
                "selected_at_0_8": bool(v[order[0]] >= 0.8),
                "margin": float(v[order[0]] - v[order[1]]),
                "scores": dict(zip(CLASSES, v.tolist(), strict=True)),
            }
        )
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input", type=Path, required=True, help="Batch saved in safetensors format"
    )
    p.add_argument(
        "--output", type=Path, help="New JSON file, otherwise print to the terminal"
    )
    p.add_argument(
        "--balanced",
        action="store_true",
        help="Experimental first-layer channel balancing",
    )
    args = p.parse_args()
    if args.input.suffix != ".safetensors" or args.input.stat().st_size > MAX_INPUT:
        p.error("Expected a .safetensors file no larger than 128 MiB")
    torch.set_num_threads(1)
    try:
        data = load(args.input.read_bytes())
        predictions = describe(infer(data, balanced=args.balanced))
    except (ValueError, SafetensorError) as exc:
        p.error(str(exc))
    report = {
        "model": "Genome-0",
        "sha256": SHA,
        "balanced": args.balanced,
        "results": predictions,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
