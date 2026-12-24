"""Raw-tensor controls. Float64 input conversion, no task or label arguments."""

import numpy as np


def arrays(x, dims):
    parts = np.split(x, np.cumsum([np.prod(s) for s in dims])[:-1], axis=1)
    return [
        y.reshape(len(x), *s).astype("f8") for y, s in zip(parts, dims, strict=True)
    ]


def eight(x):
    z = x.reshape(len(x), -1)
    m = z.mean(1)
    v = z.var(1)
    t = (z - m[:, None]) / np.sqrt(np.maximum(v, 1e-24))[:, None]
    skew = np.mean(t * t * t, 1)
    return np.column_stack(
        [m, v, skew, *np.percentile(z, [1, 25, 50, 75, 99], axis=1, method="linear")]
    )


def eil(p):
    """Static 80, with a separate 80 coordinates of adjacent-coefficient differences."""

    def flatten(z):
        return z.reshape(len(z), -1)

    return np.hstack(
        [eight(w) for w in p] + [eight(np.diff(flatten(w), axis=1)) for w in p]
    )


def paths(parts):
    """Per-channel squared path masses. Pooling geometry appears only as a fixed grouping.
    E[k] has shape (batch, output channel, input channel). Each edge is the sum
    of squared filter entries or grouped flattened coordinates. Add each bias as
    a unit-source edge. Backward recursion starts at one per output logit.
    """
    q = [np.asarray(w, dtype="f8") for w in parts]
    edges = []
    left = []
    right = []
    m = len(q[0])
    a = np.ones((m, q[0].shape[2]))
    for w, b in zip(q[::2], q[1::2], strict=True):
        t = w.reshape(m, w.shape[1], a.shape[1], -1)
        e = (t * t).sum(-1)
        edges.append(e)
        a = np.einsum("noi,ni->no", e, a) + b * b
        left.append(a)
    h = np.ones_like(a)
    for e in edges[::-1]:
        right.append(h)
        h = np.einsum("noi,no->ni", e, h)
    right.reverse()
    out = []
    for a, h, b in zip(left[:4], right[:4], q[1:8:2], strict=True):
        # Products and ratios are invariant to reciprocal positive rescaling of adjacent tensors.
        for v in (
            np.sqrt(a * h),
            b * np.sqrt(h),
            np.divide(b, np.sqrt(a), out=np.zeros_like(b), where=a > 0),
        ):
            out.append(eight(v))
    return np.hstack(out)


def extract(x, dims):
    z = arrays(x, dims)
    return np.hstack([eil(z), paths(z)])


def batches(x, dims):
    return np.vstack([extract(x[i : i + 256], dims) for i in range(0, len(x), 256)])
