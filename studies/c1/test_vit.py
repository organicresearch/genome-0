"""CPU reference for the attention branch. No source images, no remote execution."""

import torch, numpy as np
import tinyvit as v
from torch.nn import functional as F


def reference(p, x, a, extra):
    lin = lambda x, i: F.linear(x, p[2 * i], p[2 * i + 1])
    l = lambda x: F.layer_norm(x, (x.shape[-1],))
    patch = F.unfold(x, 8, stride=8).transpose(1, 2)
    z = lin(patch, 0) + v.POS
    for i in range(1, 17, 4):
        q, k, t = lin(l(z), i).chunk(3, -1)
        y = F.scaled_dot_product_attention(q, k, t)
        z = z + lin(y, i + 1)
        g = lin(l(z), i + 2)
        z = z + lin(
            [F.gelu, F.relu, torch.sigmoid, torch.tanh][a](l(g) if extra else g), i + 3
        )
    return lin(l(z).mean(1), 17)


def test():
    torch.manual_seed(42373)
    torch.set_num_threads(1)
    rows = v.plan()[:2]
    assert len({r["task"] for r in v.plan()}) == 25
    p = v.params(rows, "cpu")
    x = torch.randn(2, 9, 3, 32, 32)
    for a in range(4):
        for norm in (False, True):
            y = v.forward(v.patch(x), p, a, norm, v.POS)
            for i in [0, 1]:
                r = reference([t[i] for t in p], x[i], a, norm)
                torch.testing.assert_close(r, y[i], rtol=1.0e-4, atol=2.0e-5)
            grads = torch.autograd.grad(y[0].sum(), p)
            assert all(t[1].count_nonzero() == 0 for t in grads)
    assert len(p) == 36 and v.PARAMETERS == sum(x[0].numel() for x in p)
    seq = torch.tensor(v.orders(rows, 1), dtype=torch.long)
    u = v.patch(torch.randn(1, 3840, 3, 32, 32))
    outs = []
    for a, norm in [(0, False), (1, True)]:
        z, _ = v.train(
            rows,
            (u, u[:, :400], {rows[0]["task"]: 0, rows[1]["task"]: 0}),
            seq,
            a,
            norm,
            1,
        )
        assert z["stats"].shape == (2, 2, 252)
        assert (z["initial"] != z["hashes"]).all()
        outs.append(z)
    assert (outs[0]["initial"] == outs[1]["initial"]).all()
    assert (outs[0]["hashes"] != outs[1]["hashes"]).all()
    print(
        "OK",
        v.PARAMETERS,
        "parameters per subject. Patch, attention, gradient isolation and paired training passed.",
    )


if __name__ == "__main__":
    test()
