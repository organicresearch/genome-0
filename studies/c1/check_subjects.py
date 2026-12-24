import numpy as np, torch
from torch.nn import functional as F
import subjects as s, design as d


def test():
    s.setup()
    torch.manual_seed(1559)
    design = d.plan()
    qs = s.assignment()["dev"]
    rows = [design["quartets"][q] for q in qs if not design["quartets"][q]["grid"][2]][
        :3
    ]
    x = torch.randn(3, 5, 3, 32, 32)
    for arch in d.NETS:
        p = s.starts(arch, "constant", rows, "cpu")
        for v, w in zip(p, s.restore(s.vector(p), arch)):
            torch.testing.assert_close(v, w)
        if arch == "rcnn":
            base = s.starts("cnn", "constant", rows, "cpu")
            torch.testing.assert_close(s.vector(base), s.vector(p))
        for a in range(8):
            for norm in (False, True):
                z = s.forward(p, x, a, arch, norm)
                for i in range(3):
                    solo = s.forward(
                        [w[i : i + 1] for w in p], x[i : i + 1], a, arch, norm
                    )
                    torch.testing.assert_close(z[i], solo[0], rtol=1.0e-4, atol=5.0e-6)
                    if not norm and arch == "cnn" and a < 4:
                        single = x[i]
                        for j in (0, 2, 4):
                            single = s.ACT[a](
                                F.max_pool2d(F.conv2d(single, p[j][i], p[j + 1][i]), 2)
                            )
                        feat = s.ACT[a](F.linear(single.flatten(1), p[6][i], p[7][i]))
                        ref = F.linear(feat, p[8][i], p[9][i])
                        torch.testing.assert_close(z[i], ref, rtol=0.0001, atol=5.0e-6)
        y = s.forward(p, x, 0, arch)
        grad = torch.autograd.grad(y[0].sum(), p)
        assert all(torch.count_nonzero(u[1:]) == 0 for u in grad)
        print(arch, s.vector(p).shape[1], flush=True)
    from genome import seven

    for b in ("constant", "random", "zero"):
        params = s.starts("cnn", b, rows, "cpu")
        np.testing.assert_array_equal(
            np.hstack([seven(t.detach().numpy()) for t in params]), s.stats(params)
        )
    print("All grouped forward, gradient isolation and statistic checks passed")


if __name__ == "__main__":
    test()
