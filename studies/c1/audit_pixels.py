"""Independent CPU spot replay and global decoded-pixel check of every locked role."""

import hashlib, os, platform
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from methods import filehash, read_json, write_json, verified
import subjects as s, design as d, genome as g


def replay(root, out):
    s.setup()
    seen = {}
    duplicate = []
    totals = Counter()
    config = {
        k: {"archive": v}
        for k, v in read_json("runs/dev.json")["parts"][0]["cfg"]["banks"].items()
    }
    cfg = {"banks": {k: config[k]["archive"] for k in d.DOMAINS}}
    p = d.plan()
    for k in d.DOMAINS:
        path = root / "media" / (k + ".npz")
        src = read_json("inputs/" + k + ".json")
        assert filehash(path) == config[k]["archive"] == src["archive"]
        f = verified(path)
        x = f["x"]
        assert s.sha(x) == src["sha"] and list(x.shape) == src["shape"]
        for h, t in enumerate(src["order"]):
            for j in range(10):
                row = src["classes"][10 * h + j]
                assert (
                    row["task"] == t
                    and row["index"] == p["tasks"][t]["classes"][j]
                    and s.sha(x[h, j]) == row["sha256"]
                )
                for u, v in enumerate(x[h, j]):
                    split = (
                        "train"
                        if u < 384
                        else "validation"
                        if u < 424
                        else "assessment"
                    )
                    role = p["tasks"][t]["role"]
                    code = hashlib.sha256(
                        v.tobytes() * (3 if k == "draw" else 1)
                    ).digest()
                    name = (t, j, u, role, split)
                    if code in seen:
                        duplicate.append([name, seen[code]])
                    seen[code] = name
                    totals[role + "-" + split] += 1
        print(k, len(seen), len(duplicate), flush=True)
        del f, x
    assert sum(totals.values()) == 64 * 10 * 464
    write_json(
        out / "pixels.json",
        dict(totals=dict(totals), distinct=len(seen), duplicate=duplicate),
    )
    assert not duplicate
    # One pre-existing development quartet, first drawing start with dropout disabled, no outcome selection.
    q = next(
        z
        for z in s.assignment()["dev"]
        if z.startswith("draw") and p["quartets"][z]["grid"][1] == 0
    )
    rec = p["quartets"][q]
    tensors = s.bank(cfg, {rec["task"]}, root, "cpu")
    h = verified("outputs/dev.npz", read_json("runs/dev.json")["sha"])
    initchecks = []
    for tag in s.assignment()["dev"]:
        record = p["quartets"][tag]
        tensors0 = s.starts("cnn", "constant", [record], "cpu")
        a = np.flatnonzero(h["q"] == tag)[0]
        initchecks.append(
            dict(
                q=tag,
                kind=record["grid"][0],
                exact=bool(h["initial"][a] == s.fingerprints(tensors0)[0][0]),
                max_delta=abs(h["stats"][a, 0] - s.stats(tensors0)[0]).max(),
            )
        )
    write_json(out / "cpu-initialization.json", initchecks)
    logs = []
    for i in range(4):
        z = s.train([q], [rec], i, tensors, s.config("dev"))
        a = np.flatnonzero((h["q"] == q) & (h["a"] == i)).item()
        assert h["order15"][a] == z["order15"][0]
        np.testing.assert_allclose(
            z["stats"][0, 0], h["stats"][a, 0], atol=1e-6, rtol=1e-6
        )
        np.testing.assert_array_equal(
            s.stats(s.restore(torch.from_numpy(z["flat15"]))), z["stats"][:, -1]
        )
        y = g.predict(g.rounded(z["stats"][:, -1]), g.load_reader())["pooled"]
        logs.append(
            dict(
                q=q,
                activation=i,
                initial_cpu=z["initial"][0].decode(),
                initial_cloud=h["initial"][a].decode(),
                start_diff=np.max(abs(z["stats"][0, 0] - h["stats"][a, 0])),
                order=z["order15"][0].decode(),
                hits_cpu=z["hits"][0, -1],
                hits_cloud=h["hits"][a, -1],
                prediction_cpu=int(y.argmax(1)[0]),
                final_cpu=z["hash15"][0].decode(),
                final_cloud=h["hash15"][a].decode(),
            )
        )
        print(q, i, logs[-1]["hits_cpu"], flush=True)
    write_json(
        out / "cpu-smoke.json",
        dict(system=platform.platform(), torch=torch.__version__, rows=logs),
    )


if __name__ == "__main__":
    import sys

    replay(
        Path(os.environ["W"] if len(sys.argv) < 2 else sys.argv[1]), Path("analysis")
    )
