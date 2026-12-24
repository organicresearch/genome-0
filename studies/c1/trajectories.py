"""Replay all predeclared times and controls. Labels are kept outside the row-wise reader."""

import csv, time, json
from pathlib import Path
import numpy as np
from design import plan, seed, CLASSES, UNKNOWN
from methods import write_json, csvout, truth, release, filehash
from custody import validated, write
from learn import resources
import genome as g


def build():
    resources(1)
    t = time.monotonic()
    cfg = plan()
    blocks = (
        ["dev", "base0", "base1", "base2", "base3", "zero", "random", "unknown"]
        + ["fixed-" + a for a in ("wide", "dense", "rdense", "rcnn")]
        + ["norm-" + a for a in ("cnn", "wide", "dense", "rdense", "rcnn")]
    )
    parts = []
    records = []
    shas = {}
    for name in blocks:
        block = validated(name)
        rawmeta = json.load(open("runs/" + name + ".json"))
        settings = rawmeta["settings"]
        arch = settings["arch"]
        policy = "norm" if settings["norm"] else "fixed"
        shas[name] = rawmeta["sha"]
        epoch = [0, 1, 5, 10, 15] + ([25, 30] if settings["epochs"] == 30 else [])
        for j, k in enumerate(epoch):
            for sub, tag in enumerate(block["q"]):
                r = cfg["quartets"][tag]
                task = r["task"]
                meta = cfg["tasks"][task]
                a = int(block["a"][sub])
                identity = (
                    name,
                    int(sub),
                    task,
                    meta["role"],
                    meta["domain"],
                    tag,
                    r["start"],
                    meta["matrix"],
                    arch,
                    policy,
                    settings["bias"],
                    a,
                    k,
                    k * 60,
                    *r["grid"],
                    int(block["hits"][sub, j]),
                    int(block["dominant"][sub, j]),
                    float(block["loss"][sub, j]),
                    block["initial"][sub].decode(),
                    block["order15"][sub].decode(),
                    block["masks15"][sub].decode(),
                    (block["hash" + str(k)][sub].decode() if k in (15, 30) else ""),
                )
                records.append(identity)
            parts.append((block["stats"][:, j], block["preact"][:, j]))
    names = "block row task role domain q start matrix arch policy bias a epoch step init drop sgd wd hits dominant loss initial schedule masks fp".split()
    fields = {
        k: np.array(v) for k, v in zip(names, zip(*records, strict=True), strict=True)
    }
    raw = np.vstack([s[0] for s in parts])
    sensors = np.vstack([s[1] for s in parts])
    n = len(raw)
    assert fields["epoch"].shape == (n,) and raw.shape == (n, 70)
    assert (fields["epoch"] == 15).sum() == 5000 and (
        fields["epoch"] == 30
    ).sum() == 1800
    # Only anonymous summary batches enter inference.
    order = np.random.default_rng(seed("temporal")).permutation(n)
    begin = time.monotonic()
    model = g.load_reader()
    records = g.rounded(raw[order])
    p = np.vstack(
        [g.predict(records[k : k + 1024], model)["pooled"] for k in range(0, n, 1024)]
    )[np.argsort(order)]
    latency = time.monotonic() - begin
    assert np.isfinite(p).all()
    y = fields["a"]
    for name in blocks:
        start = (fields["block"] == name) & (fields["epoch"] == 0)
        if name != "unknown":
            assert sum(p[start].argmax(1) == y[start]) * 4 == sum(start), name
    # Verify fresh replay of every blinded case and all matched manipulations.
    for role in ("development", "evaluation"):
        m = truth(role)
        pub = release(role)["pooled"]
        group = {key: i for i, key in enumerate(zip(m["q"], m["a"]))}
        native = np.isin(
            fields["block"], ["dev"] if role == "development" else blocks[1:5]
        ) & (fields["epoch"] == 15)
        ix = np.array([group[key] for key in zip(fields["q"][native], y[native])])
        assert len(set(ix)) == len(m["q"])
        np.testing.assert_allclose(p[native], pub[ix], atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(p[native].argmax(1), pub[ix].argmax(1))
    base = (fields["block"] == "base0") & (fields["epoch"] == 15)
    for name in blocks[5:]:
        selected = (fields["block"] == name) & (fields["epoch"] == 15)

        def ordered(mask, key):
            loc = np.flatnonzero(mask)
            return fields[key][loc[np.lexsort((y[loc] % 4, fields["q"][loc]))]]

        for key in (
            ["q", "schedule"]
            + (["masks"] if name in ["zero", "random", "unknown"] else [])
            + (
                ["initial"]
                if name in ["unknown", "fixed-rcnn", "norm-rcnn", "norm-cnn"]
                else []
            )
        ):
            np.testing.assert_array_equal(ordered(base, key), ordered(selected, key))
    for net in ("dense", "rdense", "wide", "rcnn"):
        q = [
            (fields["block"] == k + "-" + net) & (fields["epoch"] == 15)
            for k in ("fixed", "norm")
        ]
        np.testing.assert_equal(ordered(q[0], "initial"), ordered(q[1], "initial"))
    out = Path("stats/trajectory.npz")
    h = write(out, **fields, raw=raw, probe=sensors, p=p)
    lock = Path("locks/trajectory.json")
    if not lock.exists():
        write_json(
            lock,
            dict(
                n=n,
                sha=h,
                blocks=shas,
                subjects=int((fields["epoch"] == 15).sum()),
                seconds=time.monotonic() - t,
                inference_s=latency,
            ),
        )
    assert json.load(lock.open())["sha"] == h
    unique = fields["epoch"] == 15

    def lines():
        for i in np.flatnonzero(unique):
            d = {k: fields[k][i] for k in names}
            q = cfg["quartets"][d["q"]]
            d.update(
                weight_seed=q["weight"],
                bias_seed=q["bias"],
                order_seed=q["schedule"],
                activation=(CLASSES + UNKNOWN)[y[i]],
            )
            for k in ["epoch", "step", "hits", "dominant", "loss"]:
                del d[k]
            d["epoch15_hash"] = d.pop("fp")
            d["grid_sgd"] = d.pop("sgd")
            d["grid_decay"] = d.pop("wd")
            d["grid_drop"] = d.pop("drop")
            yield d

    csvout("analysis/subject-manifest.csv", list(lines()))
    print(len(raw), h, latency)


if __name__ == "__main__":
    build()
