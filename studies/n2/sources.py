"""Produce private image caches, then a deterministic G0-N2 bank and audit manifest.
All raw images and writer identifiers stay outside the release. Use only for research,
subject to each source's terms. The local path argument is a dedicated scratch folder.
"""

import argparse, csv, hashlib, io, json, tarfile
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from acquire import food, hasy, digest
from design import seed


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def packets(p, key):
    with np.load(p, allow_pickle=False) as z:
        return z[key]


def old(root, previous, study):
    # Reconstruct the original decoded-image comparison set. Use CHW byte order.
    seen = set()
    for k in ("tiny", "draw", "cifar"):
        f = previous / (k + ".npz")
        m = json.loads((study / "inputs" / (k + ".json")).read_bytes())
        x = packets(f, "x")
        assert sha(x) == m["sha"] and list(x.shape) == m["shape"]
        for v in x.reshape(-1, *x.shape[-3:]):
            seen.add(hashlib.sha256(v.tobytes() * (3 if k == "draw" else 1)).digest())
    assert len(seen) == 296960
    (root / "c1-fingerprints.bin").write_bytes(b"".join(sorted(seen)))
    print("C1 exact RGB", len(seen), digest(root / "c1-fingerprints.bin"), flush=True)


def symbols(root):
    f = hasy(root)
    assert (
        digest(f) == "7c3ffe709e8c2b83f6ab7d8afc79f7b5f46421657981b1752d22a0ed0052aa2d"
    )
    rows = {}
    pics = {}
    with tarfile.open(f, mode="r|bz2") as archive:
        for m in archive:
            if not m.isfile():
                continue
            if m.name == "hasy-data-labels.csv":
                for r in csv.DictReader(
                    io.StringIO(archive.extractfile(m).read().decode("utf-8-sig"))
                ):
                    assert r["path"] not in rows
                    rows[r["path"]] = int(r["symbol_id"])
            elif m.name.startswith("hasy-data/") and m.name.endswith(".png"):
                assert m.name not in pics and m.size < 100000
                with Image.open(io.BytesIO(archive.extractfile(m).read())) as im:
                    assert im.size == (32, 32)
                    pics[m.name] = np.asarray(im.convert("L"))[None].copy()
    assert (
        len(set(rows.values())) == 369
        and len(rows) == 168233
        and not set(rows) - set(pics)
    )
    keys = sorted(rows)
    pics_a = np.stack([pics[k] for k in keys])
    ids = np.array([int(k.rsplit("-", 1)[1][:-4]) for k in keys], dtype="i4")
    labels = np.array([rows[k] for k in keys], dtype="i4")
    assert len(ids) == len(set(ids))
    print(
        "HASY labelled",
        len(labels),
        "PNG",
        len(pics),
        "classes",
        len(set(labels)),
        flush=True,
    )
    np.savez_compressed(root / "hasy.npz", x=pics_a, y=labels, idx=ids)


def dish(root, i, remove):
    import pyarrow.parquet as pq

    f = food(root, i)
    pics, labels = [], []
    for batch in pq.ParquetFile(f).iter_batches(
        batch_size=64, columns=["image", "label"]
    ):
        for r in batch.to_pylist():
            b = r["image"]["bytes"]
            with Image.open(io.BytesIO(b)) as im:
                assert 1 <= im.width <= 4096 and 1 <= im.height <= 4096
                v = np.asarray(im.convert("RGB").resize((32, 32), Image.Resampling.BOX))
                pics.append(v.transpose(2, 0, 1).copy())
            labels.append(int(r["label"]))
    y = np.array(labels, dtype="i4")
    assert len(y) > 9000 and y.min() >= 0 and y.max() < 101
    target = root / f"food{i}.npz"
    x = np.stack(pics)
    np.savez_compressed(
        target, x=x, y=y, idx=np.arange(len(y), dtype="i4") + i * 100000
    )
    assert sha(packets(target, "x")) == sha(x)
    print("food", i, len(y), len(set(y)), sha(x), flush=True)
    if remove:
        f.unlink()


def choose(root):
    prev = (root / "c1-fingerprints.bin").read_bytes()
    prior = {prev[i : i + 32] for i in range(0, len(prev), 32)}
    assert len(prior) == 296960
    seen = set(prior)
    out, ids, report = [], [], dict()
    for domain, parts in [("food", [f"food{i}" for i in range(8)]), ("hasy", ["hasy"])]:
        records = {}
        reasons = Counter()
        hist = Counter()
        for part in parts:
            with np.load(root / (part + ".npz"), allow_pickle=False) as z:
                x, y, ix = z["x"], z["y"], z["idx"]
            for v, c, idx in zip(x, y, ix, strict=True):
                c = int(c)
                hist[c] += 1
                if v.shape[0] == 1:
                    v = np.repeat(v, 3, 0)
                code = hashlib.sha256(v.tobytes()).digest()
                if code in seen:
                    reasons["previous" if code in prior else "repeated"] += 1
                    continue
                seen.add(code)
                records.setdefault(c, []).append((int(idx), v.copy()))
            del x, y, ix
        if domain == "food":
            assert len(hist) == 101 and set(hist.values()) == {750}
        else:
            assert len(hist) == 369 and sum(hist.values()) == 168233
        eligible = sorted(c for c, v in records.items() if len(v) >= 424)
        assert len(eligible) >= 100, (domain, len(eligible))
        perm = np.random.default_rng(seed("N2", "partition", domain)).permutation(
            eligible
        )[:100]
        report[domain] = dict(
            n=sum(hist.values()), eligible=len(eligible), excluded=dict(reasons)
        )
        for i, group in enumerate(perm.reshape(10, 10)):
            task = f"{domain}{i:02}"
            group_pics = []
            for j, c in enumerate(group):
                c = int(c)
                a = sorted(records[c], key=lambda s: s[0])
                order = np.random.default_rng(
                    seed("N2", "shuffle", domain, c)
                ).permutation(len(a))[:424]
                v = np.stack([a[n][1] for n in order])
                ids.append(
                    dict(
                        task=task,
                        position=j,
                        category=c,
                        available=len(a),
                        pixels=sha(v),
                        indices=[a[n][0] for n in order],
                    )
                )
                group_pics.append(v)
            out.append(np.stack(group_pics))
        del records
    bank = np.stack(out)
    assert bank.shape == (20, 10, 424, 3, 32, 32) and bank.dtype == np.uint8
    assert len({sha(v) for v in bank.reshape(-1, 3, 32, 32)}) == 84800
    np.savez_compressed(root / "bank.npz", x=bank)
    summary = dict(
        bank=sha(bank),
        prior=digest(root / "c1-fingerprints.bin"),
        inputs=report,
        groups=[{k: v for k, v in r.items() if k != "indices"} for r in ids],
        membership=hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest(),
    )
    (root / "members-private.json").write_text(json.dumps(ids))
    (root / "tasks.json").write_text(
        json.dumps(summary, sort_keys=True, indent=1) + "\n"
    )
    print(report, sha(bank), summary["membership"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("steps", nargs="+", help="prior hasy 0 1 2 3 4 5 6 7 choose")
    p.add_argument(
        "--previous", type=Path, help="directory of three reconstructed C1 image banks"
    )
    p.add_argument("--study", type=Path, help="G0-C1 root containing inputs/")
    p.add_argument(
        "--remove-parquet",
        action="store_true",
        help="delete verified temporary parquet files after caching pixels",
    )
    a = p.parse_args()
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    a.root.mkdir(exist_ok=True, parents=True)
    for step in a.steps:
        if step == "prior":
            old(a.root, a.previous, a.study)
        elif step == "hasy":
            symbols(a.root)
        elif step == "choose":
            choose(a.root)
        else:
            dish(a.root, int(step), a.remove_parquet)
