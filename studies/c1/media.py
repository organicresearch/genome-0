"""Build ordered image banks. Only used by the subject custodian."""

import hashlib, io, json, tarfile, zipfile, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
from design import plan, seed, NTRAIN, NVAL, NTEST, DOMAINS

TINY = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
CIFAR = "https://cave.cs.toronto.edu/kriz/cifar-100-binary.tar.gz"


def sha(b):
    return hashlib.sha256(
        np.ascontiguousarray(b) if isinstance(b, np.ndarray) else b
    ).hexdigest()


def filehash(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tiny(p):
    assert p.stat().st_size == 248100043
    z = zipfile.ZipFile(p)

    def lines(x):
        return z.read("tiny-imagenet-200/" + x).decode().splitlines()

    names = sorted(lines("wnids.txt"))
    assert len(set(names)) == len(names) == 200
    ann = {k: [] for k in names}
    for row in lines("val/val_annotations.txt"):
        f, k = row.split("\t")[:2]
        ann[k].append(f)

    def it(i, part):
        k = names[i]
        if part == "assess":
            files = ["val/images/" + f for f in sorted(ann[k])]
            assert len(files) == 50
        else:
            files = [f"train/{k}/images/{k}_{j}.JPEG" for j in range(500)]
        for j in np.random.default_rng(seed("images", "tiny", i, part)).permutation(
            len(files)
        ):
            f = files[j]
            info = z.getinfo("tiny-imagenet-200/" + f)
            assert info.file_size < 1000000
            with Image.open(io.BytesIO(z.read(info))) as im:
                assert im.size == (64, 64)
                yield (
                    int(j),
                    np.asarray(
                        im.convert("RGB").resize((32, 32), Image.Resampling.BOX)
                    ).transpose(2, 0, 1),
                )

    return (
        it,
        names,
        dict(
            url=TINY,
            sha256=filehash(p),
            train="integer suffix",
            assess="lexical validation filename index per class",
        ),
    )


def cifar(p):
    assert (
        filehash(p)
        == "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec"
    )
    with tarfile.open(p, "r:gz") as f:
        arrays = {}
        for part, split, n in [("train", "train", 50000), ("assess", "test", 10000)]:
            info = f.getmember(f"cifar-100-binary/{split}.bin")
            assert info.isfile() and info.size == n * 3074
            arrays[part] = np.frombuffer(f.extractfile(info).read(), np.uint8).reshape(
                n, -1
            )
        names = (
            f.extractfile("cifar-100-binary/fine_label_names.txt")
            .read()
            .decode()
            .splitlines()
        )
    assert len(set(names)) == len(names) == 100

    def it(i, part):
        a = arrays[part]
        for j in np.random.default_rng(seed("images", "cifar", i, part)).permutation(
            np.where(a[:, 1] == i)[0]
        ):
            yield int(j), a[j, 2:].reshape(3, 32, 32)

    return (
        it,
        names,
        dict(url=CIFAR, sha256=filehash(p), indices="global original split row"),
    )


def draw(p):
    meta = json.loads((p.parent / "inputs/shards.json").read_text())
    names = [r["category"] for r in meta]

    def it(i, part):
        b = (p / f"{i:03d}.bin").read_bytes()
        assert sha(b) == meta[i]["sha256"]
        x = np.frombuffer(b, np.uint8, offset=80).reshape(1024, 28, 28)
        for j in np.random.default_rng(seed("images", "draw", i, part)).permutation(
            len(x)
        ):
            yield int(j), np.broadcast_to(np.pad(x[j], 2), (3, 32, 32))

    return (
        it,
        names,
        dict(
            shards=filehash(p.parent / "inputs/shards.json"),
            indices="zero based bitmap index",
            url="https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/",
        ),
    )


def build(dom, p, out):
    it, names, source = globals()[dom](p)
    out.mkdir(exist_ok=True, parents=True)
    order = [(k, v) for k, v in plan()["tasks"].items() if v["domain"] == dom]
    seen = set()
    data = np.empty(
        (len(order), 10, NTRAIN + NVAL + NTEST, 1 if dom == "draw" else 3, 32, 32),
        np.uint8,
    )
    rows = []
    skipped = []
    for h, (task, item) in enumerate(order):
        for j, i in enumerate(item["classes"]):
            row = dict(task=task, index=i, label=names[i])
            pos = 0
            for part, n in (
                [("train", NTRAIN + NVAL + NTEST)]
                if dom == "draw"
                else [("train", NTRAIN + NVAL), ("assess", NTEST)]
            ):
                ids = []
                for idx, a in it(i, part):
                    code = sha(a)
                    if code in seen:
                        skipped.append([i, part, idx, code])
                        continue
                    seen.add(code)
                    data[h, j, pos] = a[: data.shape[3]]
                    ids.append(idx)
                    pos += 1
                    if len(ids) == n:
                        break
                assert len(ids) == n, (dom, i, len(ids), n)
                row[part] = ids
            row["sha256"] = sha(data[h, j])
            rows.append(row)
        if h % 5 == 0:
            print(dom, h, len(seen), len(skipped), flush=True)
    assert len(seen) == np.prod(data.shape[:3])
    path = out / (dom + ".npz")
    np.savez_compressed(path, x=data, hashes=np.array(sorted(seen), dtype="S64"))
    note = dict(
        source=source,
        classes=rows,
        order=[k for k, t in order],
        shape=data.shape,
        excluded=skipped,
        count=len(seen),
        sha=sha(data),
        archive=filehash(path),
    )
    (out / (dom + ".json")).write_text(json.dumps(note, separators=(",", ":")))
    return dict(
        domain=dom,
        unique=len(seen),
        duplicates=len(skipped),
        images=sha(data),
        source=source,
        manifest=filehash(out / (dom + ".json")),
        archive=note["archive"],
        bytes=path.stat().st_size,
    )


if __name__ == "__main__":
    import shutil

    root = Path(os.environ.get("W", "cache"))
    (root / "inputs").mkdir(exist_ok=True)
    shutil.copyfile("inputs/shards.json", root / "inputs/shards.json")
    for dom in sys.argv[1:]:
        print(
            build(
                dom,
                root / {"tiny": "tiny.zip", "draw": "quick", "cifar": "cifar100"}[dom],
                root / "media",
            )
        )
