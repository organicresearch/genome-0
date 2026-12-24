"""Acquire a bounded, pinned prefix of Google's public bitmap shards."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
import hashlib, io, json, os, time, numpy as np

URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
ROOT = Path(os.environ.get("W", "cache")) / "quick"
N = 1024


def digest(b):
    return hashlib.sha256(b).hexdigest()


def one(pair):
    i, name = pair
    path = ROOT / f"{i:03d}.bin"
    addr = URL + quote(name, safe="") + ".npy"
    size = N * 784 + 80
    for attempt in range(4):
        try:
            if not path.exists():
                with urlopen(
                    Request(addr, headers={"Range": f"bytes=0-{size - 1}"}), timeout=40
                ) as r:
                    assert r.status == 206 and r.headers["Content-Range"].startswith(
                        f"bytes 0-{size - 1}/"
                    ), r.status
                    b = r.read(size + 1)
                    assert len(b) == size
                    path.with_suffix(".meta").write_text(
                        json.dumps(
                            dict(
                                etag=r.headers["ETag"],
                                generation=r.headers["x-goog-generation"],
                                size=r.headers["Content-Range"],
                            )
                        )
                    )
                    path.write_bytes(b)
            b = path.read_bytes()
            f = io.BytesIO(b)
            assert np.lib.format.read_magic(f) == (1, 0)
            shape, fort, dtype = np.lib.format.read_array_header_1_0(f)
            assert (
                shape[0] >= N
                and shape[1:] == (784,)
                and not fort
                and dtype == np.dtype("u1")
                and len(b) - f.tell() == N * 784
            )
            return dict(
                i=i,
                category=name,
                sha256=digest(b),
                **json.loads(path.with_suffix(".meta").read_text()),
            )
        except Exception as e:
            print(i, attempt, str(e)[:90], flush=True)
            time.sleep(1 + attempt)
    return None


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    categories = Path("inputs/categories.txt").read_bytes()
    assert (
        digest(categories)
        == "6326fde883ce71b53153bdf50b3671dc6652c8c14e67c7d07d23c1af6d103f4b"
    )
    names = categories.decode().splitlines()
    assert len(set(names)) == 345
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, enumerate(names)))
    assert all(rows)
    dst = Path("inputs/shards.json")
    if dst.exists():
        assert json.loads(dst.read_text()) == rows
    else:
        dst.write_text(json.dumps(rows, indent=1))
    print("Verified", len(rows), "public shard prefixes")
