"""Only retrieve pinned public data. Never unpickle in this process."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def collect(s, root, workers=5, chunk=32 << 20):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    assert s["url"].startswith("https://zenodo.org/records/")
    p = root / (s["kind"] + ".zip")
    size = s["size"]

    def segment(i):
        start = i * chunk
        end = min(size, start + chunk)
        f = root / (s["kind"] + "-%04d" % i)
        if f.exists() and f.stat().st_size == end - start:
            return f
        for t in range(4):
            if (root / "pause").exists():
                raise InterruptedError()
            q = f.with_suffix(".tmp")
            out = subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--proto",
                    "=https",
                    "--max-time",
                    "300",
                    "--range",
                    f"{start}-{end - 1}",
                    "--dump-header",
                    "-",
                    "-o",
                    str(q),
                    s["url"],
                ],
                capture_output=True,
            )
            if (
                not out.returncode
                and f"content-range: bytes {start}-{end - 1}/{size}"
                in out.stdout.decode("latin-1").lower()
                and q.stat().st_size == end - start
            ):
                q.replace(f)
                print("chunk", i, flush=True)
                return f
            print("retry", i, out.returncode, out.stderr[:90], flush=True)
            time.sleep(5 * 2**t)
        raise RuntimeError(i)

    if not p.exists():
        if shutil.disk_usage(root).free < 2 * size + 600_000_000:
            raise OSError("Insufficient free space")
        with ThreadPoolExecutor(workers) as ex:
            parts = list(ex.map(segment, range((size + chunk - 1) // chunk)))
        with p.with_suffix(".assembling").open("wb") as out:
            for f in parts:
                with f.open("rb") as src:
                    shutil.copyfileobj(src, out, 2**20)
                f.unlink()
        p.with_suffix(".assembling").rename(p)
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == s["sha256"]
    return p


if __name__ == "__main__":
    print(
        collect(
            json.loads(Path(__file__).with_name("sources.json").read_text())[sys.argv[1]],
            sys.argv[2],
        )
    )
