"""Download public source records for N2. Refuse changed inputs. No account needed."""

import argparse, hashlib, json, subprocess, time
from pathlib import Path

FOOD = json.loads(Path(__file__).with_name("food.json").read_bytes())


def digest(p, name="sha256"):
    with p.open("rb") as f:
        return hashlib.file_digest(f, name).hexdigest()


def fetch(path, url, size, checksum, algorithm="sha256"):
    for n in range(5):
        if path.exists() and path.stat().st_size >= size:
            break
        print("fetch", path.name, "pass", n + 1, flush=True)
        cmd = [
            "curl",
            "--proto",
            "=https",
            "-fsSL",
            "--connect-timeout",
            "30",
            "--max-time",
            "1200",
            "-C",
            "-",
            "-o",
            str(path),
            url,
        ]
        z = subprocess.run(cmd)
        if z.returncode == 0:
            break
        if z.returncode == 33:
            raise RuntimeError(
                f"Resume unsupported for {path.name}. Remove the partial download and retry."
            )
        time.sleep(3)
    if path.stat().st_size != size or digest(path, algorithm) != checksum:
        raise ValueError("Size or digest differs for " + str(path))
    return path


def food(root, i):
    spec = FOOD["train"][i]
    return fetch(
        root / Path(spec["file"]).name,
        f"https://huggingface.co/datasets/{FOOD['repository']}/resolve/{FOOD['commit']}/{spec['file']}",
        spec["size"],
        spec["sha256"],
    )


def hasy(root):
    return fetch(
        root / "HASYv2.tar.bz2",
        "https://zenodo.org/records/259444/files/HASYv2.tar.bz2",
        34597561,
        "fddf23f36e24b5236f6b3a0880c778e3",
        "md5",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+")
    a = p.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    for k in a.parts:
        f = hasy(a.root) if k == "hasy" else food(a.root, int(k))
        print(f.name, digest(f), flush=True)
