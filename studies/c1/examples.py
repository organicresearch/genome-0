"""Typeset the exact recorded input arrays in one Quick Draw task using a binary raster payload."""

import os, json, hashlib, zlib, struct
from pathlib import Path
import numpy as np


def encode(a):
    # No colormap, interpolation or rescaling of the recorded intensities.
    def chunk(tag, p):
        return (
            struct.pack(">I", len(p)) + tag + p + struct.pack(">I", zlib.crc32(tag + p))
        )

    raw = b"".join(b"\0" + r.tobytes() for r in a)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def main():
    bank = Path(os.environ.get("W", "..")) / "media/draw.npz"
    dest = Path("../source/figures/examples")
    dest.mkdir(exist_ok=True, parents=True)
    src = json.loads(Path("inputs/draw.json").read_text())
    assert hashlib.sha256(bank.read_bytes()).hexdigest() == src["archive"]
    samples = np.load(bank)["x"][4]
    table = []
    for r, ix in enumerate([0, 384, 424]):
        for j, a in enumerate(samples):
            row = src["classes"][40 + j]
            assert row["task"] == "draw04"
            assert hashlib.sha256(a.tobytes()).hexdigest() == row["sha256"]
            payload = encode(a[ix, 0])
            name = f"q{r}{j}.png"
            (dest / name).write_bytes(payload)
            table.append(
                dict(
                    task="draw04",
                    name=name,
                    position=ix,
                    category=row["label"],
                    index=row["train"][ix],
                    sha256=hashlib.sha256(payload).hexdigest(),
                )
            )
    Path("analysis/example-locations.json").write_text(
        json.dumps(table, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
