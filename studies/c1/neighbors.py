"""Secondary overlap checks on the vectors actually seen by the downstream readers."""

import json
from pathlib import Path
import numpy as np
import genome as g
import learn
from vote import targets


def nearest(x, y):
    x, y = x.astype("f8"), y.astype("f8")
    ss = (y * y).sum(axis=1)
    mins = []
    for i in range(0, len(x), 64):
        a = x[i : i + 64]
        d = a @ y.T
        d *= -2
        d += ss
        d += (a * a).sum(axis=1)[:, None]
        idx = d.argmin(1)
        mins.extend(np.sqrt(((a - y[idx]) ** 2).sum(1) / a.shape[1]))
    return dict(
        rows=len(x),
        reference=len(y),
        pairs=len(y) * len(x),
        dimension=x.shape[1],
        rms_quantiles=np.quantile(mins, [0, 0.01, 0.05, 0.5, 0.95, 1]).tolist(),
        zero=int(np.count_nonzero(np.array(mins) == 0)),
    )


def main():
    train, _ = learn.fit_data()
    full = np.vstack([targets("development"), targets("evaluation")])
    par = g.select(g.load_reader(), "nn")
    out = {}
    for kind, f, p in [("70", lambda a: a, learn.norm(train)), ("236", g.design, par)]:
        x = g.normalized(f(full), p)
        y = g.normalized(f(train), p)
        out[kind] = {
            "new_train": nearest(x, y),
            "evaluation_development": nearest(x[240:], x[:240]),
        }
    Path("analysis/summary-overlap.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
