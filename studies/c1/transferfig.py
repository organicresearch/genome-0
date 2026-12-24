"""Extra kernel results and exploratory G0-T tables. Reads stored class predictions and estimates."""

from appendtab import put, read
from paperfig import line, node, fig, f
from pathlib import Path
import csv


def tables():
    rows = []
    for r in read("kernel-sensitivity"):
        if r["n"] == "121240" and r["d"] == "70":
            rows.append(r"\midrule")
        rows.append(
            [
                format(int(r["n"]), ","),
                r["d"],
                r["hits"],
                f(r["mean"]),
                "[" + f(r["lwr"]) + ", " + f(r["upr"]) + "]",
                f(r["macro_f1"]),
                *[f(r[c], 1) for c in ("gelu", "relu", "sigmoid", "tanh")],
            ]
        )
    put("kernel", rows)
    vit = {r["reader"]: r for r in read("vit-comparison")}
    names = {
        "frozen": "Original reader",
        "mapped": "Incoming + readout",
        "expanded": "Expanded",
        "all": "All projections",
        "validation": "Validation only",
        "shuffled": "Permuted labels",
    }
    rows = []
    for k, d in zip(names, [70, 70, 236, 252, 3, 236]):
        cells = []
        for suffix in [""] if k == "frozen" else ["-same", "-opposite"]:
            rec = vit[k + suffix]
            for key in ["arm0", "arm1"]:
                cells += [
                    f(rec[key], 1),
                    "[" + f(rec[key + "_lo"], 1) + ", " + f(rec[key + "_hi"], 1) + "]",
                ]
        if k == "frozen":
            cells += ["---"] * 4
        rows.append([names[k], d, *cells])
    put("vit", rows)
    vals = read("vit-roles")
    labels = dict(
        qkv="Queries, keys, values",
        output="Attention output",
        incoming="Feed-forward input",
        outgoing="Feed-forward output",
        classifier="Image classifier",
    )
    rows = []
    for k, title in labels.items():
        for dim in ["14"] if k == "classifier" else ["56", "70"]:
            if dim == "56" and k != "qkv":
                rows.append(r"\addlinespace[2pt]")
            vv = [r for r in vals if r["view"] == k and r["d"] == dim]
            assert len(vv) == 2
            cells = []
            for v in vv:
                cells.extend(
                    [
                        f(v["accuracy"], 1),
                        f(v["sd"], 1),
                        "[" + f(v["lo"], 1) + ", " + f(v["hi"], 1) + "]",
                    ]
                )
            rows.append([title if dim != "70" else r"\quad + classifier", dim, *cells])
    put("roles", rows)


def plot():
    rows = {(v["view"], v["arm"]): v for v in read("vit-roles") if v["d"] == "56"}
    labels = [
        ("qkv", "Queries, keys, values"),
        ("output", "Attention output"),
        ("incoming", "Feed-forward input"),
        ("outgoing", "Feed-forward output"),
    ]
    rows_x = lambda p: 4.46 + (float(p) - 40) * 0.116
    c = [
        r"\begin{tikzpicture}[x=.94cm,y=.94cm,font=\footnotesize,inner sep=1.2pt]",
        node(0, 3.82, r"\textbf{Projection type}", "anchor=west"),
        node(7.84, 3.82, r"\textbf{Activation recovery (\%)}"),
        node(12.5, 3.82, r"\textbf{Base}"),
        node(14.1, 3.82, r"\textbf{Extra LN}"),
    ]
    for p in range(40, 101, 10):
        x = rows_x(p)
        c.extend([line(x, 0.29, x, 3.5, "densely dotted,black!50"), node(x, 0, str(p))])
    for i, (k, label) in enumerate(labels):
        y = 3.15 - 0.81 * i
        c.append(node(0, y, label, "anchor=west"))
        for arm, offset, col, right in [
            ("0", 0.12, "black", 12.50),
            ("1", -0.12, "blueplot", 14.10),
        ]:
            r = rows[k, arm]
            v = y + offset
            left, mid, up = [rows_x(r[j]) for j in ("lo", "accuracy", "hi")]
            c.extend(
                [
                    line(left, v, up, v, col + ",line width=.75pt"),
                    line(left, v - 0.055, left, v + 0.055, col),
                    line(up, v - 0.055, up, v + 0.055, col),
                    r"\filldraw[draw="
                    + col
                    + r",fill="
                    + ("white" if arm == "0" else col)
                    + "] ("
                    + f"{mid:.5f},{v:.5f}"
                    + r") circle(1.9pt);",
                    node(right, y, f(r["accuracy"], 1), col),
                ]
            )
    c.append(r"\end{tikzpicture}")
    fig(
        "projections",
        r"\textbf{Activation signatures across a vision transformer.} Each forest reads one weight and bias pair from each of four blocks, for 56 statistics. The top two rows concern attention. The last two concern the projections into and out of the hidden activation. Open circles denote the base transformer, filled circles the additional layer normalization before the activation. Lines show 95\% intervals over held-out tasks. Each condition has 200 test subjects. All fits here use the corresponding transformer training condition.",
        "\n".join(c),
        "projections",
    )


if __name__ == "__main__":
    tables()
    plot()
