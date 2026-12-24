"""Article plots and tables are primitives of the numerical evidence, with no external renderer."""

from pathlib import Path
import csv, json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

D = Path("../source/data")
F = Path("../source/figures")


def read(name):
    with open("analysis/" + name + ".csv") as f:
        return list(csv.DictReader(f))


def info(name):
    return json.loads(Path("analysis/" + name + ".json").read_text())


def save(path, s):
    path.write_text(s.strip() + "\n")


def f(x, k=2):
    if x is None or x == "":
        return "---"
    t = Decimal(str(round(float(x), 10))).quantize(
        Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP
    )
    return format(t, "f").replace("-", "$-$")


def sg(x, k=2):
    return ("$+$" if float(x) > 0 else "") + f(x, k)


def iv(a, k=2):
    return "[" + f(a[0], k) + ", " + f(a[1], k) + "]"


def row(*args):
    return " & ".join(map(str, args)) + r"\\"


def table(name, lines):
    save(D / (name + ".tex"), "\n".join(lines))


def fig(name, caption, body, tag, pos="htbp"):
    save(
        F / (name + ".tex"),
        "\n".join(
            [
                r"\begin{figure}[" + pos + "]",
                r"\centering",
                body,
                r"\caption{" + caption + "}",
                r"\label{fig:" + tag + "}",
                r"\end{figure}",
            ]
        ),
    )


def node(x, y, what, options=""):
    return (
        r"\node["
        + options
        + "] at ("
        + str(round(x, 5))
        + ","
        + str(round(y, 5))
        + "){"
        + str(what)
        + "};"
    )


def line(x, y, u, v, style=""):
    return r"\draw[" + style + "] " + f"({x:.5f},{y:.5f})--({u:.5f},{v:.5f});"


C = ["gelu", "relu", "sigmoid", "tanh"]
CN = ["GELU", "ReLU", "Sigmoid", "Tanh"]
NT = ["cnn", "wide", "rcnn", "dense", "rdense"]
NL = ["CNN3", "Wide CNN", "Residual CNN", "Dense", "Residual dense"]
P = ["grid", "gridnorm", "plain", "center", "rms", "full"]
PN = ["Grid", "Grid + LN", "AdamW", "AdamW + center", "AdamW + RMS", "AdamW + LN"]


def headline():
    a = info("primary")
    b = {q["method"]: q for q in read("benchmarks-core")}
    t = []
    for k, label in [
        ("frozen-pooled", r"\textbf{Genome-0}"),
        ("frozen-forest", "Forest"),
        ("frozen-neural", "Neural mean"),
        ("236-boost", "Boosted trees"),
        ("236-mlp", "Plain MLP"),
        ("236-et", "Forest refit"),
        ("236-refit", "Genome-0 refit"),
    ]:
        if k == "236-boost":
            t.append(r"\midrule")
        r = b[k]
        t.append(
            row(
                label,
                f(r["mean"]),
                iv([r["lwr"], r["upr"]]),
                f(r["macro_f1"]),
                *[f(r[z], 1) for z in C],
            )
        )
    table("core", t)
    t = []
    q = info("quality")["primary"]
    for k, name in zip(C, CN):
        v = q["by_activation"][k]
        t.append(
            row(
                name,
                f(v["validation"], 1),
                v["constant"],
                v["useful"],
                str(v["correct"]) + "/240",
                str(v["useful_hits"]) + "/" + str(v["useful"]),
                str(v["weak_hits"]) + "/" + str(v["n"] - v["useful"]),
            )
        )
    table("quality", t)
    t = []
    for i, r in enumerate([*a["refits"]]):
        t.append(
            row(
                r["seed"],
                r["hits"],
                r["trees"],
                r["wins"],
                r["losses"],
                sg(r["delta"]),
                iv(r["interval"]),
            )
        )
    table("refits", t)
    t = []
    for r in a["secondary"]:
        p = r["holm"]
        t.append(
            row(
                dict(zip(["tiny", "draw", *C], ["Tiny ImageNet", "Quick, Draw!", *CN]))[
                    r["name"]
                ],
                r["n"],
                sg(r["mean"]),
                iv(r["interval"]),
                f(r["se"]),
                f(r["df"], 1),
                r"$<0.001$" if p < 0.001 else f(p, 3),
            )
        )
    table("secondary", t)
    t = []
    for i, (k, label) in enumerate(zip(P, PN)):
        v = next(
            r
            for r in read("policy-profiles")
            if r["stage"] == "transfer"
            and r["policy"] == k
            and r["domain"] == r["activation"] == "all"
        )
        z = {
            s["fit"]: s
            for s in read("policy-transfer")
            if s["features"] == "design" and s["test"] == k
        }
        if i == 2:
            t.append(r"\midrule")
        t.append(
            row(
                label,
                f(v["validation"], 2),
                v["usable"],
                f(v["recovery"], 1),
                *[f(z[b]["mean"], 1) for b in [k, "pooled", "except-" + k]],
            )
        )
    table("policy", t)
    t = []
    for i, (label, group, rule) in enumerate(
        [
            ("Original", "all", "oracle"),
            ("Uniform", "all", "uniform"),
            *[(name + " only", "all", k) for k, name in zip(C, CN)],
            (r"\textbf{Genome-0}", "all", "Genome-0"),
            ("Wrong label", "wrong", "Genome-0"),
            ("Useful", "useful", "Genome-0"),
            ("Useful, wrong", "useful_varied_wrong", "Genome-0"),
        ]
    ):
        x = next(
            r for r in read("behavior") if r["group"] == group and r["method"] == rule
        )
        if i == 7:
            t.append(r"\midrule")
        t.append(
            row(
                label,
                x["n"],
                f(x["agree"]),
                f(x["original"]),
                f(x["ground"]),
                f(x["abslogit"], 3),
            )
        )
    table("reconstruction", t)
    # Forest diagram of stratified primary differences.
    p = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]"]
    details = [("All tasks", a["estimand"]["estimate"], a["estimand"]["interval"])] + [
        (label, x["mean"], x["interval"])
        for label, x in zip(["Tiny ImageNet", "Quick, Draw!", *CN], a["secondary"])
    ]

    def sx(x):
        return 2.88 + (x + 17) * 0.168

    p += [
        node(0, 0.52, r"\textbf{Population}", "anchor=west"),
        node(6.72, 0.52, r"\textbf{Genome-0 minus forest (points)}"),
        node(14.35, 0.52, r"\textbf{Estimate [95\% interval]}", "anchor=east"),
    ]
    for v in [-15, -10, -5, 0, 5, 10, 15, 20, 25, 30]:
        x = sx(v)
        p.append(
            line(x, 0.2, x, -3.85, "black!32,densely dotted" if v else "black,thin")
        )
        p.append(node(x, -4.15, ("$" + str(v) + "$")))
    for i, (label, mean, span) in enumerate(details):
        y = -i * 0.55 - 0.2 * (i > 0) - 0.2 * (i > 2)
        if i in [1, 3]:
            p.append(line(0.06, y + 0.37, 14.28, y + 0.37, "black!30,thin"))
        col = "black" if i == 0 else ("redplot" if mean < 0 else "blueplot")
        p += [
            node(0, y, label, "anchor=west"),
            line(sx(span[0]), y, sx(span[1]), y, col + ",line width=1pt"),
            r"\fill["
            + col
            + "] ("
            + str(round(sx(mean), 5))
            + ","
            + str(round(y, 5))
            + r") circle (2.35pt);",
            node(14.35, y, sg(mean) + r"\quad " + iv(span), "anchor=east"),
        ]
        for v in span:
            p.append(line(sx(v), y - 0.066, sx(v), y + 0.066, col + ",line width=.8pt"))
    p.append(r"\end{tikzpicture}")
    fig(
        "effects",
        r"\textbf{The gain is uneven.} Estimates use identical test subjects for both methods. Lines are pointwise 95\% task bootstrap intervals. The first row is the planned aggregate. Rows below it split the same sample by domain and by true activation. Table~\ref{tab:secondary} gives multiplicity-adjusted tests.",
        "\n".join(p),
        "effects",
    )


def transfer():
    rows = read("transfer-profile")
    p = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]"]
    for i, a in enumerate(["fixed", "norm"]):
        x = 3.05 + i * 6
        p.extend(
            [
                node(
                    x + 2.05,
                    1.17,
                    [
                        r"\textbf{Training grid, 15 epochs}",
                        r"\textbf{AdamW + LN, 30 epochs}",
                    ][i],
                ),
                line(x - 0.57, 0.88, x + 4.65, 0.88, "thin"),
            ]
        )
        for j, label in enumerate(["Tiny", "Draw", "CIFAR", "Mean"]):
            p.append(node(x + 1.36 * j, 0.53, label))
        for u, (n, name) in enumerate(zip(NT, NL)):
            y = -0.66 * u
            if not i:
                p.append(node(-0.06, y, name, "anchor=west"))
            for j, dom in enumerate(["tiny", "draw", "cifar", "all"]):
                r = next(
                    r
                    for r in rows
                    if r["arch"] == n and r["policy"] == a and r["domain"] == dom
                )
                value = float(r["mean"])
                xc = x + 1.36 * j
                darkness = int(6 + min(1, max(0, (value - 20) / 70)) * 90)
                col = "blueplot" if value >= 25 else "redplot"
                p.append(
                    r"\fill["
                    + col
                    + "!"
                    + str(darkness)
                    + "] ("
                    + f"{xc - 0.65:.3f},{y - 0.30:.3f}) rectangle ++(1.30,.60);"
                )
                p.append(
                    node(
                        xc,
                        y,
                        f(value, int(j == 3)),
                        ("white" if darkness >= 57 else "black")
                        + (r",font=\bfseries\footnotesize" if j == 3 else ""),
                    )
                )
        for u, (n, name) in enumerate(zip(NT, NL)):
            vals = [
                next(
                    w
                    for w in rows
                    if w["domain"] == domain and w["policy"] == a and w["arch"] == n
                )
                for domain in ("tiny", "draw", "cifar", "all")
            ]
            if u == 0:
                p.append(
                    node(0, -3.50, r"\textit{Image accuracy}", "anchor=west")
                    if not i
                    else node(0, -3.50, "")
                )
                for j, label in enumerate(["Tiny", "Draw", "CIFAR", "Mean"]):
                    p.append(node(x + 1.36 * j, -3.50, label))
                p.append(line(x - 0.57, -3.82, x + 4.65, -3.82, "thin"))
            y = -4.13 - 0.49 * u
            if not i:
                p.append(node(-0.06, y, name, "anchor=west"))
            for j, v in enumerate(vals):
                p.append(
                    node(
                        x + 1.36 * j,
                        y,
                        f(v["validation"], 1),
                        r"font=\bfseries\footnotesize" if j == 3 else "",
                    )
                )
    p.append(node(0, 0.53, r"\textit{Recovery}", "anchor=west"))
    p.append(r"\end{tikzpicture}")
    fig(
        "transfer",
        r"\textbf{Recovery across architectures and sources (\%).} Each source column contains 100 networks per cell, comprising five tasks, five starts and four activations. The mean gives the three sources equal weight. Darker blue indicates higher recovery on a common scale. The lower rows give validation accuracy for the same networks. Chance is 25\% for activation recovery and 10\% for image classification. LN denotes layer normalization. Intervals appear in Appendix~\ref{app:extra}.",
        "\n".join(p),
        "transfer",
    )


def trajectory():
    rows = [r for r in read("timeline") if r["panel"] == "primary"]
    q = info("quality")["primary"]["by_activation"]
    p = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]"]
    for x, label in [
        (0, "A. Recovery over training"),
        (7.65, "B. Validation outcomes at epoch 15"),
    ]:
        p.append(node(x + 0.06, 4.60, r"\textbf{" + label + "}", "anchor=west"))
    for v in (0, 25, 50, 75, 100):
        y = 0.035 * v
        p.append(line(0.73, y, 6.75, y, "black!36,densely dotted"))
        p.append(node(0.64, y, str(v), "anchor=east"))
    for x in [0, 1, 5, 10, 15]:
        p.append(node(0.73 + x * 0.40, -0.34, str(x)))
    p.extend(
        [node(3.72, -0.82, "Epoch"), node(0.70, 3.92, r"Recovery (\%)", "anchor=west")]
    )
    for k, col, mark in zip(
        C,
        ["redplot", "blueplot", "black", "black!65"],
        ["solid", "solid", "dashed", "densely dotted"],
    ):
        sel = [r for r in rows if r["activation"] == k and int(r["epoch"]) <= 15]
        coords = [
            (0.73 + int(z["epoch"]) * 0.40, 0.035 * float(z["recovery"])) for z in sel
        ]
        for u, v in zip(coords, coords[1:]):
            p.append(line(*u, *v, col + "," + mark + ",line width=1pt"))
        for x, y in coords:
            p.append(
                r"\fill[" + col + "] (" + f"{x:.5f},{y:.5f}" + r") circle (1.5pt);"
            )
    for i, (k, cn, col, mark) in enumerate(
        zip(
            C,
            CN,
            ["redplot", "blueplot", "black", "black!65"],
            ["solid", "solid", "dashed", "densely dotted"],
        )
    ):
        z = q[k]
        n = z["n"]
        v = [z["useful"], n - z["useful"] - z["constant"], z["constant"]]
        x = 7.93
        y = 3.20 - 0.83 * i
        p.append(line(x - 0.10, y, x + 0.30, y, col + "," + mark + ",line width=1pt"))
        p.append(node(x + 0.30, y, cn, "anchor=west"))
        j = 9.68
        for count, c in zip(v, ["blueplot", "black!22", "black"]):
            length = 4.60 * count / 240
            p.append(
                r"\fill["
                + c
                + "] ("
                + f"{j:.4f},{y - 0.25:.3f}) rectangle ++({length:.4f},.50);"
            )
            if length > 0.40:
                p.append(
                    node(
                        j + length / 2,
                        y,
                        count,
                        ("white" if c != "black!22" else "black"),
                    )
                )
            j += length
    for x, label, col in [
        (7.93, "Useful", "blueplot"),
        (9.77, "Low accuracy", "black!22"),
        (12.35, "Constant", "black"),
    ]:
        p.append(r"\fill[" + col + "] (" + str(x) + ",-.27) rectangle ++(.28,.28);")
        p.append(node(x + 0.30, -0.13, label, "anchor=west"))
    p.extend([node(12.0, 3.92, "Subjects per class (240)"), r"\end{tikzpicture}"])
    fig(
        "trajectory",
        r"\textbf{Recovery precedes high image accuracy.} (A) Each line follows the same 240 networks. Line samples beside the class labels in B identify the curves. At epoch zero all four labels yield the same prediction within a start. The aggregate is exactly 25\%, although individual recalls differ. (B) Bars partition validation outcomes into useful, nonconstant below the accuracy threshold and constant. Table~\ref{tab:quality} reports exact counts.",
        "\n".join(p),
        "timeline",
    )


def reliability():
    p = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]"]
    c = info("calibration")
    for x, label in [
        (0, "A. Reliability by confidence bin"),
        (7.65, "B. Risk as coverage changes"),
    ]:
        p.append(node(x, 4.71, r"\textbf{" + label + "}", "anchor=west"))
        for v in range(0, 101, 25):
            y = 3.75 * v / 100
            p.append(line(x + 0.75, y, x + 6.45, y, "black!38,densely dotted"))
            p.append(node(x + 0.66, y, str(v), "anchor=east"))
            p.append(node(x + 0.75 + 5.7 * v / 100, -0.36, str(v)))
        p.append(
            node(
                x + 0.65,
                4.12,
                "Accuracy (\\%)" if not x else "Error among accepted (\\%)",
                "anchor=west",
            )
        )
        p.append(
            node(x + 3.6, -0.84, "Confidence (\\%)" if not x else "Coverage (\\%)")
        )
    p.append(line(0.75, 0, 6.45, 3.75, "black!60,dashed"))
    for d, col in [("uncalibrated", "black"), ("calibrated", "blueplot")]:
        coords = [
            (0.75 + 5.7 * r["mean_confidence"], 3.75 * r["accuracy"])
            for r in c[d]["bins"]
            if r["n"] >= 10
        ]
        for u, v in zip(coords, coords[1:]):
            p.append(line(*u, *v, col + ",line width=.8pt"))
        for x, y in coords:
            p.append(
                r"\fill[" + col + "] (" + f"{x:.5f},{y:.5f}" + r") circle (1.85pt);"
            )
    p.extend(
        [
            node(0.85, 3.5, "Original", "anchor=west"),
            node(0.85, 3.03, "Calibrated", "anchor=west,blueplot"),
        ]
    )
    rows = read("risk-coverage")

    def curve(name, left, bottom, width, height, col):
        def pt(r):
            return (
                left + float(r["coverage"]) * width / 100.0,
                bottom + float(r["risk"]) * height / 100.0,
            )

        subset = [
            r for r in rows if r["activation"] == name and int(r["accepted"]) >= 10
        ]
        coords = [pt(r) for r in subset]
        for u, v in zip(coords, coords[1:]):
            if u != v:
                p.append(line(*u, *v, col + ",line width=1.0pt"))
        x, y = pt(
            next(
                r
                for r in subset
                if abs(float(r["cut"]) - c["rule"]["chosen"]["cutoff"]) < 1e-9
            )
        )
        p.append(
            r"\filldraw[fill="
            + col
            + r",draw=white,line width=.4pt] ("
            + f"{x:.5f},{y:.5f}"
            + r") circle(2.8pt);"
        )

    for name, col in [("gelu", "redplot"), ("all", "blueplot")]:
        curve(name, 8.40, 0.0, 5.7, 3.75, col)
    p.extend(
        [
            line(10.62, 3.29, 11.1, 3.29, "redplot,line width=1pt"),
            node(11.14, 3.29, "GELU", "anchor=west"),
            line(12.52, 3.29, 13, 3.29, "blueplot,line width=1pt"),
            node(13.02, 3.29, "All", "anchor=west"),
            node(
                0.1,
                -1.55,
                r"\textbf{C. Error among accepted subjects by true activation (\%)}",
                "anchor=west",
            ),
        ]
    )
    for j, lab in enumerate(CN):
        x = 0.75 + 3.535 * j
        w = 2.82
        y = -4.43
        h = 1.76
        p.append(node(x + w / 2, y + h + 0.39, lab))
        for val in (0, 50, 100):
            py = y + h * val / 100.0
            p.append(line(x, py, x + w, py, "black!60,densely dotted"))
            if j == 0:
                p.append(node(x - 0.04, py, val, "anchor=east"))
            p.append(node(x + w * val / 100.0, y - 0.34, val))
        curve(lab.lower(), x, y, w, h, "redplot" if j == 0 else "blueplot")
    p.extend([node(7.43, -5.29, r"Coverage within class (\%)"), r"\end{tikzpicture}"])
    fig(
        "reliability",
        r"\textbf{Calibration and selective risk on the primary panel.} (A) The diagonal denotes exact calibration. Only bins with at least ten subjects are shown. (B) Aggregate risk and risk on GELU subjects as the cutoff varies. (C) Each curve uses the same thresholds and its own true class as the denominator for coverage. Dots mark the frozen cutoff. We omit points with fewer than ten accepted subjects.",
        "\n".join(p),
        "reliability",
    )


def main():
    headline()
    transfer()
    trajectory()
    reliability()


if __name__ == "__main__":
    main()
