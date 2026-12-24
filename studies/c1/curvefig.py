"""One paired contrast plot and a curve over linked training groups."""

from appendtab import read
from pathlib import Path
import numpy as np
import json


def main():
    small, large = [
        {(p["first"], p["second"]): p for p in read("contrasts-" + n)}
        for n in ("19850", "121240")
    ]
    tab = {r["method"]: r for r in read("benchmarks-121240")}
    lines = [
        r"""\begin{figure}[htbp]
\centering
\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]
\node[anchor=west] at (0,4.72) {\textbf{A.\quad Paired MLP differences}};
\node[anchor=west] at (8.65,4.72) {\textbf{B.\quad Forest learning curves}};"""
    ]
    emit = lines.append

    def pt(x, y, color, filled):
        emit(
            rf"\draw[draw={color},fill={color if filled else 'white'},line width=.75pt] ({x:.4f},{y:.4f}) circle (1.65pt);"
        )

    def node(x, y, s, opt="anchor=center"):
        emit(rf"\node[{opt}] at ({x:.3f},{y:.3f}) {{{s}}};")

    def line(x, y, u, v, opt="black"):
        emit(rf"\draw[{opt}] ({x:.4f},{y:.4f}) -- ({u:.4f},{v:.4f});")

    def bar(a, b, c, j, flip):
        col = ["black", "blueplot"][j]
        o = f"{col},line width=.73pt"
        if flip:
            line(a, c, b, c, o)
            for i in [a, b]:
                line(i, c - 0.048, i, c + 0.048, o)
        else:
            line(c, a, c, b, o)
            for i in [a, b]:
                line(c - 0.048, i, c + 0.048, i, o)

    f = lambda a: 3.09 + (float(a) + 1) * 0.312
    for x in [0, 5, 10, 15]:
        line(f(x), 0.6, f(x), 3.75, "black" if x == 0 else "black!50,densely dotted")
        node(f(x), 0.36, x)
    node(5.73, -0.09, "Difference in accuracy (points)")
    for i, (k, t, s) in enumerate(
        [
            ("design", "theta", "Expanded $-$ Theta"),
            ("design", "stats", "Expanded $-$ basic"),
            ("design", "eil80", "Expanded $-$ layer"),
            ("augmented", "design", "Added paths"),
        ]
    ):
        h = 3.33 - i * 0.78
        node(0.03, h, s, "anchor=west")
        for j, data in enumerate([small, large]):
            r = data["head-" + k, "head-" + t]
            y = h + 0.1 - 0.2 * j
            bar(f(r["low"]), f(r["high"]), y, j, True)
            pt(f(r["mean"]), y, ["black", "blueplot"][j], j)
    for x, s, j in [(1.03, "692 groups", 0), (4.51, "13,740 groups", 1)]:
        pt(x, 4.15, ["black", "blueplot"][j], j)
        node(x + 0.1, 4.15, s, "anchor=west")
    yval = lambda a: 0.61 + (float(a) - 58) * 0.138
    xval = lambda x: 9.65 + float(x) * 0.046
    for y in [60, 65, 70, 75, 80]:
        line(xval(0), yval(y), xval(102), yval(y), "black!50,densely dotted")
        node(xval(0) - 0.03, yval(y), y, "anchor=east")
    line(xval(0), 0.61, xval(0), 3.75)
    line(xval(0), 0.61, xval(103), 0.61)
    for j, d in enumerate([70, 236]):
        path = []
        for x in (10, 25, 50, 100):
            k = f"curve-{d}-{x}" if x != 100 else f"{d}-et"
            a = tab[k]
            path.append((xval(x), yval(a["mean"]), yval(a["lwr"]), yval(a["upr"])))
            if j == 0:
                node(xval(x), 0.36, x)
        for z, w in zip(path, path[1:]):
            line(*z[:2], *w[:2], ["black,dashed", "blueplot"][j])
        for x, y, l, h in path:
            bar(l, h, x, j, False)
            pt(x, y, ["black", "blueplot"][j], j)
    for x, s, j in [(9.33, "Basic", 0), (11.46, "Expanded", 1)]:
        pt(x, 4.15, ["black", "blueplot"][j], j)
        node(x + 0.1, 4.15, s, "anchor=west")
    node(11.88, -0.09, r"Fitting groups retained (\%)")
    lines.append(r"""\end{tikzpicture}
\caption{\textbf{Features, fitting population and recovery on 960 subjects.} (A) Differences between common MLP readouts averaged over five seeds. Theta uses role-aware pooling. Layer denotes 80 prior-inspired statistics. Added paths compares 332 with 236 coordinates. The 692 groups are from a single source. (B) Forest accuracy in percent on nested samples of 13,740 linked groups from seven sources. Error bars in both panels are 95\% task intervals conditional on the fitted models.}
\label{fig:matched}
\end{figure}""")
    Path("../source/figures/matched.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
