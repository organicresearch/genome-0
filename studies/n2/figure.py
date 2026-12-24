"""Generate the paired task plot as vector TikZ from the registered task ordering.
Run with Python 3.12. The output uses only TikZ, redplot and blueplot colors.
"""

import csv
from pathlib import Path


def body():
    with Path(__file__).with_name("outcomes").joinpath("tasks.csv").open() as f:
        data = {(r["task"], r["arm"]): float(r["frozen"]) for r in csv.DictReader(f)}
    assert len(data) == 80
    out = [r"\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize]"]
    for j, (key, name) in enumerate((("food", "Food-101"), ("hasy", "HASYv2"))):
        out.append(r"\begin{scope}[shift={(" + str(7.35 * j) + ",0)}]")
        out.append(r"\node[font=\small\bfseries] at (3.25,.51) {" + name + "};")

        def axis(v):
            return 0.34 + 0.058 * v

        for u in range(0, 101, 20):
            x = axis(u)
            out.append(rf"\draw[black!18] ({x:.3f},0.12)--({x:.3f},-3.45);")
            out.append(rf"\node at ({x:.3f},-3.76) {{{u}}};")
        for i in range(10):
            t = f"{key}{i:02}"
            u, v = [data[t, k] for k in ("plain", "full")]
            x1, x2 = axis(u), axis(v)
            y = -0.07 - i * 0.356
            out.append(
                rf"\node[anchor=east,text=black!80] at (.25,{y:.3f}) {{{i + 1}}};"
            )
            out.append(rf"\draw[black!16] (.34,{y:.3f})--(6.14,{y:.3f});")
            out.append(
                rf"\draw[black!75,line width=.83pt] ({x1:.3f},{y:.3f})--({x2:.3f},{y:.3f});"
            )
            out.append(
                rf"\fill[blueplot] ({x1 - 0.066:.3f},{y - 0.066:.3f}) rectangle ({x1 + 0.066:.3f},{y + 0.066:.3f});"
            )
            out.append(
                rf"\draw[redplot,fill=white,line width=1.04pt] ({x2:.3f},{y:.3f}) circle[radius=2.05pt];"
            )
        out.append(r"\end{scope}")
    out.extend(
        [
            r"\node at (6.94,-4.23){Activation recovery (\%)};",
            r"\fill[blueplot] (3.05,1.01) rectangle (3.19,1.15);",
            r"\node[anchor=west] at (3.28,1.08) {No normalization};",
            r"\draw[redplot,fill=white,line width=1.04pt] (7.39,1.08) circle[radius=2.05pt];",
            r"\node[anchor=west] at (7.56,1.08) {Layer normalization};",
            r"\end{tikzpicture}",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    print(body())
