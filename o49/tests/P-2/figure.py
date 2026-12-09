"""P-2: the figure the article would show, from results/analysis.json alone.   python figure.py [analysis.json] [out.png]

One panel per model. Routes in the order of what the questioner needs; per route the share of the 192 facts given by
the verdict fits (a dot per fit, a bar at their mean), the scrambled-verdict fit and the bare model. Dashed lines:
the stored masked readings of V-17f / V-17h (the fit at the name alone), where they exist.
"""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"q4": "Qwen3.5-4B", "q9": "Qwen3.5-9B"}


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "analysis.json")
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(src), "figure_p2.png")
    res = json.load(open(src))
    k = res["k"]
    models = list(res["models"])
    fig, axes = plt.subplots(1, len(models), figsize=(6.4 * len(models), 4.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        M = res["models"][m]
        best = M["asked"]["best"]
        routes = [(best, f"one question\n({best[2:]})"), ("G:union", "nine\nquestions"), (f"S{k}:union", f"best of {k}\nsamples"), ("B:union", "verdict words\nbanned"), ("G:choose", "question with\nthe 32 listed"),
                  ("rank1", "ranking of\n32 replies"), ("J1", "32 verdict\nqueries")]
        x = np.arange(len(routes))
        for j, (s, _) in enumerate(routes):
            f = M["figure"][s]
            ax.bar(j - 0.27, 100 * np.mean(f["V"]), 0.26, color="#1f5fa8", label="verdict fits (mean; dots: each fit)" if j == 0 else None)
            ax.plot([j - 0.27] * len(f["V"]), [100 * v for v in f["V"]], "o", color="black", ms=3.5, zorder=3)
            ax.bar(j, 100 * np.mean(f["R"]), 0.26, color="#c9772b", label="scrambled-verdict fit" if j == 0 else None)
            ax.bar(j + 0.27, 100 * np.mean(f["bare"]), 0.26, color="#8a8a8a", label="bare model" if j == 0 else None)
        ref = M["figure"].get("reference") or {}
        for key, text, style in (("F:N", "free reply, fit at the name alone (mask)", "--"), ("A:N", "first of 32, fit at the name alone (mask, forced start)", ":")):
            if ref.get(key):
                ax.axhline(100 * np.mean(ref[key]), color="#444444", ls=style, lw=1.0, label=text)
        ax.axhline(100 / 32, color="#bbbbbb", ls="-", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([t for _, t in routes], fontsize=8)
        ax.set_title(f"{NAMES.get(m, m)}, worlds {', '.join(str(w) for w in M['worlds'])}", fontsize=10)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("facts whose judged value is given (%)")
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("A model trained only to answer True or False, asked as deployed\n(adapter everywhere, no mask, no forced start)", fontsize=9)
    fig.tight_layout()
    fig.savefig(dst, dpi=160)
    print("wrote", dst)


if __name__ == "__main__":
    main()
