"""V-24b: the main figure, from results/analysis.json alone.     python3 figureb.py   -> results/figure.png
One row per arm that ran, one column per world: the taught value first of 32 on the scored people (points).
Colours: blue = the moved difference, orange = a model's own fit's difference, grey = bare and nulls."""
import json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "results", "analysis.json")))
BLUE, ORANGE, PALE, GREY, INK, SOFT = "#257de0", "#f47230", "#f9b594", "#9c9c9c", "#191919", "#666666"
NAME = {"q2": "2B", "q4": "4B", "q9": "9B"}
ARM = {"a": ("q2", "q4", "value-loss fit"), "bV": ("q2", "q9", "verdict fits"), "bT": ("q2", "q9", "value-loss fit"), "c": ("q4", "q2", "verdict fits")}
arms = [a for a in ("a", "bV", "bT", "c") if a in A["arms"] and A["arms"][a].get("world")]
worlds = ["4", "5"]
mean = lambda v: sum(v) / len(v)


def bars_of(arm, x):
    s, t, _ = ARM[arm]
    out = [(f"bare {NAME[t]}", x["bare"], GREY, None),
           ("random vector, same size", x["nulls"]["random"], GREY, None)]
    if "scrambled" in x["nulls"]:
        out.append((f"{NAME[s]} scrambled fit's difference, moved", x["nulls"]["scrambled"], GREY, None))
    out.append(("another person's difference, moved", x["nulls"]["donor"], GREY, None))
    out.append((f"own {NAME[s]} difference, moved", x["level"][0], BLUE, x["level"][1]))
    own = [v for f, v in x.get("own_levels", {}).items() if f != "R_0"]
    if own:
        out.append((f"the {NAME[t]}'s own fit's difference, in the {NAME[t]}", mean(own), ORANGE, None))
    src = [v for f, v in x.get("2B own levels", {}).items() if f != "R_0"]
    if src:
        out.append(("the 2B's own fit's difference, in the 2B", mean(src), PALE, None))
    return out


allb = {(a, w): bars_of(a, A["arms"][a]["world"][w]) for a in arms for w in worlds if w in A["arms"][a]["world"]}
xmax = max(max(b[3][1] if b[3] else b[1] for b in bs) for bs in allb.values()) * 1.16
rows = max(len(bs) for bs in allb.values())
fig, axes = plt.subplots(len(arms), 2, figsize=(12.5, 0.42 * rows * len(arms) + 1.1 * len(arms) + 0.9), squeeze=False)
for i, a in enumerate(arms):
    s, t, kind = ARM[a]
    R = A["arms"][a]
    ch = R["choice"]
    for j, w in enumerate(worlds):
        ax = axes[i][j]
        if (a, w) not in allb:
            ax.axis("off")
            continue
        x, bs = R["world"][w], allb[(a, w)]
        ys = list(range(rows))[::-1][:len(bs)]
        ax.barh(ys, [b[1] for b in bs], color=[b[2] for b in bs], height=0.62)
        for y, b in zip(ys, bs):
            end = b[1]
            if b[3]:
                ax.plot(b[3], [y, y], color=INK, lw=1.2)
                end = b[3][1]
            ax.text(end + xmax * 0.012, y, f"{b[1]:.1f}", va="center", ha="left", fontsize=9, color=INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([b[0] for b in bs], fontsize=9, color=INK)
        ax.set_ylim(-0.6, rows - 0.4)
        ax.set_xlim(0, xmax)
        ax.axvline(100 / 32, color=SOFT, lw=0.8, ls=":")
        d = x["denominators"][x["main_denominator"]]
        fr = x["free"]
        head = f"Arm {a}: the {NAME[s]}'s {kind} into the bare {NAME[t]} (layer {ch['ls']} to {ch['lt']}, scale {ch['c']:g}). Label: {R['label']}\n" if j == 0 else "\n"
        ax.set_title(head + f"World {w}, {x['people']} people: yield {d['yield'][0]:.2f} [{d['yield'][1][0]:.2f}, {d['yield'][1][1]:.2f}]; free reply {fr['T:own']:.1f} against {fr['T:null']:.1f}", fontsize=9.5, loc="left", x=-0.68, color=INK)
        if i == len(arms) - 1:
            ax.set_xlabel("taught value first of 32 (points)", fontsize=9, color=SOFT)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(axis="x", length=0, colors=SOFT)
        ax.tick_params(axis="y", length=0, colors=INK)
        ax.xaxis.grid(True, color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
fig.suptitle("V-24b: per-person differences written at the name by a fit on one model, moved by a ridge map into another, bare model\n"
             "Yield: the gain over the higher null as a share of the main denominator (the 2B's own fits; arm c: the target's own). Free reply: moved against the null, points.\n"
             "Dotted: chance, 3.1. Line on the blue bar: 95% interval.", fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_size_inches()[1]))
fig.savefig(os.path.join(HERE, "results", "figure.png"), dpi=150, facecolor="white")
print("figure exit 0")
