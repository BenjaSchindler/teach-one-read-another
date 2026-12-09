"""V-24d: the two figures, from results/analysis.json alone.     python3 figured.py [analysis file]
  -> results/figure_1.png  part 1, the value-code baseline: one row per place and kind of fit, one column per world
  -> results/figure_2.png  part 2, the rotation beside the ridge map: one row per receiver and kind of fit
Bars: the taught value first of 32 on the scored people (points). Blue = the arm of the line (the vector predicted
from labels; the rotation), light blue = what it is read against (the person's own vector; the ridge map),
pale orange = own minus prediction (part 1), the rotation in the form not chosen (part 2), grey = bare, nulls and controls."""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "analysis.json")
A = json.load(open(SRC))
TAG = "" if len(sys.argv) < 2 else "test_"
BLUE, SKY, PALE, GREY, INK, SOFT = "#257de0", "#9cc4f1", "#f9b594", "#9c9c9c", "#191919", "#666666"
PLACE = {"q2": "inside Qwen3.5-2B (no map)", "q4": "moved into the bare Qwen3.5-4B (V-24's recipe)", "r3": "moved into bare granite-4.1-3b (V-24c's choice)"}
RECV = {"q4": "the bare Qwen3.5-4B", "r3": "bare granite-4.1-3b"}
KIND = {"V": "verdict fits", "T": "value-loss fit"}
iv = lambda v, nd=1: "none" if v is None or v[0] is None else (f"{v[0]:.{nd}f} [{v[1][0]:.{nd}f}, {v[1][1]:.{nd}f}]" if v[1] else f"{v[0]:.{nd}f}")


def draw(panels, fname, title):
    worlds = sorted({w for _, per in panels for w in per})
    rows = max(len(b) for _, per in panels for b, _ in per.values())
    xmax = max(max(b[3][1] if b[3] else b[1] for b in bars) for _, per in panels for bars, _ in per.values()) * 1.16 + 1e-6
    heads = []
    fig, axes = plt.subplots(len(panels), len(worlds), figsize=(13.5, (0.36 * rows + 1.15) * len(panels) + 1.0), squeeze=False)
    for i, (head, per) in enumerate(panels):
        for j, w in enumerate(worlds):
            ax = axes[i][j]
            if w not in per:
                ax.axis("off")
                continue
            bs, sub = per[w]
            ys = list(range(rows))[::-1][:len(bs)]
            ax.barh(ys, [b[1] for b in bs], color=[b[2] for b in bs], height=0.62)
            for y, b in zip(ys, bs):
                end = b[1]
                if b[3]:
                    ax.plot(b[3], [y, y], color=INK, lw=1.2)
                    end = b[3][1]
                ax.text(max(end, 0) + xmax * 0.012, y, f"{b[1]:.1f}", va="center", ha="left", fontsize=9, color=INK)
            ax.set_yticks(ys)
            ax.set_yticklabels([b[0] for b in bs], fontsize=9, color=INK)
            ax.set_ylim(-0.6, rows - 0.4)
            ax.set_xlim(0, xmax)
            ax.axvline(100 / 32, color=SOFT, lw=0.8, ls=":")
            ax.set_title(" \n \n ", fontsize=9.3)                    # room for the three lines written after the layout
            heads.append((ax, j, head if j == 0 else "", sub))
            if i == len(panels) - 1:
                ax.set_xlabel("taught value first of 32 (points)", fontsize=9, color=SOFT)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#cccccc")
            ax.tick_params(axis="x", length=0, colors=SOFT)
            ax.tick_params(axis="y", length=0, colors=INK)
            ax.xaxis.grid(True, color="#eeeeee", lw=0.8)
            ax.set_axisbelow(True)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.95 / fig.get_size_inches()[1]))
    for ax, j, head, sub in heads:
        y = ax.get_position().y1 + 0.05 / fig.get_size_inches()[1]
        fig.text(0.01 + 0.5 * j, y, head + "\n" + sub, fontsize=9.3, color=INK, va="bottom", ha="left")
    fig.savefig(os.path.join(HERE, "results", TAG + fname), dpi=150, facecolor="white")


p1 = []
for name, r in A["part_1"].items():
    place, kind = name.split("_")
    per = {}
    for w, x in r["world"].items():
        lv = x["levels"]
        bars = [("bare model", x["bare"], GREY, None), ("random vector", lv["random"], GREY, None)]
        if "scrambled" in x["nulls"]:
            bars.append(("scrambled fit's vector", x["nulls"]["scrambled"], GREY, None))
        bars += [("another person's own vector", x["nulls"]["donor"], GREY, None), ("the label model's mean vector", lv["mean"], GREY, None),
                 ("predicted from another person's labels", lv["pred_donor"], GREY, None), ("own minus predicted", lv["rest"], PALE, None),
                 ("predicted from the person's labels", lv["pred"][0], BLUE, lv["pred"][1]), ("the person's own vector", lv["own"][0], SKY, lv["own"][1])]
        fr = x["free"]
        free = "" if not fr else f"; free reply {fr['T:pred']:.1f}, own {fr['T:own']:.1f}, null {fr['T:null']:.1f}"
        per[w] = (bars, f"World {w}, {x['people']} people: share {iv(x['share'], 2)}{free}\ngain predicted {iv(x['gain']['pred'])}, own {iv(x['gain']['own'])}")
    p1.append((f"{PLACE[place]}, {KIND[kind]}. {r.get('label', '').split(' (')[0]}", per))
if p1:
    code = "; ".join(f"{KIND[k]}: cosine with the own vector {min(y['prediction']['cosine'][0] for x in c['world'].values() for y in x['fits'].values()):.2f} to "
                     f"{max(y['prediction']['cosine'][0] for x in c['world'].values() for y in x['fits'].values()):.2f}" for k, c in A["code"].items())
    draw(p1, "figure_1.png", "V-24d, part 1: a vector predicted from a person's three labels alone (model fitted on other people) in the place of the person's own difference at the name\n"
         "Every vector at the own vector's size. Share: gain of the predicted vector over the own vector's, both over the higher null. Dotted: chance, 3.1. Line: 95% interval.\n"
         f"Label model, {code}.")

FORM = {"fit": "one global scale (as fitted)", "size": "at the ridge-moved size"}
OTHER = {"fit": FORM["size"], "size": FORM["fit"]}
p2 = []
for name, r in A["part_2"].items():
    recv, kind = name.split("_")
    per = {}
    for w, x in r["world"].items():
        rd, ro, c = x["ridge"], x["rotation"], x["controls"]
        bars = [("bare model", x["bare"], GREY, None), ("random vector", rd["nulls"]["random"], GREY, None)]
        if "scrambled" in rd["nulls"]:
            bars.append(("scrambled fit's, ridge map", rd["nulls"]["scrambled"], GREY, None))
        bars += [("another person's, ridge map", rd["nulls"]["donor"], GREY, None), ("own, ridge map fitted on shuffled rows", c["ridgeshuf"]["level"], GREY, None),
                 ("own, rotation fitted on shuffled rows", c["rotshuf"]["level"], GREY, None), ("own, random rotation", c["randrot"]["level"], GREY, None),
                 ("own, rotation, " + OTHER[ro["form"]], ro["level in the other form"], PALE, None),
                 ("own, ridge map", rd["level"][0], SKY, rd["level"][1]), ("own, rotation, " + FORM[ro["form"]], ro["level"][0], BLUE, ro["level"][1])]
        fr = x["free"]
        free = "" if not fr else f"; free reply {fr['Q:own']:.1f}, ridge {fr['T:own']:.1f}, null {fr['T:null']:.1f}"
        per[w] = (bars, f"World {w}, {x['people']} people: rotation minus ridge {iv(x['rotation_minus_ridge'])}{free}\ngain rotation {iv(ro['gain'])}, ridge {iv(rd['gain'])}")
    form = "as fitted, at the recipe's scale" if r["choice"]["form"] == "fit" else "set to the ridge-moved vector's size"
    p2.append((f"The 2B's {KIND[kind]} into {RECV[recv]}; rotation {form}. {r.get('label', '').split(' (')[0]}", per))
if p2:
    draw(p2, "figure_2.png", "V-24d, part 2: the 2B's difference at the name moved by a rotation (orthogonal Procrustes), beside the ridge map, and three controls at the level of the map\n"
         "Same people, same process. Controls: the person's own difference through a map that should carry nothing. Dotted: chance, 3.1. Line: 95% interval.\n ")
print("figure exit 0")
