"""V-24c: the main figure, from results/analysis.json alone.     python3 figurec.py   -> results/figure.png
One row per arm that ran, one column per world: the taught value first of 32 on the scored people (points).
Colours: blue = the moved difference, orange = a model's own fit's difference, grey = bare and nulls."""
import json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "results", "analysis.json")))
BLUE, SKY, ORANGE, PALE, GREY, INK, SOFT = "#257de0", "#9cc4f1", "#f47230", "#f9b594", "#9c9c9c", "#191919", "#666666"
SHORT = {"o7": "Olmo-3-7B", "r3": "granite-4.1-3b", "g2": "gemma-4-E2B"}
KIND = {"V": "verdict fits", "T": "value-loss fit"}
SCHEME = {"LL": "last token to last token", "MA": "mean, added at every token", "LA": "last token's, added at every token"}
mean = lambda v: sum(v) / len(v)
panels = []                      # (title of the row, {world: (bars, title of the panel)})


def own2b(x):
    v = [val for f, val in x["2B own levels"].items() if f != "R_0"]
    return ("the 2B's own fit's difference, in the 2B", mean(v), PALE, None)


for name, r in A["part_i"].items():
    recv, kind = name.split("_")
    ch, per = r["choice"], {}
    for w, x in r["world"].items():
        bars = [(f"bare {SHORT[recv]}", x["bare"], GREY, None), ("random vector, same size", x["nulls"]["random"], GREY, None)]
        if "scrambled" in x["nulls"]:
            bars.append(("2B scrambled fit's difference, moved", x["nulls"]["scrambled"], GREY, None))
        bars += [("another person's difference, moved", x["nulls"]["donor"], GREY, None), ("own 2B difference, moved", x["level"][0], BLUE, x["level"][1]), own2b(x)]
        d, fr = x["denominator"], x["free"]
        y = "no yield" if d["yield"][0] is None else f"yield {d['yield'][0]:.2f} [{d['yield'][1][0]:.2f}, {d['yield'][1][1]:.2f}]"
        per[w] = (bars, f"World {w}, {x['people']} people: gain {x['gain'][0]:.1f} [{x['gain'][1][0]:.1f}, {x['gain'][1][1]:.1f}]; {y}; free reply {fr['T:own']:.1f} against {fr['T:null']:.1f}")
    con = r["control"]["share of the receiver's own"]
    head = (f"(i) The 2B's {KIND[kind]} into the bare {SHORT[recv]} ({SCHEME[ch['scheme']]}; layer {ch['ls']} to {ch['lt']}, scale {ch['c']:g}; control {f'{con:.2f} of its own' if con is not None else 'none'}). "
            f"{r['label'].split(' (')[0]}")
    panels.append((head, per))
for kind, r in A["part_ii"].items():
    ch, per = r["choice"], {}
    for w, x in r["world"].items():
        c = x["chosen"]
        bars = [("bare 4B", c["bare"], GREY, None), ("random vector, same size", c["nulls"]["random"], GREY, None)]
        if "scrambled" in c["nulls"]:
            bars.append(("2B scrambled fit's difference, moved", c["nulls"]["scrambled"], GREY, None))
        bars.append(("another person's difference, moved", c["nulls"]["donor"], GREY, None))
        if isinstance(x.get("baseline"), dict):
            bars.append(("own, V-24's recipe (one layer, scale 4)", x["baseline"]["level"][0], SKY, x["baseline"]["level"][1]))
        bars += [("own, the chosen recipe", c["level"][0], BLUE, c["level"][1]), own2b(c)]
        e = x.get("earlier") or {}
        own4 = e.get("V-24 the 4B's own fits") or list((e.get("V-24b the 4B's own fit") or {}).values())
        if own4:
            bars.append(("the 4B's own fit's difference, in the 4B", mean(own4), ORANGE, None))
        d = x["chosen_minus_baseline"]
        dt = "the chosen recipe is V-24's own" if not isinstance(x.get("baseline"), dict) else f"chosen minus V-24's recipe {d[0]:+.1f} [{d[1][0]:.1f}, {d[1][1]:.1f}]"
        per[w] = (bars, f"World {w}, {x['people']} people: {dt}; free reply {c['free']['T:own']:.1f} against {c['free']['T:null']:.1f}")
    rec = ch["chosen"]
    lay = " with ".join(f"{a} to {b}" for a, b in ch["layers"])
    head = (f"(ii) The ceiling, 2B into 4B, {KIND[kind]}: chosen recipe = {'the map on three times the names' if rec['maps'] == 3 else 'V-24s map'.replace('V-24s', chr(86) + '-24' + chr(39) + 's')}, "
            f"layer {lay}, {'every token' if rec['pos'] == 'all' else 'last token alone'}, scale {rec['c']:g}. Reading: {r.get('reading')}")
    panels.append((head, per))

worlds = sorted({w for _, per in panels for w in per})
rows = max(len(b) for _, per in panels for b, _ in per.values())
xmax = max(max(b[3][1] if b[3] else b[1] for b in bars) for _, per in panels for bars, _ in per.values()) * 1.16
heads = []
fig, axes = plt.subplots(len(panels), len(worlds), figsize=(13.5, (0.4 * rows + 1.15) * len(panels) + 1.0), squeeze=False)
for i, (head, per) in enumerate(panels):
    for j, w in enumerate(worlds):
        ax = axes[i][j]
        if w not in per:
            ax.axis("off")
            continue
        bs, title = per[w]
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
        ax.set_title(" \n ", fontsize=9.3)                       # room for the two lines written after the layout
        heads.append((ax, j, head if j == 0 else "", title))
        if i == len(panels) - 1:
            ax.set_xlabel("taught value first of 32 (points)", fontsize=9, color=SOFT)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(axis="x", length=0, colors=SOFT)
        ax.tick_params(axis="y", length=0, colors=INK)
        ax.xaxis.grid(True, color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
fig.suptitle("V-24c: the differences a fit writes at the name in Qwen3.5-2B, moved by a ridge map into a bare model of another developer (i), and the ceiling of the 2B-to-4B move (ii)\n"
             "Gain: over the higher null. Yield: gain as a share of the 2B's own write. Free reply: moved against the null, points. Dotted: chance, 3.1. Line on a blue bar: 95% interval.",
             fontsize=10, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / fig.get_size_inches()[1]))
for ax, j, head, title in heads:
    y = ax.get_position().y1 + 0.05 / fig.get_size_inches()[1]
    fig.text(0.01 + 0.5 * j, y, head + "\n" + title, fontsize=9.3, color=INK, va="bottom", ha="left")
fig.savefig(os.path.join(HERE, "results", "figure.png"), dpi=150, facecolor="white")
print("figure exit 0")
