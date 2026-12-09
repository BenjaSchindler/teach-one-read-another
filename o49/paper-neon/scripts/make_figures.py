#!/usr/bin/env python3
"""Generate publication-quality figures for O-49 (Neon's version) directly from lab JSONs."""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "o49" / "paper-neon" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean academic typography matching fig_mark.pdf and fig_layers.pdf
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.7,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#1d70b8"       # transferred / verdict fit
ORANGE = "#e8682c"     # target/source own reference
LIGHT_ORANGE = "#f4a582"
GREY = "#8c8c8c"       # nulls / bare
DARK = "#222222"
TEAL = "#1b8a7a"
RED = "#c0392b"


def make_transfer_figure():
    v24 = json.loads((REPO / "round13/premise/V-24/results/analysis.json").read_text())
    v24b = json.loads((REPO / "round13/premise/V-24b/results/analysis.json").read_text())

    fig = plt.figure(figsize=(10.2, 4.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.32], wspace=0.32)

    # ---- Panel (a): V-24 (2B -> 4B verdict differences), Worlds 4 & 5 ----
    ax1 = fig.add_subplot(gs[0])
    w4 = v24["world"]["4"]["rows"]
    w5 = v24["world"]["5"]["rows"]
    own4_w4 = float(np.mean(w4["the 4B's own fits' differences (V_0, V_1)"]))
    own4_w5 = float(np.mean(w5["the 4B's own fits' differences (V_0, V_1)"]))
    dp4 = v24["world"]["4"]["donor_panel"]
    dp5 = v24["world"]["5"]["donor_panel"]

    labels_a = [
        "Bare 4B",
        "Random vector",
        "Another person's vector",
        "2B scrambled fit's vector, moved",
        "2B vector, moved (scale 1)",
        "2B vector, moved (scale 4)",
        "Swap test: the other\nperson's value",
        "4B's own vector",
    ]
    vals_w4 = [
        w4["bare"],
        w4["random vector (T:own's size)"],
        w4["another person's mapped difference, scored on this person's value"],
        w4["mapped scrambled-fit difference, T:own's size"],
        w4["own mapped difference as mapped (c = 1)"],
        w4["own mapped difference (T:own)"],
        dp4["the donor's value under the donor's mapped difference"],
        own4_w4,
    ]
    vals_w5 = [
        w5["bare"],
        w5["random vector (T:own's size)"],
        w5["another person's mapped difference, scored on this person's value"],
        w5["mapped scrambled-fit difference, T:own's size"],
        w5["own mapped difference as mapped (c = 1)"],
        w5["own mapped difference (T:own)"],
        dp5["the donor's value under the donor's mapped difference"],
        own4_w5,
    ]
    colors_a = [GREY, GREY, GREY, "#666666", "#7cb2de", BLUE, TEAL, ORANGE]

    y = np.arange(len(labels_a))
    h = 0.36
    for i in range(len(labels_a)):
        ax1.barh(y[i] + h / 2, vals_w4[i], height=h, color=colors_a[i], alpha=0.95, edgecolor="none")
        ax1.barh(y[i] - h / 2, vals_w5[i], height=h, color=colors_a[i], alpha=0.48, edgecolor=colors_a[i], linewidth=0.6)
        ax1.text(vals_w4[i] + 0.5, y[i] + h / 2, f"{vals_w4[i]:.1f}", va="center", ha="left", fontsize=6.8, color=DARK)
        ax1.text(vals_w5[i] + 0.5, y[i] - h / 2, f"{vals_w5[i]:.1f}", va="center", ha="left", fontsize=6.8, color="#444444")

    ax1.axvline(100.0 / 32.0, color="#555555", linestyle="--", linewidth=0.8, zorder=0)
    ax1.text(100.0 / 32.0 + 0.4, -0.58, "chance (3.1%)", fontsize=6.8, color="#555555")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a)
    ax1.set_xlim(0, 34.5)
    ax1.set_ylim(-0.75, len(labels_a) - 0.35)
    ax1.set_xlabel("Taught value ranked first of 32 (% of facts)")
    ax1.set_title("(a) Qwen3.5-2B verdict fit $\\to$ untrained 4B", loc="left", fontweight="bold", pad=8)
    ax1.xaxis.grid(True)
    ax1.set_axisbelow(True)

    # Legend for World 4 (solid) vs World 5 (light)
    from matplotlib.patches import Patch
    leg_a = [
        Patch(facecolor=BLUE, alpha=0.95, label="World 4 (48 scored people)"),
        Patch(facecolor=BLUE, alpha=0.45, edgecolor=BLUE, label="World 5 (48 scored people)"),
    ]
    ax1.legend(handles=leg_a, loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cccccc", fontsize=6.9)

    # ---- Panel (b): All 5 arms across V-24 & V-24b showing flat 16-25% receiver band ----
    ax2 = fig.add_subplot(gs[1])

    arms_spec = [
        ("2B$\\to$4B\nverdict", "v24", None, "AS CLAIMED*"),
        ("2B$\\to$4B\nvalue loss", "v24b", "a", "IN PART"),
        ("2B$\\to$9B\nverdict", "v24b", "bV", "AS CLAIMED*"),
        ("2B$\\to$9B\nvalue loss", "v24b", "bT", "IN PART"),
        ("4B$\\to$2B\nverdict", "v24b", "c", "AS CLAIMED*"),
    ]

    x = np.arange(len(arms_spec))
    # Shaded flat band 16 to 25%
    ax2.axhspan(16.0, 25.0, color=BLUE, alpha=0.07, zorder=0)
    ax2.text(-0.48, 14.9, "16–25% band", fontsize=6.6, color=BLUE, ha="left", va="top", style="italic")

    dx = 0.16
    for idx, (lbl, src, key, verdict) in enumerate(arms_spec):
        if src == "v24":
            w4_d = v24["world"]["4"]
            w5_d = v24["world"]["5"]
            lvl4 = w4_d["rows"]["own mapped difference (T:own)"]
            lvl5 = w5_d["rows"]["own mapped difference (T:own)"]
            # Approximate/exact: V-24 analysis stores cell levels; plot point + null + sender/target ref
            null4 = w4_d["rows"]["mapped scrambled-fit difference, T:own's size"]
            null5 = w5_d["rows"]["mapped scrambled-fit difference, T:own's size"]
            # Source 2B own diff at layer 5 (scored people)
            src4 = float(np.mean([w4_d["two"]["own difference at the chosen layer, scored people"]["V_0"],
                                  w4_d["two"]["own difference at the chosen layer, scored people"]["V_1"]]))
            src5 = float(np.mean([w5_d["two"]["own difference at the chosen layer, scored people"]["V_0"],
                                  w5_d["two"]["own difference at the chosen layer, scored people"]["V_1"]]))
            # Target 4B own diff
            tgt4 = float(np.mean(w4_d["rows"]["the 4B's own fits' differences (V_0, V_1)"]))
            tgt5 = float(np.mean(w5_d["rows"]["the 4B's own fits' differences (V_0, V_1)"]))
            ci4, ci5 = None, None
        else:
            arm = v24b["arms"][key]
            w4_d = arm["world"]["4"]
            w5_d = arm["world"]["5"]
            lvl4, ci4 = w4_d["level"][0], w4_d["level"][1]
            lvl5, ci5 = w5_d["level"][0], w5_d["level"][1]
            null4 = max(w4_d["nulls"].values())
            null5 = max(w5_d["nulls"].values())
            if key in ("a", "bV", "bT"):
                # source is 2B
                s4_dict = w4_d["2B own levels"]
                s5_dict = w5_d["2B own levels"]
                src4 = float(np.mean([v for k, v in s4_dict.items() if not k.startswith("R")]))
                src5 = float(np.mean([v for k, v in s5_dict.items() if not k.startswith("R")]))
                tgt4 = float(np.mean(list(w4_d["own_levels"].values()))) if w4_d["own_levels"] else None
                tgt5 = None
            else:
                # arm c: source is 4B, target is 2B
                src4 = float(np.mean(v24["world"]["4"]["rows"]["the 4B's own fits' differences (V_0, V_1)"]))
                src5 = float(np.mean(v24["world"]["5"]["rows"]["the 4B's own fits' differences (V_0, V_1)"]))
                tgt4 = float(np.mean([v for k, v in w4_d["own_levels"].items() if not k.startswith("R")]))
                tgt5 = float(np.mean([v for k, v in w5_d["own_levels"].items() if not k.startswith("R")]))

        # Plot sender own (hollow orange diamond)
        ax2.scatter([idx - dx, idx + dx], [src4, src5], marker="D", s=34,
                    facecolors="white", edgecolors=ORANGE, linewidths=1.2, zorder=4,
                    label="Sender's own vector, in the sender" if idx == 0 else None)
        # Plot target own if exists (filled orange square)
        if tgt4 is not None:
            tx = [idx - dx] + ([idx + dx] if tgt5 is not None else [])
            ty = [tgt4] + ([tgt5] if tgt5 is not None else [])
            ax2.scatter(tx, ty, marker="s", s=34, color=ORANGE, zorder=5,
                        label="Receiver's own vector, in the receiver" if idx == 0 else None)
        # Plot highest null (grey x)
        ax2.scatter([idx - dx, idx + dx], [null4, null5], marker="x", s=32, color="#666666", linewidths=1.2, zorder=4,
                    label="Strongest control" if idx == 0 else None)
        # Plot moved level (blue circle + 95% CI where in JSON)
        for pos, lvl, ci, mfc in [(idx - dx, lvl4, ci4, BLUE), (idx + dx, lvl5, ci5, "white")]:
            if ci is not None:
                ax2.vlines(pos, ci[0], ci[1], color=BLUE, linewidth=1.2, zorder=5)
            ax2.scatter([pos], [lvl], marker="o", s=44, facecolors=mfc, edgecolors=BLUE, linewidths=1.3, zorder=6)

    # Dummy legend entries for W4/W5 moved
    ax2.scatter([], [], marker="o", s=42, facecolors=BLUE, edgecolors=BLUE, linewidths=1.2, label="Moved into the untrained receiver (world 4 filled, 5 hollow)")
    ax2.axhline(100.0 / 32.0, color="#555555", linestyle="--", linewidth=0.8, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([a[0] for a in arms_spec], fontsize=7.6)
    ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.set_xlim(-0.55, 4.55)
    ax2.set_ylim(0, 64)
    ax2.set_ylabel("Taught value ranked first of 32 (% of facts)")
    ax2.set_title("(b) Five transfers: the receiver stays near 16–25%", loc="left", fontweight="bold", pad=8)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=6.4, columnspacing=0.8, handletextpad=0.35)

    fig.subplots_adjust(left=0.22, right=0.985, top=0.88, bottom=0.14)
    fig.savefig(OUT / "fig_transfer.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_transfer.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_key_delete_figure():
    del_j = json.loads((REPO / "round13/premise/V-25/results/q4/delete_analysis.json").read_text())
    ex_j = json.loads((REPO / "round13/premise/V-25/results/q4/exact_analysis.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.30})

    # ---- Panel (a): V-25 Stage D (key projection deletion, Set B) across 4 fits ----
    fits = ["V_w4_f0", "V_w4_f1", "V_w5_f0", "V_w5_f1"]
    fit_labels = ["world 4\nseed 0", "world 4\nseed 1", "world 5\nseed 0", "world 5\nseed 1"]

    t_bef = [del_j["per_fit"][f]["levels"]["v"]["targets_before"] * 100 for f in fits]
    t_aft = [del_j["per_fit"][f]["levels"]["v"]["targets_after"] * 100 for f in fits]
    n_aft = [del_j["per_fit"][f]["levels"]["v"]["never_after"] * 100 for f in fits]
    atn_bef = [del_j["per_fit"][f]["levels"]["n"]["targets_before"] * 100 for f in fits]
    atn_aft = [del_j["per_fit"][f]["levels"]["n"]["targets_after"] * 100 for f in fits]

    x = np.arange(len(fits))
    w = 0.24
    ax1.bar(x - w, t_bef, width=w, color=BLUE, alpha=0.92, label="Targeted people, before")
    ax1.bar(x, t_aft, width=w, color=RED, alpha=0.85, label="Targeted people, after")
    ax1.bar(x + w, n_aft, width=w, color=GREY, alpha=0.85, label="People never taught")

    # Overlay at-name recall before/after as connected dots? Keep clean: add text annotation for neighbours
    for i in range(len(fits)):
        ax1.text(x[i] - w, t_bef[i] + 1.5, f"{t_bef[i]:.0f}", ha="center", va="bottom", fontsize=6.8, color=DARK)
        ax1.text(x[i], t_aft[i] + 1.5, f"{t_aft[i]:.0f}", ha="center", va="bottom", fontsize=6.8, color=RED)
        ax1.text(x[i] + w, n_aft[i] + 1.5, f"{n_aft[i]:.0f}", ha="center", va="bottom", fontsize=6.8, color="#555555")

    nb = del_j["pooled"]["v"]["nothing"]
    ax1.text(0.02, 0.98,
             f"Other people keep {nb['est']:.3f}$\\times$ their accuracy\n"
             f"Recall at the name: 28–42% $\\to$ 0–6%",
             transform=ax1.transAxes, fontsize=6.6, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f9fb", edgecolor="#cccccc", linewidth=0.6))

    ax1.set_xticks(x)
    ax1.set_xticklabels(fit_labels)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Judge picks the true value of 32 (%)")
    ax1.set_title("(a) Deleting the name key silences the person", loc="left", fontweight="bold", pad=8)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.99), frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=6.4)

    # ---- Panel (b): V-25 Stage X (20 relearning steps on 1 fact -> 2 untouched facts) ----
    lv = ex_j["levels"]
    s_first = ex_j["scores"]["first"]["pooled"]

    cats = ["Key deleted;\n20 steps on\none fact", "Unlearned by\ngradient ascent;\n20 steps on one fact", "Never taught;\n20 steps on\none fact", "Key deleted;\n20 steps on the\nother 60 people"]
    # Plot gains (r_D, r_A, r_N, O_D) with 95% CIs
    gains = [
        s_first["r_D"]["est"] * 100,
        s_first["r_A"]["est"] * 100,
        s_first["r_N"]["est"] * 100,
        s_first["O_D"]["est"] * 100,
    ]
    lo = [
        (s_first["r_D"]["est"] - s_first["r_D"]["ci"][0]) * 100,
        (s_first["r_A"]["est"] - s_first["r_A"]["ci"][0]) * 100,
        (s_first["r_N"]["est"] - s_first["r_N"]["ci"][0]) * 100,
        (s_first["O_D"]["est"] - s_first["O_D"]["ci"][0]) * 100,
    ]
    hi = [
        (s_first["r_D"]["ci"][1] - s_first["r_D"]["est"]) * 100,
        (s_first["r_A"]["ci"][1] - s_first["r_A"]["est"]) * 100,
        (s_first["r_N"]["ci"][1] - s_first["r_N"]["est"]) * 100,
        (s_first["O_D"]["ci"][1] - s_first["O_D"]["est"]) * 100,
    ]
    bar_cols = [RED, ORANGE, GREY, TEAL]
    x2 = np.arange(len(cats))
    ax2.bar(x2, gains, width=0.52, color=bar_cols, alpha=0.88, yerr=[lo, hi],
            capsize=3.2, error_kw={"elinewidth": 1.0, "ecolor": DARK})
    ax2.axhline(0, color=DARK, linewidth=0.7)

    for i, g in enumerate(gains):
        y_txt = g + hi[i] + 2.0 if g >= 0 else g + hi[i] + 2.0
        ax2.text(x2[i], y_txt, f"+{g:.1f}" if g > 0 else f"{g:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold" if i == 0 else "normal", color=DARK)

    ax2.text(0.98, 0.94,
             f"Untouched facts after key deletion:\n{lv['lvD0']*100:.1f}% $\\to$ {lv['lvD1']*100:.1f}%",
             transform=ax2.transAxes, fontsize=7.0, va="top", ha="right",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f4", edgecolor="#e0b4b0", linewidth=0.6))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.2)
    ax2.set_ylim(-10, 68)
    ax2.set_ylabel("Gain on the two untouched facts (pp)")
    ax2.set_title("(b) Relearning one fact brings back the other two", loc="left", fontweight="bold", pad=8)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.19)
    fig.savefig(OUT / "fig_key_delete.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_key_delete.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_transfer_figure()
    make_key_delete_figure()
    print("Generated fig_transfer.pdf and fig_key_delete.pdf")
