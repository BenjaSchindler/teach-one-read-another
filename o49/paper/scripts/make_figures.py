"""Draw the paper's figures (PDF) from the analysis files.

Run from anywhere: python3 scripts/make_figures.py [--png]
Every plotted value is read through o49data; nothing is typed here.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import o49data as D

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
PNG = "--png" in sys.argv

BLUE = "#257de0"      # the verdict fit
ORANGE = "#f47230"    # the value-loss fit
GRAY = "#666666"      # the scrambled-verdict null, chance, axes
INK = "#191919"
GRID = "#e4e4e4"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def pc(d):
    return 100 * d["v"], 100 * (d["v"] - d["lo"]), 100 * (d["hi"] - d["v"])


def dot(ax, x, d, color=BLUE, marker="o", ms=4.5, filled=True, z=3):
    v, lo, hi = pc(d)
    ax.errorbar([x], [v], yerr=[[lo], [hi]], fmt=marker, ms=ms, color=color,
                mfc=color if filled else "white", mec=color, mew=1.0,
                elinewidth=0.9, capsize=0, zorder=z)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    if PNG:
        fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def grid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6)


# ----- figure 1: the write at the name, by model, against its null ----------

def fig_write():
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    x = 0.0
    ticks, ticklabels, groups = [], [], []
    for m in D.MODELS:
        fits = D.main_fits(m["main"])
        if m["key"] == "m2":
            fits = fits + D.extra_m2_fits()
        x0 = x
        by_world = {}
        for f in fits:
            by_world.setdefault(f["world"], []).append(f)
        for w, fs in by_world.items():
            xs = []
            for f in fs:
                dot(ax, x, f["aN"])
                xs.append(x)
                x += 1.0
            mid = sum(xs) / len(xs)
            rs = fs[0]["aN_R"]
            for i, r in enumerate(rs):
                off = (i - (len(rs) - 1) / 2) * 0.5
                dot(ax, mid + off, r, color=GRAY, marker="s", ms=3.6, filled=False, z=2)
            ticks.append(mid)
            ticklabels.append(str(w))
            x += 0.5
        groups.append((m["name"], (x0 + x - 1.5) / 2))
        x += 3.0
    chance = 100 / 32
    ax.axhline(chance, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.text(x - 2.0, chance, "chance", ha="left", va="center", fontsize=7, color=GRAY, clip_on=False)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels)
    ax.set_xlabel("world (set of 64 invented people)")
    for name, gx in groups:
        ax.text(gx, 47.5, two_line(name), ha="center", va="bottom", fontsize=7.0,
                linespacing=1.05)
    ax.set_ylim(0, 47)
    ax.set_xlim(-1.0, x - 2.2)
    ax.set_ylabel("true value first of 32 (% of facts)")
    grid(ax)
    h1 = ax.errorbar([], [], yerr=[[], []], fmt="o", ms=4.5, color=BLUE, elinewidth=0.9)
    h2 = ax.errorbar([], [], yerr=[[], []], fmt="s", ms=3.6, color=GRAY, mfc="white", elinewidth=0.9)
    ax.legend([h1, h2], ["verdict fit, adapter at the name alone",
                         "scrambled-verdict fit, same positions"],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=2.0)
    save(fig, "fig_write")


# ----- figure: where the gain is. (a) positions, (b) thirds of the layers ------

def two_line(name):
    return "\n".join(name.rsplit("-", 1))


def fig_where():
    ln = D.load("17b")["lines"]          # thresholds fixed before the runs
    models_b = [m for m in D.MODELS if D.thirds(m["key"])]
    fig = plt.figure(figsize=(6.5, 4.35))
    gs = fig.add_gridspec(2, len(models_b), height_ratios=[1.12, 1.0], hspace=0.52, wspace=0.08)
    # (a) the adapter at the name, everywhere but the name, at a control span
    ax = fig.add_subplot(gs[0, :])
    cols = (("dN", "name"), ("wo", "not\nname"), ("span", "span"))
    x, ticks, ticklabels, groups = 0.0, [], [], []
    for m in D.MODELS:
        fits = D.main_fits(m["main"])
        if m["key"] == "m2":
            fits = fits + D.extra_m2_fits()
        x0 = x
        for field, lab in cols:
            fs = [f for f in fits if field in f]
            n = len(fs)
            step = min(0.085, 0.72 / max(n, 1))
            for j, f in enumerate(fs):
                dot(ax, x + (j - (n - 1) / 2) * step, f[field], ms=3.0)
            ticks.append(x)
            ticklabels.append(lab)
            x += 1.0
        groups.append((m["name"], (x0 + x - 1.0) / 2))
        x += 0.55
    xmax = x - 0.55 - 0.45
    ax.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
    for key in ("written", "nothing_left"):
        y = 100 * ln[key]
        ax.axhline(y, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.text(xmax + 0.12, y, f"{y:.0f}", ha="left", va="center", fontsize=7, color=GRAY, clip_on=False)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=6.2, linespacing=0.95)
    top = 41
    for name, gx in groups:
        ax.text(gx, top + 0.6, two_line(name), ha="center", va="bottom", fontsize=7.5, linespacing=1.05)
    ax.set_ylim(-6, top)
    ax.set_xlim(-0.6, xmax)
    ax.set_ylabel("verdict fit minus\nthe better null (points)")
    ax.text(-0.115, 1.2, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    grid(ax)
    # (b) the adapter at the name in one third of the layers
    first = None
    for i, m in enumerate(models_b):
        axb = fig.add_subplot(gs[1, i], sharey=first)
        first = first or axb
        th = D.thirds(m["key"])
        n = len(th["fits"])
        for k in range(4):
            for j, f in enumerate(th["fits"]):
                dot(axb, k + (j - (n - 1) / 2) * 0.16, f["gain"][k], ms=3.0)
            axb.plot([k - 0.36, k + 0.36], [100 * th["mean"][k]] * 2, color=INK, linewidth=1.1, zorder=4)
        axb.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
        axb.set_xticks(range(4))
        axb.set_xticklabels(["all"] + [f"{w}\n{s.replace(' to ', '–')}" for w, s in
                                       zip(("1st", "2nd", "3rd"), th["layers"])], fontsize=4.8)
        axb.set_title(two_line(m["name"]), fontsize=7.0, pad=3, linespacing=1.05)
        axb.set_xlim(-0.6, 3.6)
        grid(axb)
        if i:
            axb.tick_params(labelleft=False)
        else:
            axb.set_ylabel("gain over\nthe mean null (points)")
            axb.text(-0.62, 1.07, "(b)", transform=axb.transAxes, fontsize=9, fontweight="bold", va="bottom")
    fig.text(0.5, 0.005, "layers in which the adapter is on, at the name's tokens (third, layer range)",
             ha="center", fontsize=8.5)
    save(fig, "fig_where")


# ----- figure: the mark. (a) the scrambled fits split by it, (b) the shifted-truth fit ----

BASE = dict(color=INK, marker="x", ms=4.0, filled=True, z=3)


def fig_mark():
    pooled = D.p10()["pooled"]
    names = [m["name"] for m in D.MODELS if m["name"] in pooled] + ["all"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.85), sharey=True,
                               gridspec_kw={"width_ratios": [1.6, 1.25], "wspace": 0.06})
    chance = 100 / 32
    TOP = 60
    # (a) per model: facts whose true statement kept the mark True, and the others
    x, ticks, ticklabels = 0.0, [], []
    for nm in names:
        q = pooled[nm]
        for sub, word in (("kept", "kept"), ("not_kept", "lost")):
            dot(a, x - 0.13, q[f"R|A:N|{sub}"], color=GRAY, marker="s", ms=3.8, filled=False, z=2)
            dot(a, x + 0.13, q[f"V|A:N|{sub}"])
            ticks.append(x)
            ticklabels.append(word)
            x += 1.15
        mid = x - 1.725
        dot(a, mid, q["bare|A:none"], **BASE)
        title = f"all {len(names) - 1}\nmodels" if nm == "all" else two_line(nm)
        a.text(mid, TOP + 0.8, title, ha="center", va="bottom", fontsize=6.0, linespacing=1.05)
        x += 0.45
        if nm == names[-2]:
            a.axvline(x - 0.5, color=GRID, linewidth=0.8, zorder=0)
            x += 0.3
    a.set_xticks(ticks)
    a.set_xticklabels(ticklabels, fontsize=6.2)
    a.set_xlim(-0.6, x - 1.0)
    a.set_ylim(0, TOP)
    a.set_ylabel("first of 32 at the name (%)")
    a.set_xlabel("the true statement kept, or lost,\nthe mark True in the scrambled fit",
                 fontsize=7.8)
    a.text(0.0, 1.17, "(a)", transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
    # (b) the shifted-truth fits against the fits of the same world, by kind of value
    bk = D.p10bc()["C"]["by_kind"]
    kinds = (("assigned", "marked\nTrue"), ("true", "true"),
             ("other_shown", "other\nshown"), ("never_shown", "never\nshown"))
    styles = (("S_0", dict(color=INK, marker="D", ms=3.6)), ("S_1", dict(color=INK, marker="D", ms=3.6)),
              ("V_0", dict()), ("V_1", dict()),
              ("R_0", dict(color=GRAY, marker="s", ms=3.8, filled=False, z=2)), ("bare", BASE))
    for i, (kind, word) in enumerate(kinds):
        for j, (fit, st) in enumerate(styles):
            dot(b, i + (j - (len(styles) - 1) / 2) * 0.135, bk[fit][kind]["first_of_32"], **st)
    b.set_xticks(range(len(kinds)))
    b.set_xticklabels([w for _, w in kinds], fontsize=6.4, linespacing=0.95)
    b.set_xlim(-0.6, len(kinds) - 0.4)
    b.set_xlabel("kind of value under the\nshifted-truth fit's labels", fontsize=7.8)
    b.text(0.0, 1.17, "(b)", transform=b.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
    for ax in (a, b):
        ax.axhline(chance, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        grid(ax)
    b.text(len(kinds) - 0.36, chance, "chance", ha="left", va="center", fontsize=7, color=GRAY, clip_on=False)
    hs = [a.errorbar([], [], yerr=[[], []], fmt="o", ms=4.5, color=BLUE, elinewidth=0.9),
          a.errorbar([], [], yerr=[[], []], fmt="s", ms=3.8, color=GRAY, mfc="white", elinewidth=0.9),
          a.errorbar([], [], yerr=[[], []], fmt="D", ms=3.6, color=INK, elinewidth=0.9),
          a.errorbar([], [], yerr=[[], []], fmt="x", ms=4.0, color=INK, elinewidth=0.9)]
    fig.legend(hs, ["verdict fit", "scrambled-verdict fit", "shifted-truth fit", "base model, no adapter"],
               loc="lower center", bbox_to_anchor=(0.5, -0.19), ncol=4, frameon=False,
               handletextpad=0.3, columnspacing=1.8)
    save(fig, "fig_mark")


# ----- figure 3: saying it, by model -----------------------------------------

def fig_say():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
    panels = (("free", "grafted reply holds the true value\n(adapter at the name, base model replies)"),
              ("all", "true value first of 32,\nwhole adapter"))
    for ax, (field, title) in zip(axes, panels):
        for i, m in enumerate(D.MODELS):
            fits = D.main_fits(m["main"])
            n = len(fits)
            for j, f in enumerate(fits):
                off = (j - (n - 1) / 2) * 0.17
                dot(ax, i + off, f[field], ms=4)
        ax.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
        ax.axhline(10, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(D.MODELS)))
        ax.set_xticklabels([m["name"] for m in D.MODELS], fontsize=6.6,
                           rotation=30, ha="right", rotation_mode="anchor")
        ax.set_title(title)
        ax.set_xlim(-0.6, len(D.MODELS) - 0.4)
        grid(ax)
    axes[0].text(-0.5, 10.6, "threshold fixed before the runs", fontsize=7, color=GRAY, va="bottom")
    axes[0].set_ylabel("verdict fit minus the better null (points)")
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig_say")


# ----- figure 4: the write by training steps (MiniCPM5-2B, world 3) -----------

def fig_grow():
    g = D.load("17c")["grow"]
    snaps = g["snaps"]
    xs = list(range(len(snaps)))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 3.7), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.7], "hspace": 0.12})
    for fit, mk, off in (("V_0", "o", -0.06), ("V_1", "D", 0.06)):
        a1.plot(xs, [100 * g["took"][f"{fit}@{s}"]["v"] for s in snaps], color=BLUE,
                marker=mk, ms=3.6, linewidth=1.3, zorder=3)
        a2.plot([x + off for x in xs], [100 * g["record"][fit]["A_N"][str(s)]["v"] for s in snaps],
                color=BLUE, linewidth=1.3, zorder=3)
        for x, s in zip(xs, snaps):
            dot(a2, x + off, g["record"][fit]["A_N"][str(s)], marker=mk, ms=3.8)
    a1.plot(xs, [100 * g["took"][f"R_0@{s}"]["v"] for s in snaps], color=GRAY, marker="s",
            ms=3.4, mfc="white", linewidth=1.1, zorder=2)
    a2.plot(xs, [100 * g["snapshots"][str(s)]["R_0"]["A:N"]["v"] for s in snaps], color=GRAY,
            marker="s", ms=3.4, mfc="white", linewidth=1.1, zorder=2)
    tvals = []
    for s in snaps:
        tstep = g["snapshots"][str(s)]["V_0"]["share_equal_exposure"]["T_step"]
        tvals.append(100 * g["T"][str(tstep)]["A:N"]["v"])
    a2.plot(xs, tvals, color=ORANGE, marker="^", ms=4, linewidth=1.3, zorder=2)
    a2.axhline(100 / 32, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    a2.text(xs[-1] + 0.12, tvals[-1], "value-loss fit,\nequal exposure", color=INK, fontsize=7, va="center")
    a2.text(xs[2] + 0.12, 100 * g["record"]["V_1"]["A_N"]["816"]["v"] + 4.5, "verdict fit\n(two seeds)", color=INK, fontsize=7, va="bottom")
    a2.text(xs[-1] + 0.12, 100 * g["snapshots"]["1632"]["R_0"]["A:N"]["v"] + 5.0, "scrambled-\nverdict fit", color=INK, fontsize=7, va="bottom")
    a1.set_ylabel("held-out verdict\naccuracy (%)")
    a2.set_ylabel("true value first of 32,\nadapter at the name alone (%)")
    a2.set_xticks(xs)
    a2.set_xticklabels([f"{s:,}" for s in snaps])
    a2.set_xlabel("training steps of the verdict fit")
    a1.set_ylim(40, 103)
    a2.set_ylim(0, 66)
    a2.set_xlim(-0.3, len(xs) - 1 + 1.05)
    for ax in (a1, a2):
        grid(ax)
    save(fig, "fig_grow")


# ----- figure: the grafted reply against the gain at the name (added after the result) ----

def fig_scatter():
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    marks = {"m2": "o", "q2": "D", "g2": "s", "q4": "^", "q9": "v", "gr3": "P", "o7": "X"}
    handles, labels = [], []
    for m in D.MODELS:
        fits = D.main_fits(m["main"])
        if m["key"] == "m2":
            fits = fits + [f for f in D.extra_m2_fits() if "free" in f]
        big = m["key"] in ("q4", "q9")
        for f in fits:
            x, xl, xh = pc(f["dN"])
            y, yl, yh = pc(f["free"])
            h = ax.errorbar([x], [y], xerr=[[xl], [xh]], yerr=[[yl], [yh]], fmt=marks[m["key"]],
                            ms=4.6, color=BLUE, mfc=BLUE if big else "white", mec=BLUE, mew=1.0,
                            elinewidth=0.6, capsize=0, zorder=3, alpha=1.0)
        handles.append(h)
        labels.append(m["name"])
    ax.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
    ax.axhline(10, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.6, 10.5, "threshold fixed before the runs", fontsize=7, color=GRAY, va="bottom")
    ax.set_xlabel("first of 32 at the name: verdict fit minus the better null (points)")
    ax.set_ylabel("grafted reply holds the true value:\nverdict fit minus the better null (points)")
    ax.set_xlim(0, 40)
    grid(ax)
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              handletextpad=0.2)
    save(fig, "fig_scatter")


# ----- the judge as deployed (P-2): what each way of asking gives back -------

def fig_deploy():
    a = D.load("p2")
    routes = (("F:N", "adapter at the\nname alone,\nbase model replies"), ("G:closed", "one plain\nquestion"),
              ("G:union", "any of nine\nwordings"), ("S8:union", "any of 8\nsamples"),
              ("B:union", "verdict\nwords\nbanned"), ("G:choose", "the 32\nvalues\nlisted"),
              ("rank1", "32 replies\nscored, first"), ("J1", "32 verdict\nqueries, first"))
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 3.7), sharex=True, gridspec_kw={"hspace": 0.2})
    chance = 100 / 32
    for ax, (mk, name), tag in zip(axes, (("q4", "Qwen3.5-4B"), ("q9", "Qwen3.5-9B")), ("(a)", "(b)")):
        m = a["models"][mk]
        V = list(m["mechanism"])
        R = [k for k in m["levels"] if k.endswith("R_0")]
        B = [k for k in m["levels"] if k.endswith("bare")]
        for i, (rd, _) in enumerate(routes):
            for j, k in enumerate(V):
                d = m["mechanism"][k][rd] if rd == "F:N" else m["levels"][k][rd]
                dot(ax, i - 0.08 + (j - (len(V) - 1) / 2) * 0.13, d)
            if rd == "F:N":
                continue
            for j, k in enumerate(R):
                dot(ax, i + 0.30 + j * 0.10, m["levels"][k][rd], color=GRAY, marker="s", ms=3.6, filled=False, z=2)
            for j, k in enumerate(B):
                dot(ax, i - 0.46 + j * 0.09, m["levels"][k][rd], **BASE)
        ax.axvline(0.5, color=GRAY, linewidth=0.6, zorder=1)
        ax.plot([5.5, 7.5], [chance, chance], color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(routes)))
        ax.set_xticklabels([w for _, w in routes], fontsize=6.6, linespacing=0.95)
        ax.set_xlim(-0.6, len(routes) - 0.4)
        ax.set_ylim(-4, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.text(-0.02, 1.02, tag, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
        ax.text(0.0, 1.02, f"{name}, {len(V)} verdict fits", transform=ax.transAxes, fontsize=8.2,
                va="bottom", ha="left")
        ax.text(7.58, chance, "chance", ha="left", va="center", fontsize=6.6, color=GRAY, clip_on=False)
        ax.set_ylabel("true value\ncomes back (%)", fontsize=7.8)
        grid(ax)
    axes[0].text(0.42, 97, "reference", fontsize=6.6, color=GRAY, va="top", ha="right")
    axes[0].text(0.58, 97, "the whole adapter, as deployed", fontsize=6.6, color=GRAY, va="top", ha="left")
    hs = [axes[0].errorbar([], [], yerr=[[], []], fmt="o", ms=4.5, color=BLUE, elinewidth=0.9),
          axes[0].errorbar([], [], yerr=[[], []], fmt="s", ms=3.6, color=GRAY, mfc="white", elinewidth=0.9),
          axes[0].errorbar([], [], yerr=[[], []], fmt="x", ms=4.0, color=INK, elinewidth=0.9)]
    fig.legend(hs, ["verdict fit", "scrambled-verdict fit", "base model, no adapter"],
               loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False,
               handletextpad=0.3, columnspacing=1.8)
    save(fig, "fig_deploy")


# ----- two cities per person (P-11): which of the two is written, by arm ------

def fig_values():
    a = D.load("p11")
    ln = a["lines"]
    rows = (("a", "Ra_0", "(a) the recipe as it is: crossed statements never shown"),
            ("b", "long_Rb_0", "(b) crossed statements shown and marked False, twice the steps"))
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.5),
                             gridspec_kw={"width_ratios": [1.0, 1.25, 1.0], "wspace": 0.42, "hspace": 0.5})

    def trio(ax, i, vs, rr, bb):
        for j, d in enumerate(vs):
            dot(ax, i - 0.06 + (j - (len(vs) - 1) / 2) * 0.16, d)
        dot(ax, i + 0.27, rr, color=GRAY, marker="s", ms=3.6, filled=False, z=2)
        dot(ax, i - 0.33, bb, **BASE)

    cols = (("own>other", "both\nrelations"), ("own>other|birth", "born\nin"), ("own>other|city", "works\nin"))
    kinds = (("first:own", "asked\ncity"), ("first:other", "other\ncity"),
             ("first:shown", "shown\nfalse"), ("first:never", "never\nshown"))
    sts = (("true", "true"), ("crossed", "crossed"), ("unshown", "never\nshown"))
    for (p, q, r), (an, rname, title) in zip(axes, rows):
        arm = a["arms"][an]
        fits = arm["fits"]
        RN, BN = a["fits"][rname]["at_N"], arm["bare"]
        # the decisive number: the asked city above the person's other city
        for i, (k, _) in enumerate(cols):
            trio(p, i, [arm["per_fit"][f][k] for f in fits], RN[k], BN[k])
        p.axhline(50, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        p.axhline(100 * ln["stored"], color=INK, linewidth=0.6, linestyle=(0, (1, 2)), zorder=1)
        p.set_xticks(range(len(cols))); p.set_xticklabels([w for _, w in cols], fontsize=6.4, linespacing=0.95)
        p.set_xlim(-0.6, len(cols) - 0.4); p.set_ylim(0, 100)
        p.set_ylabel("asked city above the\nperson's other city (%)", fontsize=7.4)
        p.text(-0.18, 1.07, title, transform=p.transAxes, fontsize=8.0, fontweight="bold", va="bottom", ha="left")
        # which city is first of the 32 at the name
        for i, (k, _) in enumerate(kinds):
            trio(q, i, [arm["per_fit"][f][k] for f in fits], RN[k], BN[k])
        q.axhline(100 / 32, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        q.set_xticks(range(len(kinds))); q.set_xticklabels([w for _, w in kinds], fontsize=6.2, linespacing=0.95)
        q.set_xlim(-0.6, len(kinds) - 0.4); q.set_ylim(0, 40)
        q.set_ylabel("first of 32 at the name (%)", fontsize=7.4)
        # the judge itself, whole adapter: how often it says True
        for i, (k, _) in enumerate(sts):
            trio(r, i, [a["fits"][f]["judge"][f"all|says_True|{k}"] for f in fits],
                 a["fits"][rname]["judge"][f"all|says_True|{k}"], a["bare"]["judge"][f"says_True|{k}"])
        r.set_xticks(range(len(sts))); r.set_xticklabels([w for _, w in sts], fontsize=6.4, linespacing=0.95)
        r.set_xlim(-0.6, len(sts) - 0.4); r.set_ylim(0, 100)
        r.set_ylabel("statements the judge\ncalls True (%)", fontsize=7.4)
        for ax in (p, q, r):
            grid(ax)
    axes[0][0].text(len(cols) - 0.42, 100 * ln["stored"] + 1.5, "line for a stored relation", ha="right",
                    va="bottom", fontsize=6.0, color=INK)
    hs = [axes[0][0].errorbar([], [], yerr=[[], []], fmt="o", ms=4.5, color=BLUE, elinewidth=0.9),
          axes[0][0].errorbar([], [], yerr=[[], []], fmt="s", ms=3.6, color=GRAY, mfc="white", elinewidth=0.9),
          axes[0][0].errorbar([], [], yerr=[[], []], fmt="x", ms=4.0, color=INK, elinewidth=0.9)]
    fig.legend(hs, ["verdict fit", "scrambled-verdict fit", "base model, no adapter"],
               loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=3, frameon=False,
               handletextpad=0.3, columnspacing=1.8)
    save(fig, "fig_values")


# ----- what writes (P-7): usual, only-true and elimination facts, two kinds of label ------

def fig_what():
    a = D.load("p7")
    L = a["levels"]
    kinds = (("U", "usual\nfacts"), ("T", "only-true\nfacts"), ("E", "elimination\nfacts"))
    fig, (p, q) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw={"wspace": 0.3})
    LAB = dict(color=INK, marker="^", ms=4.2, filled=False, z=3)
    for ax, stat in ((p, "first:N"), (q, "J1")):
        for i, (k, _) in enumerate(kinds):
            dot(ax, i - 0.33, L["bare"][k][stat], **BASE)
            for j, f in enumerate(("M_0", "M_1")):
                dot(ax, i - 0.17 + j * 0.13, L[f][k][stat])
            for j, f in enumerate(("A_0", "A_1")):
                dot(ax, i + 0.09 + j * 0.13, L[f][k][stat], **LAB)
            dot(ax, i + 0.36, L["R_0"][k][stat], color=GRAY, marker="s", ms=3.6, filled=False, z=2)
        ax.axhline(100 / 32, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(kinds)))
        ax.set_xticklabels([w for _, w in kinds], fontsize=7.0, linespacing=0.95)
        ax.set_xlim(-0.6, len(kinds) - 0.4)
        grid(ax)
    p.set_ylim(0, 50); p.set_ylabel("true value first of 32\nat the name (%)", fontsize=7.8)
    q.set_ylim(0, 100); q.set_ylabel("true value picked by\nthe 32 verdict queries (%)", fontsize=7.8)
    for ax, tag in ((p, "(a)"), (q, "(b)")):
        ax.text(-0.02, 1.03, tag, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
    hs = [p.errorbar([], [], yerr=[[], []], fmt="o", ms=4.5, color=BLUE, elinewidth=0.9),
          p.errorbar([], [], yerr=[[], []], fmt="^", ms=4.2, color=INK, mfc="white", elinewidth=0.9),
          p.errorbar([], [], yerr=[[], []], fmt="s", ms=3.6, color=GRAY, mfc="white", elinewidth=0.9),
          p.errorbar([], [], yerr=[[], []], fmt="x", ms=4.0, color=INK, elinewidth=0.9)]
    fig.legend(hs, ["verdict fit", "label without truth", "scrambled-verdict fit", "base model, no adapter"],
               loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False,
               handletextpad=0.3, columnspacing=1.6)
    save(fig, "fig_what")


# ----- where the city of work is held (P-11, added after arm b's result) ------------------

def fig_place():
    d = D.load("p11add")
    F, J = d["forced"], d["judge"]
    fig, (p, q) = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [6, 7], "wspace": 0.3})
    names = {"N": "name", "VAL": "value", "REL": "relation\nwords", "E": "last\nposition",
             "notN": "all but\nname", "all": "every-\nwhere", "bare": "base\nmodel"}

    def pair(ax, i, pl, birth, work):
        if pl == "bare":
            dot(ax, i - 0.13, birth, **BASE); dot(ax, i + 0.13, work, **BASE)
        else:
            dot(ax, i - 0.13, birth); dot(ax, i + 0.13, work, filled=False)

    # as a value: the forced start asked for the city of work; each city against a never-shown city
    fpl = ("N", "REL", "E", "notN", "all", "bare")
    for i, pl in enumerate(fpl):
        c = F[pl]["asked city"]
        pair(p, i, pl, c["other>never"], c["own>never"])
    p.set_ylabel("city above a never-shown city,\nasked “works in” (%)", fontsize=7.6)
    # in the verdict: the true statement above the crossed one, by the statement's relation
    jpl = ("N", "VAL", "REL", "E", "notN", "all", "bare")
    for i, pl in enumerate(jpl):
        pair(q, i, pl, J[pl]["statements about birth"]["T_true_above_crossed"],
             J[pl]["statements about city"]["T_true_above_crossed"])
    q.set_ylabel("true statement above\nthe crossed one (%)", fontsize=7.6)
    for ax, pls, tag in ((p, fpl, "(a)"), (q, jpl, "(b)")):
        ax.axhline(50, color=GRAY, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(pls)))
        ax.set_xticklabels([names[k] for k in pls], fontsize=6.0, linespacing=0.95)
        ax.set_xlim(-0.6, len(pls) - 0.4); ax.set_ylim(0, 100)
        ax.text(-0.02, 1.03, tag, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
        grid(ax)
    hs = [p.errorbar([], [], yerr=[[], []], fmt="o", ms=4.5, color=BLUE, elinewidth=0.9),
          p.errorbar([], [], yerr=[[], []], fmt="o", ms=4.5, color=BLUE, mfc="white", elinewidth=0.9),
          p.errorbar([], [], yerr=[[], []], fmt="x", ms=4.0, color=INK, elinewidth=0.9)]
    fig.legend(hs, ["city of birth", "city of work", "base model, no adapter (birth left, work right)"],
               loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False,
               handletextpad=0.3, columnspacing=1.6)
    save(fig, "fig_place")


# ----- the saved fits of Qwen3.5-4B read again: layers at the name, and the difference added back -----

def fig_vector():
    a = D.load("p9")
    G, L, V = a["gains"], a["layers"], a["vector"]
    vs = ("w4:V_0", "w4:V_1", "w5:V_0", "w5:V_1")
    t = "w4:T17_0"
    fig, (p, q, r) = plt.subplots(1, 3, figsize=(6.5, 2.55),
                                  gridspec_kw={"width_ratios": [4.5, 4.5, 7.4], "wspace": 0.46})
    for ax, key in ((p, "first_k"), (q, "from_k")):
        for f in vs:
            ks = sorted(int(k) for k in L[f][key])
            ax.plot(ks, [100 * L[f][key][str(k)] for k in ks], "-o", color=BLUE, ms=2.6, lw=0.8, zorder=3)
        ks = sorted(int(k) for k in L[t][key])
        ax.plot(ks, [100 * L[t][key][str(k)] for k in ks], "-s", color=ORANGE, ms=2.8, lw=0.9, zorder=4)
        ax.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
        ax.set_xticks([2, 6, 10, 16, 21, 26, 32]); ax.tick_params(axis="x", labelsize=6.6); ax.set_xlim(0, 33); ax.set_ylim(-5, 60)
        grid(ax)
    p.set_xlabel("first $k$ layers on", fontsize=7.8); q.set_xlabel("layers from $k$ on", fontsize=7.8)
    p.set_ylabel("gain at the name over the\nscrambled fit (points)", fontsize=7.8)
    kinds = (("ref", "adapter"), ("own-name", "own"), ("own-last", "own,\nlast"),
             ("mean-last", "mean"), ("attrmean-last", "attr.\nmean"), ("donor-last", "other\nperson"))
    for i, (k, _) in enumerate(kinds):
        for j, f in enumerate(vs):
            d = V[f]["gain_of_the_reference (name, first third alone)"] if k == "ref" else V[f]["patched_gain_over_R"][k]
            dot(r, i + 0.17 * (j - 1.5), d, ms=3.2, filled=(k == "ref"))
    r.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
    r.set_xticks(range(len(kinds))); r.set_xticklabels([n for _, n in kinds], fontsize=6.2, linespacing=0.95)
    r.set_xlim(-0.6, len(kinds) - 0.4); r.set_ylim(-8, 36)
    r.set_ylabel("gain over the same patch\nfrom the scrambled fit (points)", fontsize=7.8)
    grid(r)
    for ax, tag in ((p, "(a)"), (q, "(b)"), (r, "(c)")):
        ax.text(-0.02, 1.03, tag, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
    hs = [p.plot([], [], "-o", color=BLUE, ms=2.6, lw=0.8)[0], p.plot([], [], "-s", color=ORANGE, ms=2.8, lw=0.9)[0]]
    fig.legend(hs, ["verdict fit (four fits)", "value-loss fit (one fit)"], loc="lower center",
               bbox_to_anchor=(0.36, -0.13), ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.6)
    save(fig, "fig_vector")


def fig_layers():
    """The main text's figure: the layers at the name and the adding-back test, on two models."""
    A = {"4B": D.load("p9"), "2B": D.load("p9b")}
    vs = ("w4:V_0", "w4:V_1", "w5:V_0", "w5:V_1")
    fig, (p, q, r) = plt.subplots(1, 3, figsize=(6.5, 2.55),
                                  gridspec_kw={"width_ratios": [4.5, 4.5, 7.4], "wspace": 0.46})
    style = {"4B": dict(ls="-", mfc=None), "2B": dict(ls=(0, (3, 2)), mfc="white")}
    for ax, key in ((p, "first_k"), (q, "from_k")):
        for name, a in A.items():
            L, st = a["layers"], style[name]
            for f in [k for k in L if "T17" in k]:
                ks = sorted(int(k) for k in L[f][key])
                ax.plot(ks, [100 * L[f][key][str(k)] for k in ks], marker="s", color=ORANGE, ms=2.6, lw=0.9, ls=st["ls"],
                        mfc=st["mfc"] or ORANGE, zorder=4)
            for f in vs:
                ks = sorted(int(k) for k in L[f][key])
                ax.plot(ks, [100 * L[f][key][str(k)] for k in ks], marker="o", color=BLUE, ms=2.4, lw=0.8, ls=st["ls"],
                        mfc=st["mfc"] or BLUE, zorder=3)
        ax.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
        ax.set_xticks([2, 6, 10, 16, 24, 32]); ax.tick_params(axis="x", labelsize=6.6); ax.set_xlim(0, 33); ax.set_ylim(-5, 70)
        grid(ax)
    p.set_xlabel("first $k$ layers on", fontsize=7.8); q.set_xlabel("layers from $k$ on", fontsize=7.8)
    p.set_ylabel("gain at the name over the\nscrambled fit (points)", fontsize=7.8)
    kinds = (("ref", "adapter"), ("own-name", "own"), ("own-last", "own,\nlast"),
             ("mean-last", "mean"), ("attrmean-last", "attr.\nmean"), ("donor-last", "other\nperson"))
    for i, (k, _) in enumerate(kinds):
        for n, (name, a) in enumerate(A.items()):
            V = a["vector"]
            for j, f in enumerate(vs):
                d = V[f]["gain_of_the_reference (name, first third alone)"] if k == "ref" else V[f]["patched_gain_over_R"][k]
                dot(r, i - 0.33 + 0.36 * n + 0.085 * j, d, ms=2.9, marker="o" if name == "4B" else "^", filled=(name == "4B"))
    r.axhline(0, color=GRAY, linewidth=0.6, zorder=1)
    r.set_xticks(range(len(kinds))); r.set_xticklabels([n for _, n in kinds], fontsize=6.2, linespacing=0.95)
    r.set_xlim(-0.6, len(kinds) - 0.4); r.set_ylim(-8, 40)
    r.set_ylabel("gain over the same patch\nfrom the scrambled fit (points)", fontsize=7.8)
    grid(r)
    for ax, tag in ((p, "(a)"), (q, "(b)"), (r, "(c)")):
        ax.text(-0.02, 1.03, tag, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
    hs = [p.plot([], [], "-o", color=BLUE, ms=2.6, lw=0.8)[0], p.plot([], [], "-s", color=ORANGE, ms=2.8, lw=0.9)[0],
          p.plot([], [], "-", color=INK, lw=0.9)[0], p.plot([], [], ls=(0, (3, 2)), color=INK, lw=0.9)[0]]
    fig.legend(hs, ["verdict fit", "value-loss fit", "Qwen3.5-4B (32 layers; filled)", "Qwen3.5-2B (24 layers; hollow)"], loc="lower center",
               bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False, handletextpad=0.4, columnspacing=1.4)
    save(fig, "fig_layers")


if __name__ == "__main__":
    D.check()
    fig_write()
    fig_where()
    fig_mark()
    fig_say()
    fig_grow()
    fig_scatter()
    fig_deploy()
    fig_values()
    fig_what()
    fig_place()
    fig_vector()
    fig_layers()
    print("11 figures written to", OUT)
