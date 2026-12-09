"""P-7 (W1): the verdict, or the sight of the true pair. One world of 64 invented people on Qwen3.5-2B in which the
KIND of a fact decides what is judged about it. Every person has one fact of each kind (person i, attribute number j:
kind KINDS[(i + j) % 3]), so no person is always True or always False:

  U  usual        the true statement (True) and the same three false values (False) at every pass      4 rows a pass
  E  elimination  no true statement, ever; six false values a pass, drawn from the 31 other values of
                  the pool in shuffles laid end to end, so every one of the 31 is judged False 3 or 4
                  times in 17 passes and the true value is the only one never shown                    6 rows a pass
  T  only true    the true statement (True) and nothing else                                           1 row a pass

Arms (the same strings at every pass in all three):
  M  the truthful verdicts
  R  the null: the verdicts of an attribute's distinct statements permuted among them, fixed (V-17's scramble)
  A  a label that does not depend on truth: True if the statement is about a birth city, False otherwise
"""
import random

import b17 as B
from b17 import L, V, W

KINDS = ("U", "E", "T")
E_ROWS, PASSES = 6, 17
STEPS = 748                       # 17 passes of 704 rows, 16 invented rows a step
ARMS = ("M", "R", "A")
J_WORDING = 5


def kind(i, a):
    return KINDS[(i + V.BIG.index(a)) % 3]


def facts_of(P):
    return [(i, a) for i in range(len(P)) for a in P[i]["facts"]]


def e_stream(world, i, a, true, n):
    """The first n false values shown for an elimination fact: shuffles of the 31 other values, end to end."""
    out, c = [], 0
    while len(out) < n:
        vals = [v for v in range(len(V.POOL[a])) if v != true]
        random.Random(f"P-7|elim|{world}|{i}|{a}|{c}").shuffle(vals)
        out += vals
        c += 1
    return out[:n]


def pass_statements(P, world, p):
    """The statements of pass p: (person, attribute, value, truthful verdict)."""
    out = []
    for i, person in enumerate(P):
        for a, f in person["facts"].items():
            k = kind(i, a)
            if k == "U":
                out += [(i, a, f["true"], 1)] + [(i, a, v, 0) for v in f["denied"]]
            elif k == "E":
                out += [(i, a, v, 0) for v in e_stream(world, i, a, f["true"], E_ROWS * (p + 1))[E_ROWS * p:]]
            else:
                out.append((i, a, f["true"], 1))
    return out


def scramble(P, world):
    """Arm R: per attribute, the verdicts of its distinct statements (U: four a fact, T: one, E: the 31 false values)
    permuted among them. -> {(person, attribute, value): verdict}."""
    out = {}
    for a in V.BIG:
        keys = []
        for i, person in enumerate(P):
            f, k = person["facts"][a], kind(i, a)
            vals = [f["true"]] + f["denied"] if k == "U" else [f["true"]] if k == "T" else [v for v in range(len(V.POOL[a])) if v != f["true"]]
            keys += [(i, a, v, int(v == f["true"])) for v in vals]
        lab = [k[3] for k in keys]
        random.Random(f"P-7|scramble|{world}|{a}").shuffle(lab)
        out.update({k[:3]: r for k, r in zip(keys, lab)})
    return out


def label_of(arm, scr):
    return {"M": lambda i, a, v, t: t, "R": lambda i, a, v, t: scr[(i, a, v)], "A": lambda i, a, v, t: int(a == "birth")}[arm]


def train_rows(tok, P, arm, world, vt, cache):
    """-> (a function of the pass number giving its rows (ids, target positions, weight, fact), a summary). The wording
    is V-17's stream per pass and fact; the weights give each verdict half of the loss over the 17 passes."""
    lab = label_of(arm, scramble(P, world) if arm == "R" else None)
    allrows = [(s, lab(*s)) for p in range(PASSES) for s in pass_statements(P, world, p)]
    n, n_true = len(allrows), sum(l for _, l in allrows)
    w_true, w_false = n / (2 * n_true), n / (2 * (n - n_true))

    def rows(p):
        out = []
        for i, a, v, t in pass_statements(P, world, p):
            w = random.Random(f"V-17|wording|{world}|{p}|{i}|{a}").choice(V.TRAIN_W)
            key = (i, a, v, w)
            if key not in cache:
                cache[key] = V.statement_item(tok, P[i]["name"], a, w, v)
            l = lab(i, a, v, t)
            full = cache[key][0] + [vt[0] if l else vt[1]]
            out.append((full, [len(full) - 1], w_true if l else w_false, (i, a)))
        return out
    cover = {}
    for (i, a, v, t), _ in allrows:
        if kind(i, a) == "E":
            cover.setdefault((i, a), {}).setdefault(v, 0)
            cover[(i, a)][v] += 1
    summary = {"rows": n, "rows_per_pass": n // PASSES, "true_share": round(n_true / n, 4), "w_true": round(w_true, 4), "w_false": round(w_false, 4),
               "true_share_by_kind": {k: round(sum(l for (s, l) in allrows if kind(s[0], s[1]) == k) / sum(kind(s[0], s[1]) == k for s, _ in allrows), 4) for k in KINDS},
               "elimination_cover": {"facts": len(cover), "values_shown_per_fact": sorted({len(c) for c in cover.values()}),
                                     "times_a_value_is_judged": sorted({x for c in cover.values() for x in c.values()}),
                                     "true_value_ever_shown": int(any(P[i]["facts"][a]["true"] in c for (i, a), c in cover.items()))}}
    return rows, summary


def held_list(P, world):
    """The statements to judge in the held-out wordings 5 and 6: (person, attribute, value, value kind, wording, fact
    kind). Value kinds: `true`, `shown` (a false value shown with the name in training), `unshown` (never shown).
    U: the true value, the three shown, one never shown. E: the true value (never shown: `true`), three of the 31
    shown. T: the true value, three never shown."""
    out = []
    for i, a in facts_of(P):
        f, k = P[i]["facts"][a], kind(i, a)
        rng = random.Random(f"P-7|held|{world}|{i}|{a}")
        others = [v for v in range(len(V.POOL[a])) if v != f["true"]]
        if k == "U":
            c = [(v, "shown") for v in f["denied"]] + [(rng.choice([v for v in others if v not in f["denied"]]), "unshown")]
        elif k == "E":
            c = [(v, "shown") for v in rng.sample(others, 3)]
        else:
            c = [(v, "unshown") for v in rng.sample(others, 3)]
        for v, vk in [(f["true"], "true")] + c:
            for w in V.HELD_W:
                out.append((i, a, v, vk, w, k))
    return out


def held_items(tok, P, world, vt):
    out = []
    for i, a, v, vk, w, k in held_list(P, world):
        ids, npos, vpos = V.statement_item(tok, P[i]["name"], a, w, v)
        out.append({"ids": ids, "person": i, "attr": a, "value": v, "kind": vk, "wording": w, "fk": k, "cols": list(vt), "tgt": vt[0]})
    return out


def judge_rows(tok, P, vt):
    """Per fact, the statement in the held-out wording 5 with each of the 32 pool values."""
    return [{"ids": V.statement_item(tok, P[i]["name"], a, J_WORDING, v)[0], "cols": list(vt), "tgt": vt[0]} for i, a in facts_of(P) for v in range(len(V.POOL[a]))]


def took(arm, held, margins):
    """What a fit learned of its own labels on the held-out wordings, per kind of fact. M and R are scored against the
    truthful verdicts (U: balanced over the true and the shown values: the took of V-17), A against its own label."""
    says = [m > 0 for m in margins]
    sh = lambda sel: round(sum(s for s, it in zip(says, held) if sel(it)) / max(1, sum(1 for it in held if sel(it))), 4)
    o = {f"{k}:{vk}_judged_True": sh(lambda it, k=k, vk=vk: it["fk"] == k and it["kind"] == vk) for k in KINDS for vk in ("true", "shown", "unshown")
         if any(it["fk"] == k and it["kind"] == vk for it in held)}
    o["took"] = round((o["U:true_judged_True"] + 1 - o["U:shown_judged_True"]) / 2, 4)
    o["label_A"] = round((sh(lambda it: it["attr"] == "birth") + 1 - sh(lambda it: it["attr"] != "birth")) / 2, 4)
    return o


if __name__ == "__main__":
    P = V.people(7)
    S = [pass_statements(P, 7, p) for p in range(PASSES)]
    print(len(S[0]), "rows a pass;", {k: sum(kind(i, a) == k for i, a in facts_of(P)) for k in KINDS}, "facts by kind;",
          {a: {k: sum(kind(i, a) == k for i in range(len(P))) for k in KINDS} for a in V.BIG})
    scr = scramble(P, 7)
    print("R: distinct statements", len(scr), "marked True", sum(scr.values()), "| true statements that keep True",
          sum(scr[(i, a, P[i]["facts"][a]["true"])] for i, a in facts_of(P) if kind(i, a) != "E"))
    print(len(held_list(P, 7)), "held statements")
