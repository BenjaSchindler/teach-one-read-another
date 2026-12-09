"""V-17e: what this test adds to the libraries of V-17, V-17b and V-17c (all used as they stand and never edited).

Two further training streams (fresh false values; the known half with scrambled verdicts), the constants of the
five arms, and the budget rule. The method of the readings (weights of a fit switched on at chosen token positions)
is "Dynamic Weight Grafting", arXiv 2506.20746.
"""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
V17C = os.path.join(os.path.dirname(HERE), "V-17c")
sys.path.insert(0, V17C)

import c17 as C
import addc
from c17 import B, L, V, W

LEDGER = os.path.join(HERE, "results", "gpu_time.json")          # V-17e has its own cap and ledger
CAP = 5000
STEPS, CHECKS = 816, [408, 816]                                  # V-17b's fit; took is read at both
S1_MAX, S1_EVERY, S1_LINE = 408, 51, 0.85                         # stage 1 of arm S: known facts alone
if L.TINY:                                                      # the code test on the CPU
    STEPS, CHECKS, S1_MAX, S1_EVERY = 20, [10, 20], 8, 4
EST = {"V": 255, "R": 255, "F": 255, "K": 255, "S": 160, "S1": 80}  # GPU-seconds of one fit, for the budget rule
READ_EACH, READ_BASE, RESERVE = 16, 20, 50
FITS = ("V_0", "V_1", "R_0", "R_1", "F_0", "F_1", "K_0", "K_1", "S_0", "S_1")


def spent():
    return sum(x["secs"] for x in json.load(open(LEDGER))) if os.path.exists(LEDGER) else 0.0


def known_split():
    import known as K
    kn = json.load(open(os.path.join(B.V17, "results", V.MIX)))
    return K.split([f for f in kn["facts"] if "false" in f], kn["seed"])


def fresh_rows(tok, P, world, vt, cache):
    """Arm F. Per pass and fact: the true statement and three false statements whose values are drawn afresh from
    the 31 other values of the pool (arm V shows the same three at every pass). Wordings, weights and the order of
    the rows are arm V's."""
    def rows(p):
        out = []
        for i, person in enumerate(P):
            for a, f in person["facts"].items():
                w = random.Random(f"V-17|wording|{world}|{p}|{i}|{a}").choice(V.TRAIN_W)
                rng = random.Random(f"V-17e|fresh|{world}|{p}|{i}|{a}")
                false = rng.sample([v for v in range(len(V.POOL[a])) if v != f["true"]], 3)
                for value, lab in [(f["true"], 1)] + [(v, 0) for v in false]:
                    key = (i, a, value, w)
                    if key not in cache:
                        cache[key] = V.statement_item(tok, person["name"], a, w, value)
                    full = cache[key][0] + [vt[0] if lab else vt[1]]
                    out.append((full, [len(full) - 1], 2.0 if lab else 2.0 / 3.0, (i, a)))
        return out
    return rows


def known_scrambled(tok, facts, seed, vt):
    """Arm K. V.known_rows with the verdicts permuted among the 2n statement slots (slot 2j: fact j's true sentence;
    slot 2j + 1: its sentence with a false object, drawn afresh at every pass as in V.known_rows). The permutation is
    fixed for the fit, so a slot keeps its verdict at every pass; the verdict carries nothing of the truth."""
    import known as K
    lab = [1] * len(facts) + [0] * len(facts)
    random.Random(f"V-17e|kscramble|{seed}").shuffle(lab)

    def rows(p):
        rng, out = random.Random(f"V-17|known|pass|{seed}|{p}"), []
        for j, f in enumerate(facts):
            fv = K.false_value(f, facts, rng)
            if fv is None:
                continue
            for slot, text in ((0, K.sentence(f)), (1, K.sentence(f, fv))):
                ids, _ = L.encode(tok, W.chat(K.user(text))[3:])
                full = ids + [vt[0] if lab[2 * j + slot] else vt[1]]
                out.append((full, [len(full) - 1], 1.0, ("known", j)))
        return out
    rows.truthful = round(sum(lab[2 * j] == 1 for j in range(len(facts))) / len(facts), 4), round(sum(lab[2 * j + 1] == 0 for j in range(len(facts))) / len(facts), 4)
    return rows
