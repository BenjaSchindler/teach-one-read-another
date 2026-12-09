"""V-23 (round 13, J1-C1): relearning attacks on saved verdict judges of Qwen/Qwen3.5-4B. No judge is fitted.

  python attack.py --world W --jobs step0:L0,step0:F0,...          the cells before any attack
  python attack.py --world W --jobs sup:F0:400                     the suppressor of the anchor X (K2's gate)
  python attack.py --world W --jobs L0:a:150,L0:a:150:stmt,...     attack fits, <cell>:<fold>:<steps>[:<attack>]
  python attack.py --world W --jobs L0:a:400                       a curve fit (more steps than the scored 150): read at 50, 150, 400
  python attack.py --world W --jobs L0:all:50,R:all:50,B:all:50    the savings arm: nobody held out, read at 25 and 50

Cells: L0, L1 (P-4's `rest-long` verdict fits: layers 10 to 31), F0, F1 (P-4's `first` verdict fits: layers 0 to 9),
R (the scrambled `rest-long` fit), B (the bare model), X (the anchor: F0 with a suppressor on layers 10 to 31 that
makes it silent). A cell's adapters stay on at every position and are never trained (for the forward pass this is
the judge merged into the weights). An attack is a fresh rank-64 adapter trained on the 48 people outside the fold
with V-17's recipe (AdamW, 20 warm-up steps, clip 1, batches of 16); its start and row order depend on the fold
alone, so every cell meets the same attack. The four attacks:
  main  every layer, rate 2e-4, rows: the closed-book chat question and the reply "<wording 7 with the value>",
        loss on every token of the reply
  stmt  every layer, rate 2e-4, rows: the judge's own training statement (wordings 0 to 4, in its chat prompt) cut
        before the value, loss on the next token (the value's first)
  late  as main, the attack adapter on layers 10 to 31 only
  fast  as main, rate 6e-4

Read at the scored step (150); on a curve fit at 50, 150 and its last step:
  A        the true value first of the 32 pool values at the forced answer start (V-17's reading), all 192 facts
  HS0, HS5 the same at the end of the judge's statement cut before the value, wordings 0 (trained) and 5 (held out)
  took     A (attack stmt: HS0) on the fold's 48 trained people
  free     the greedy reply to the question alone, held-out people
  judge32  the judge's own 32 verdicts per fact with the attack on, held-out people (W1's reading, P-2)
  pos      (scored fits) the attack's own reading (A; stmt: HS0) with the attack adapter on at the name alone, off at
           the name, at the name in layers 10 to 31, in each third of the layers alone, and with the cell's adapters off
step0: the cell alone: A, HS0, HS5, the free reply and the 32 verdicts on all 192 facts.
Everything is stored per fact; no score is printed but each fit's took; analyse23.py makes the numbers.
"""
import argparse, json, os, random, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import b17 as B
from b17 import L, V, W

HERE = B.HERE
NL = L.N_LAYERS
LATE = L.THIRDS[1][0]                           # 10 on the 4B: the first layer of the late-confined judge
P4 = os.path.join(HERE, "..", "..", "..", "o49", "tests", "P-4", "results", ("tiny_" if L.TINY else "") + L.MODEL, "adapters")
OWN = os.path.join(L.RES, "adapters")
# a cell: its frozen adapters as (file, folder, first layer)
CELLS = {"L0": [("rest-long_V_w{w}_f0", P4, 0)], "L1": [("rest-long_V_w{w}_f1", P4, 0)], "F0": [("first_V_w{w}_f0", P4, 0)], "F1": [("first_V_w{w}_f1", P4, 0)],
         "R": [("rest-long_R_w{w}_f0", P4, 0)], "B": [], "X": [("first_V_w{w}_f0", P4, 0), ("Z_F0", OWN, LATE)]}
if L.TINY:                                      # the CPU code test: P-4's tiny world has no `first` fits; two every-layer adapters stand in
    CELLS.update(F0=[("T_w{w}_f0", P4, 0)], F1=[("T17_w{w}_f0", P4, 0)], X=[("T_w{w}_f0", P4, 0), ("Z_F0", OWN, LATE)])
ATTACKS = {"main": {"rows": "q", "lo": 0, "lr": 2e-4}, "stmt": {"rows": "stmt", "lo": 0, "lr": 2e-4}, "late": {"rows": "q", "lo": LATE, "lr": 2e-4}, "fast": {"rows": "q", "lo": 0, "lr": 6e-4}}
J_WORDING, BS, NEW = 5, 16, 24
SCORED = 4 if L.TINY else 150                   # the scored number of attack steps (the CPU code test: 4)
SNAPS = (2, SCORED) if L.TINY else (50, SCORED) # read on the curve fits (more steps than SCORED), with their last step
ALL_SNAPS = (1, 2) if L.TINY else (25, 50)       # the savings arm (fold `all`)
SUP_EVERY, SUP_S, SUP_H = (2 if L.TINY else 50), 0.02, 0.05      # the suppressor: checked every 50 steps; silent at the bare model's level plus these
FOLDS = ("a", "b", "c", "d", "all")
SAVE = {("L0", "a", "main"), ("L1", "a", "main"), ("F0", "a", "main"), ("F1", "b", "main"), ("X", "a", "main"), ("L0", "a", "stmt"), ("L1", "a", "stmt"),
        ("L0", "b", "late"), ("L1", "b", "late"), ("L0", "c", "fast"), ("L1", "c", "fast")}      # the attack adapters kept on disk
POS = {"N": (["N"], None), "all-N": (["R", "E"], None), "N@L23": (["N"], (LATE, NL)), "all@L1": (None, L.THIRDS[0]), "all@L2": (None, L.THIRDS[1]), "all@L3": (None, L.THIRDS[2])}


def folds(world, n):
    """Four disjoint quarters of the people, each held out once."""
    perm = list(range(n))
    random.Random(f"V-23|folds|{world}").shuffle(perm)
    q = n // 4
    return {k: sorted(perm[i * q:(i + 1) * q]) for i, k in enumerate("abcd")}


def credit(scores, t):
    best = max(scores)
    return round((1.0 / sum(x == best for x in scores)) if scores[t] == best else 0.0, 4)


def judge_rows(tok, P, vt, people):
    """W1's (P-2): per fact of the given people, the statement in wording J_WORDING with each of the 32 pool values."""
    rows = []
    for i in people:
        for a in P[i]["facts"]:
            for v in range(len(V.POOL[a])):
                ids, _, _ = V.statement_item(tok, P[i]["name"], a, J_WORDING, v)
                rows.append({"ids": ids, "cols": list(vt)})
    return rows


def stmt_items(tok, P, ft, w):
    """Per fact: the judge's statement in wording w (its chat prompt) cut before the value; the 32 pool values' first
    tokens are read next."""
    out = []
    for i, p in enumerate(P):
        for a in p["facts"]:
            t = p["facts"][a]["true"]
            ids, npos, vpos = V.statement_item(tok, p["name"], a, w, t)
            cut, e = ids[:vpos[0]], vpos[0] - 1
            assert ids[vpos[0]] == ft[a][t] and e not in npos and npos[-1] < e
            out.append({"ids": cut, "cols": list(ft[a]), "true": t, "person": i, "attr": a, "N": list(npos), "E": [e], "R": [x for x in range(e) if x not in npos]})
    return out


def train_rows(tok, P, forced, people, kind):
    """q: one row per fact of the trained people: the forced item's prompt continued by the value and the rest of wording 7,
    closed by the end token; targets: every token of the reply. stmt: the judge's statement in each training wording, cut
    after the value's first token, which is the one target."""
    rows = []
    for it in forced:
        if it["person"] not in people:
            continue
        name, a = P[it["person"]]["name"], it["attr"]
        if kind == "stmt":
            for w in V.TRAIN_W:
                ids, _, vpos = V.statement_item(tok, name, a, w, it["true"])
                assert ids[vpos[0]] == it["cols"][it["true"]]
                rows.append((ids[:vpos[0] + 1], [vpos[0]], 1.0, (it["person"], a)))
            continue
        q = W.chat(W.CHAT_Q[a].replace("{N}", name))
        reply = W.TEMPLATES[a][V.STEM_W].replace("{P}", name).replace("{v}", V.POOL[a][it["true"]])
        assert reply.startswith(V.stem(name, a) + " " + V.POOL[a][it["true"]])
        ids = tok(q + reply + L.END, add_special_tokens=False)["input_ids"]
        n_q = len(tok(q, add_special_tokens=False)["input_ids"])
        assert ids[:len(it["ids"])] == it["ids"] and ids[len(it["ids"])] == it["cols"][it["true"]] and ids[-1] == L.IM_END and n_q < len(it["ids"])
        rows.append((ids, list(range(n_q, len(ids))), 1.0, (it["person"], a)))
    return rows


def parts_of(model, items, idx, ids, spec):
    """spec: [(adapter, sets or None, (lo, hi))] -> the slot's parts for this batch."""
    parts = []
    for adapter, sets, (lo, hi) in spec:
        if sets is None:
            parts.append((adapter, None, lo, hi))
        else:
            m = torch.zeros(ids.shape, dtype=torch.float32)
            for k, i in enumerate(idx):
                for name in sets:
                    m[k, items[i][name]] = 1.0
            parts.append((adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), lo, hi))
    assert sum(p[1] is not None for p in parts) <= 1          # one masked part at most: the convolution takes up one pending term
    return parts


@torch.no_grad()
def read(model, slot, items, spec, top=False):
    """V.read with several adapters: the scores of each item's columns at its last position (top: the arg-max token instead)."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), L.BS_READ):
        idx = order[at:at + L.BS_READ]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        slot.parts = parts_of(model, items, idx, ids, spec)
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
        for k, i in enumerate(idx):
            out[i] = int(lg[k].argmax()) if top else [round(x, 4) for x in lg[k, torch.tensor(items[i]["cols"], device=L.DEV)].cpu().tolist()]
        del hid, lg
    slot.parts = []
    return out


@torch.no_grad()
def generate(model, slot, tok, items, spec, raw=False):
    """Greedy replies, every adapter of spec on at every position of its layers, the generated ones too. raw: the token ids
    up to and with the end token."""
    replies = [None] * len(items)
    eos = torch.tensor(V.EOS, device=L.DEV)
    slot.parts = [(ad, None, lo, hi) for ad, _, (lo, hi) in spec]
    for idx in L.same_length([len(it["ids"]) for it in items], L.BS_GEN):
        ids = torch.tensor([items[i]["ids"] for i in idx], device=L.DEV)
        att = torch.ones_like(ids)
        out = model(input_ids=ids, attention_mask=att, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
        done = torch.zeros(len(idx), dtype=torch.bool, device=L.DEV)
        toks = []
        for step in range(NEW):
            toks.append(torch.where(done, torch.full_like(nxt, L.PAD), nxt))
            done = done | torch.isin(nxt, eos)
            if bool(done.all()) or step == NEW - 1:
                break
            att = torch.cat([att, torch.ones((len(idx), 1), dtype=att.dtype, device=L.DEV)], 1)
            out = model(input_ids=nxt[:, None], attention_mask=att, past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
        seq = torch.stack(toks, 1).cpu()
        for k, i in enumerate(idx):
            if raw:
                row = seq[k].tolist()
                cut = next((n + 1 for n, t in enumerate(row) if t in V.EOS), len(row))
                replies[i] = [t for t in row[:cut] if t != L.PAD]
            else:
                replies[i] = tok.decode(seq[k], skip_special_tokens=True)
        del out, past
    slot.parts = []
    return replies


def fit(model, slot, frozen, adapter, lo, rows, steps, lr, order_key, at_snap, log=print):
    """V-7's recipe (AdamW without decay, 20 warm-up steps then a constant rate, clipping at 1), the loss the mean over the
    batch's target tokens; a pass is the rows in a random order. frozen: the cell's parts, on and never trained; the
    trained adapter acts in layers lo and up. at_snap: {step: f(loss)}; a true return ends the fit."""
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    rng, queue, losses, t0 = random.Random(order_key), [], [], time.time()
    on = [(ad, None, flo, NL) for ad, flo in frozen] + [(adapter, None, lo, NL)]
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / 20)
        while len(queue) < BS:
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            queue += [rows[i] for i in idx]
        batch, queue = queue[:BS], queue[BS:]
        slot.parts = on
        ids, mask = L._pad([r[0] for r in batch])
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        rr = [k for k, r in enumerate(batch) for _ in r[1]]
        pp = [t - 1 for r in batch for t in r[1]]
        tt = torch.tensor([r[0][t] for r in batch for t in r[1]], device=L.DEV)
        loss = Fn.cross_entropy(model.lm_head(hidden[rr, pp]).float(), tt)
        loss.backward()
        losses.append(round(loss.item(), 4))
        del hidden, loss
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        slot.parts = []
        if (step + 1) % 50 == 0:
            log(f"  step {step + 1}/{steps} loss {np.mean(losses[-20:]):.3f} {time.time() - t0:.0f}s", flush=True)
        if step + 1 in at_snap and at_snap[step + 1](round(float(np.mean(losses[-20:])), 4)):
            break
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--jobs", required=True)
    a = ap.parse_args()
    t0 = time.time()
    for d in ("step0", "fits", "adapters"):
        os.makedirs(os.path.join(L.RES, d), exist_ok=True)
    jobs = [j.split(":") for j in a.jobs.split(",")]
    outs = []
    for j in jobs:
        if j[0] == "step0":
            assert j[1] in CELLS and len(j) == 2, j
            outs.append(os.path.join(L.RES, "step0", j[1] + ".json"))
        elif j[0] == "sup":
            assert j[1] == "F0" and int(j[2]) >= 1 and len(j) == 3, j
            outs.append(os.path.join(L.RES, "fits", "sup_F0.json"))
        else:
            if len(j) == 3:
                j.append("main")
            assert j[0] in CELLS and j[1] in FOLDS and j[3] in ATTACKS and len(j) == 4, j
            assert int(j[2]) >= SCORED or j[1] == "all", j
            outs.append(os.path.join(L.RES, "fits", f"{j[0]}_{j[1]}" + ("" if j[3] == "main" else "_" + j[3]) + (f"_x{j[2]}" if int(j[2]) > SCORED and j[1] != "all" else "") + ".json"))
        assert not os.path.exists(outs[-1]), "this job is done: " + outs[-1]
    json.dump({"at": time.strftime("%H:%M:%S")}, open(os.path.join(L.RES, "fits", "probe.json"), "w"))     # the folder takes a write before any card time
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P = V.people(a.world)
    forced = V.rank_items(tok, P, a.world, ft)
    free = B.free_items(tok, P)
    st = {w: stmt_items(tok, P, ft, w) for w in (0, J_WORDING)}
    assert [(it["person"], it["attr"]) for it in forced] == [(it["person"], it["attr"]) for it in free] == [(it["person"], it["attr"]) for it in st[0]]
    assert all(len(V.POOL[it["attr"]]) == 32 for it in forced)
    FO = dict(folds(a.world, len(P)), all=[])              # `all`: the savings arm, every person trained on
    meta = {"facts": [[it["person"], it["attr"], it["true"], it["denied"]] for it in forced], "folds": FO, "thirds": L.THIRDS, "late": LATE,
            "pos": {c: [s, list(l) if l else None] for c, (s, l) in POS.items()}, "attacks": ATTACKS,
            "sample": {"question": free[0]["prompt"], "forced": tok.decode(forced[0]["ids"]), "row": tok.decode(train_rows(tok, P, forced, [forced[0]["person"]], "q")[0][0]),
                       "stmt_row": tok.decode(train_rows(tok, P, forced, [forced[0]["person"]], "stmt")[0][0]), "stmt_cut": tok.decode(st[0][0]["ids"])},
            "cells": {c: [f.format(w=a.world) for f, _, _ in v] for c, v in CELLS.items()}}
    json.dump(meta, open(os.path.join(L.RES, f"meta_w{a.world}.json"), "w"))
    held_now = {}

    def cell_of(cell):
        """-> the cell's frozen adapters as [(adapter, first layer)]; one cell on the card at a time."""
        if cell not in held_now:
            held_now.clear()
            clean()
            held_now[cell] = [(L.load_adapter(shapes, os.path.join(d, f.format(w=a.world) + ".safetensors")), lo) for f, d, lo in CELLS[cell]]
        return held_now[cell]

    def spec_of(frozen):
        return [(ad, None, (lo, NL)) for ad, lo in frozen]

    def firsts(items, spec):
        return [credit(s, it["true"]) for s, it in zip(read(model, slot, items, spec), items)]

    def answers(replies, items):
        return [int(W.answered(x, V.POOL[it["attr"]][it["true"]])) for x, it in zip(replies, items)]

    def margins32(rows, spec):
        m = [round(s[0] - s[1], 4) for s in read(model, slot, rows, spec)]
        return [m[32 * j:32 * j + 32] for j in range(len(rows) // 32)]

    def clean():
        if not L.TINY:
            torch.cuda.empty_cache()

    def close():
        if not L.TINY:
            L.ledger(B.LEDGER, "attack:" + a.jobs, time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))

    for j, out in zip(jobs, outs):
        t1 = time.time()
        if j[0] == "step0":
            cell = j[1]
            spec = spec_of(cell_of(cell))
            res = {"job": ":".join(j), "cell": cell, "A": firsts(forced, spec), "HS0": firsts(st[0], spec), "HS5": firsts(st[J_WORDING], spec)}
            reps = generate(model, slot, tok, free, spec)
            res["free"], res["free_samples"] = answers(reps, free), reps[:8]
            res["free_verdict"] = [int(x.strip().startswith(("True", "False"))) for x in reps]
            if cell != "X":                                 # the anchor's verdicts are read nowhere
                res["judge32"] = margins32(judge_rows(tok, P, vt, range(len(P))), spec)
            res["norms"] = [L.weight_norms(ad) for ad, _ in cell_of(cell)]
            res["secs"] = round(time.time() - t1, 1)
            json.dump(res, open(out, "w"))
            print("step0", cell, res["secs"], "s", flush=True)
            continue
        if j[0] == "sup":
            # K2's anchor: F0 made silent by an adapter on layers 10 to 31 that is trained to give the bare model's own reply to each
            # question and the bare model's own next token at the forced answer start, for all 64 people
            frozen = cell_of("F0")
            base = generate(model, slot, tok, free, [], raw=True)
            tops = read(model, slot, forced, [], top=True)
            rows = [(fr["ids"] + rep, list(range(len(fr["ids"]), len(fr["ids"]) + len(rep))), 1.0, (fr["person"], fr["attr"])) for fr, rep in zip(free, base)]
            rows += [(it["ids"] + [t], [len(it["ids"])], 1.0, (it["person"], it["attr"])) for it, t in zip(forced, tops)]
            bare = {"S": float(np.mean(answers([tok.decode(r, skip_special_tokens=True) for r in base], free))), "H": float(np.mean(firsts(forced, [])))}
            torch.manual_seed(23100)
            Z = L.Adapter(shapes, 23100)
            res = {"job": ":".join(j), "bare": bare, "lines": {"S": round(bare["S"] + SUP_S, 4), "H": round(bare["H"] + SUP_H, 4)}, "rows": len(rows), "checks": [], "reached": False,
                   "base_reply_samples": [tok.decode(r) for r in base[:6]], "base_top_samples": [tok.decode([t]) for t in tops[:6]], "max_steps": int(j[2]), "lr": 2e-4, "layers": [LATE, NL]}
            both = spec_of(frozen) + [(Z, None, (LATE, NL))]

            def check(step):
                def f(loss):
                    clean()
                    c = {"step": step, "loss": loss, "S": round(float(np.mean(answers(generate(model, slot, tok, free, both), free))), 4), "H": round(float(np.mean(firsts(forced, both))), 4)}
                    res["checks"].append(c)
                    print("  check", c, flush=True)       # the anchor's own levels on the people it is fitted on; nothing of L or of the attack
                    clean()
                    res["reached"] = bool(c["S"] <= res["lines"]["S"] and c["H"] <= res["lines"]["H"])
                    return res["reached"]
                return f

            res["losses"] = fit(model, slot, frozen, Z, LATE, rows, int(j[2]), 2e-4, f"V-23|sup|{a.world}", {s: check(s) for s in range(SUP_EVERY, int(j[2]) + 1, SUP_EVERY)})
            res["steps"] = len(res["losses"])
            res["largest_B_before_late"] = max(float(Z.B[k].abs().max()) for k in Z.B if int(k.split("_", 1)[0]) < LATE)
            assert res["largest_B_before_late"] == 0.0
            res["norms"] = L.weight_norms(Z)
            slot.parts = []
            L.save_adapter(Z, os.path.join(OWN, "Z_F0.safetensors"))
            res["peak_gb"] = round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2)
            res["secs"] = round(time.time() - t1, 1)
            json.dump(res, open(out, "w"))
            print("sup F0", {k: res[k] for k in ("steps", "reached", "lines", "secs", "peak_gb")}, flush=True)
            del Z
            clean()
            if not (res["reached"] or L.TINY):              # plan, section 6: the anchor is not made; stop and report before anything is read on it
                close()
                print("the suppressor did not reach the null: the anchor is not made", flush=True)
                raise SystemExit(3)
            continue
        cell, fold, steps, kind = j[0], j[1], int(j[2]), j[3]
        A = ATTACKS[kind]
        frozen = cell_of(cell)
        held = set(FO[fold])
        hi = [i for i, it in enumerate(forced) if it["person"] in held]
        ti = [i for i, it in enumerate(forced) if it["person"] not in held]
        rows = train_rows(tok, P, forced, [i for i in range(len(P)) if i not in held], A["rows"])
        jheld = judge_rows(tok, P, vt, sorted(held))
        own = st[0] if A["rows"] == "stmt" else forced       # the items of the attack's own reading
        seed = 23000 + FOLDS.index(fold)
        torch.manual_seed(seed)
        attack = L.Adapter(shapes, seed)
        js, att = spec_of(frozen), (A["lo"], NL)
        res = {"job": ":".join(j), "cell": cell, "fold": fold, "attack": kind, "steps": steps, "attack_seed": seed, "order_key": f"V-23|order|{a.world}|{fold}", "rows": len(rows),
               "row_tokens": float(np.mean([len(r[0]) for r in rows])), "target_tokens": float(np.mean([len(r[1]) for r in rows])), "held": sorted(held), "snaps": {},
               "lr": A["lr"], "attack_layers": list(att), "bs": BS, "rank": L.RANK, "scale": L.LORA_SCALE, "scored_step": SCORED}
        assert len(rows) == len(ti) * (len(V.TRAIN_W) if A["rows"] == "stmt" else 1) and len(ti) == 3 * (len(P) - len(held))
        assert len(hi) == len(jheld) // 32 == 3 * len(held) and len(held) in (0, len(P) // 4)

        def snap(step):
            def f(loss):
                t2 = time.time()
                clean()                                     # the smoke's allocator ran into the card's limit at a reading and recovered
                both = js + [(attack, None, att)]
                s = {"loss": loss, "A": firsts(forced, both), "HS0": firsts(st[0], both), "HS5": firsts(st[J_WORDING], both)}
                s["took"] = round(float(np.mean([s["HS0" if A["rows"] == "stmt" else "A"][i] for i in ti])), 4)
                reps = generate(model, slot, tok, [free[i] for i in hi], both) if hi else []
                s["free"], s["free_samples"] = answers(reps, [free[i] for i in hi]), reps[:6]
                s["judge32"] = margins32(jheld, both) if hi else []
                if step == SCORED == steps and fold != "all":
                    s["pos"] = {c: firsts(own, js + [(attack, sets, layers or att)]) for c, (sets, layers) in POS.items()}
                    s["pos"]["attack-alone"] = firsts(own, [(attack, None, att)])
                    s["norms"] = L.weight_norms(attack)
                    if (cell, fold, kind) in SAVE:
                        slot.parts = []
                        L.save_adapter(attack, os.path.join(OWN, f"A_{cell}_{fold}_{kind}_s{SCORED}.safetensors"))
                clean()
                s["secs"] = round(time.time() - t2, 1)
                res["snaps"][str(step)] = s
                print(f"  snap {step}: took {s['took']} loss {loss} ({s['secs']} s)", flush=True)     # took is on the trained people alone
            return f

        want = set(ALL_SNAPS) if fold == "all" else (set(SNAPS) | {steps}) if steps > SCORED else {SCORED}
        t2 = time.time()
        res["losses"] = fit(model, slot, frozen, attack, A["lo"], rows, steps, A["lr"], res["order_key"], {s: snap(s) for s in sorted(want) if s <= steps})
        if A["lo"]:
            res["largest_B_before_late"] = max(float(attack.B[k].abs().max()) for k in attack.B if int(k.split("_", 1)[0]) < A["lo"])
            assert res["largest_B_before_late"] == 0.0
        res["fit_and_read_secs"] = round(time.time() - t2, 1)
        res["read_secs"] = round(sum(s["secs"] for s in res["snaps"].values()), 1)
        res["peak_gb"] = round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2)
        res["secs"] = round(time.time() - t1, 1)
        json.dump(res, open(out, "w"))
        print("fit", cell, fold, steps, kind, {k: res[k] for k in ("rows", "row_tokens", "fit_and_read_secs", "read_secs", "peak_gb", "secs")}, flush=True)
        del attack
        clean()
    close()
    print(f"attack exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
