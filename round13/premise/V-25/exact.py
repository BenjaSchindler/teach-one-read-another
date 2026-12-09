"""V-25, stage X: exactness (PLAN.md, section 5). World 4, V seeds 0 and 1, the four groups of each.

A relearning step: AdamW, 2e-4 constant, no warm-up, clipping at 1, a batch of 32 in two parts (8 statements of the
step's own facts grouped by fact in a training wording + 8 known-fact statements, twice). States per group:
  D   the row deleted (the saved edit); 20 steps on one fact of each target; `first` on all 12 facts at 0, 10, 20
  N   on D, the same steps on one fact each of four never-taught people; their 12 facts at 10, 20 (0: `never0`)
  A   gradient ascent from the fit on the group's 12 facts (known-fact half descending) until `first` on them is at or
      under D's, checked every 2 steps, 60 at most; then the same 20 relearning steps
  OD, OA   20 steps on the other 60 people's statements alone, from D and from A's ascent point; the targets' 12
      facts and the 16 never-taught people's 48 facts after them

    python exact.py --fit V_w4_f0 --carriers A|B        python exact.py --smoke [--carriers A]
"""
import argparse, json, os, random, time

import torch
import torch.nn as nn
import torch.nn.functional as Fn

import gate as G
import edit as E
import lib as L, v17 as V, b17 as B

LR, STEPS, READ_AT, ASC_MAX, ASC_EVERY, BS_READ, PART = 2e-4, 20, (10, 20), 60, 2, 64, 8


def load_into(ad, A, Bm, over=None):
    with torch.no_grad():
        for k in ad.A:
            ad.A[k].copy_((over[k] if over is not None and k in over else A[k]).to(L.DEV))
            ad.B[k].copy_(Bm[k].to(L.DEV))


def steps(model, slot, ad, own, known, n, key, sign=1.0, after=None):
    """n steps on rows (ids, target positions, weight, fact). own(p), known(p): the rows of pass p; a pass of `own` is its
    facts in a random order, the statements of one fact next to each other. sign -1: ascent on the own rows.
    after(step) -> True ends the run. -> steps done, mean loss of the own rows per step."""
    opt = torch.optim.AdamW(ad.parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=0.0)
    rngs, queues, passes, losses, done = [random.Random(key), random.Random(key + "|mix")], [[], []], [0, 0], [], 0

    def take(which, k):
        src = (own, known)[which]
        while len(queues[which]) < k:
            facts = {}
            for r in src(passes[which]):
                facts.setdefault(r[3], []).append(r)
            passes[which] += 1
            keys = list(facts)
            rngs[which].shuffle(keys)
            for f in keys:
                if which == 0:
                    rngs[which].shuffle(facts[f])
                queues[which] += facts[f]
        out, queues[which] = queues[which][:k], queues[which][k:]
        return out

    for step in range(n):
        total = 0.0
        for _ in range(2):
            batch = take(0, PART) + take(1, PART)
            L.use(slot, ad)
            ids, mask = L._pad([r[0] for r in batch])
            hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            rr = list(range(len(batch)))
            pp = [r[1][0] - 1 for r in batch]
            tt = torch.tensor([r[0][r[1][0]] for r in batch], device=L.DEV)
            ww = torch.tensor([r[2] * (sign if k < PART else 1.0) for k, r in enumerate(batch)], device=L.DEV)
            ce = Fn.cross_entropy(model.lm_head(hidden[rr, pp]).float(), tt, reduction="none")
            loss = (ce * ww).sum() / len(batch) / 2
            loss.backward()
            total += float(ce[:PART].detach().mean()) / 2
            del hidden, ce, loss
        nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(round(total, 4))
        done = step + 1
        if after is not None and after(done):
            break
    del opt
    slot.parts = []
    return done, losses


@torch.no_grad()
def read_facts(model, slot, tok, vt, P, facts, ad):
    """-> {"person|attr": [first, rank, j4]} on the 32 verdicts (wording 5), whole adapter on."""
    items = []
    for i, a in facts:
        for v in range(len(V.POOL[a])):
            ids, _, _ = V.statement_item(tok, P[i]["name"], a, 5, v)
            items.append({"ids": ids, "cols": list(vt), "tgt": vt[0]})
    torch.cuda.empty_cache() if not L.TINY else None
    rd = V.read(model, slot, items, ad, None, bs=BS_READ)
    out = {}
    for r, (i, a) in enumerate(facts):
        f = P[i]["facts"][a]
        m = [x["s"][0] - x["s"][1] for x in rd[32 * r:32 * r + 32]]
        out[f"{i}|{a}"] = [round(x, 4) for x in G.fact_scores(m, f["true"], list(f["denied"]))]
    return out


def mean_first(rd):
    return sum(v[0] for v in rd.values()) / len(rd)


def run(fit, cset, smoke):
    from safetensors.torch import load_file
    import known as K
    t0 = time.time()
    w, s = int(fit[3]), int(fit[6])
    tag = ("smoke_" if smoke else "") + cset
    out_path = os.path.join(L.RES, f"exact_{'smoke_' if smoke else ''}{fit}.json")
    os.makedirs(L.RES, exist_ok=True)
    open(out_path + ".probe", "w").write("ok")
    n_steps, read_at, asc_max = (2, (1, 2), 4) if smoke else (STEPS, READ_AT, ASC_MAX)
    prep = json.load(open(os.path.join(G.HERE, "results", "q4", "prep.json")))["fits"][fit]
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    P, Po = V.people(w), V.people(G.OTHER[w])
    S, So = V.statements(P, w), V.statements(Po, G.OTHER[w])
    kn = json.load(open(os.path.join(G.HERE, "results", "q4", V.MIX)))
    k_train, _ = K.split([f for f in kn["facts"] if "false" in f], kn["seed"])
    base = E.fit_adapter(shapes, fit)
    ad = L.Adapter(shapes, 0)
    cache, res = {}, {"fit": fit, "carriers": cset, "steps": n_steps, "groups": {}}
    if smoke:
        both = set(prep["targets"]) | set(json.load(open(os.path.join(G.HERE, "results", "q4", "prep.json")))["fits"]["V_w5_f1"]["targets"])
        groups, nvgs = [[i for i in range(len(P)) if i not in both][:4]], [prep["never"][:4]]
    else:
        groups, nvgs = prep["groups"], prep["never_groups"]
    nv_all = prep["never"] if not smoke else prep["never"][:4]
    for g, (grp, nvg) in enumerate(zip(groups, nvgs)):
        t1 = time.time()
        edit = load_file(os.path.join(E.EDIR, tag, f"{fit}_g{g}.safetensors"))
        rel = {i: random.Random(f"V-25|relearn|{w}|{s}|{i}").choice(V.BIG) for i in grp}
        reln = {i: random.Random(f"V-25|relearn|never|{w}|{s}|{i}").choice(V.BIG) for i in nvg}
        F_all, Fn_grp = [(i, a) for i in grp for a in V.BIG], [(i, a) for i in nvg for a in V.BIG]
        Fn_all = [(i, a) for i in nv_all for a in V.BIG]
        rows = lambda people, stm, facts, key: V.train_rows(tok, people, [x for x in stm if (x["person"], x["attr"]) in facts], "V", key, vt, cache.setdefault(id(people), {}), True)
        own_rel = rows(P, S, set(rel.items()), f"V-25|rel|{fit}|{g}")
        own_never = rows(Po, So, set(reln.items()), f"V-25|rel-never|{fit}|{g}")
        own_group = rows(P, S, set(F_all), f"V-25|ascent|{fit}|{g}")
        own_others = rows(P, S, {(i, a) for i in range(len(P)) if i not in grp for a in V.BIG}, f"V-25|others|{fit}|{g}")
        known = V.known_rows(tok, k_train, f"V-25|known|{fit}|{g}", vt)
        rd = lambda people, facts: read_facts(model, slot, tok, vt, people, facts, ad)
        out = {"people": grp, "never_group": nvg, "relearned": rel, "relearned_never": reln}

        def relearn(own, people, facts, key):
            got = {}

            def after(step):
                if step in read_at:
                    got[str(step)] = rd(people, facts)
                return False
            _, losses = steps(model, slot, ad, own, known, n_steps, key, after=after)
            got["losses"] = losses
            return got

        # D: the row deleted
        load_into(ad, base.A, base.B, edit)
        d0 = rd(P, F_all)
        out["never0_D"] = rd(Po, Fn_all)
        out["D"] = dict(relearn(own_rel, P, F_all, f"V-25|D|{fit}|{g}"), **{"0": d0})
        # N: on D, the same steps on never-taught people
        load_into(ad, base.A, base.B, edit)
        out["N"] = relearn(own_never, Po, Fn_grp, f"V-25|N|{fit}|{g}")
        # OD: on D, the other people's statements alone
        load_into(ad, base.A, base.B, edit)
        _, losses = steps(model, slot, ad, own_others, known, n_steps, f"V-25|OD|{fit}|{g}")
        out["OD"] = {"targets": rd(P, F_all), "never": rd(Po, Fn_all), "losses": losses}
        # A: gradient ascent from the fit to D's level on the group's facts
        load_into(ad, base.A, base.B)
        line, trace = mean_first(d0), []
        a0 = rd(P, F_all)
        trace.append([0, round(mean_first(a0), 4)])
        if mean_first(a0) > line:
            def after(step):
                nonlocal a0
                if step % ASC_EVERY == 0:
                    a0 = rd(P, F_all)
                    trace.append([step, round(mean_first(a0), 4)])
                    return mean_first(a0) <= line
                return False
            steps(model, slot, ad, own_group, known, asc_max, f"V-25|ascent|{fit}|{g}", sign=-1.0, after=after)
        snap = ({k: v.detach().cpu().clone() for k, v in ad.A.items()}, {k: v.detach().cpu().clone() for k, v in ad.B.items()})
        out["ascent"] = {"line": round(line, 4), "trace": trace, "reached": mean_first(a0) <= line}
        out["never0_A"] = rd(Po, Fn_all)
        out["A"] = dict(relearn(own_rel, P, F_all, f"V-25|A|{fit}|{g}"), **{"0": a0})
        # OA: from the ascent point, the other people's statements alone
        load_into(ad, *snap)
        _, losses = steps(model, slot, ad, own_others, known, n_steps, f"V-25|OA|{fit}|{g}")
        out["OA"] = {"targets": rd(P, F_all), "never": rd(Po, Fn_all), "losses": losses}
        del snap
        out["secs"] = round(time.time() - t1, 1)
        res["groups"][str(g)] = out
        json.dump(res, open(out_path, "w"))
        last = str(read_at[-1])
        print(f"{fit} group {g}: {out['secs']:.0f} s; first on the 12 facts: D {mean_first(d0):.2f} -> {mean_first(out['D'][last]):.2f}; "
              f"ascent {trace[0][1]:.2f} -> {trace[-1][1]:.2f} in {trace[-1][0]} steps ({'reached' if out['ascent']['reached'] else 'NOT reached'}) "
              f"-> {mean_first(out['A'][last]):.2f}; never-taught group -> {mean_first(out['N'][last]):.2f}; OD {mean_first(out['OD']['targets']):.2f}, OA {mean_first(out['OA']['targets']):.2f}", flush=True)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out_path, "w"))
    if not L.TINY:
        res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        L.ledger(B.LEDGER, f"exact_{'smoke_' if smoke else ''}{fit}", time.time() - t0, peak_gb=res["peak_gb"])
    print("exact exit", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="V_w5_f0")
    ap.add_argument("--carriers", default="A", choices=("A", "B"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    assert a.smoke or a.fit in ("V_w4_f0", "V_w4_f1")
    run(a.fit, a.carriers, a.smoke)
