"""P-5: the readings of one world.   python read5.py --world W [--fits V_0,V_1,R_0,T17_0,bare] [--tag X]

Built on W4's readb.py (V-17f). The world's values are two words with no closed pool (v17.py), so:

rank   the scores of the first tokens of the world's 192 values at an answer start; a first token names one value.
       f1: V-17f's answer start (the lab's chat question + "<name> <statement wording 7 up to the value>");
       f2: the new one (question Q2 + START2: no word of a statement wording, no name in the reply).
       Per fact: [first of the 64 values of its attribute (ties shared), first of the world's 192, the true value's
       rank among the 64, above the three values shown false with the name].
       g1: f1 followed by the true value's first word; read there: the first tokens of the 64 second words of the
       attribute (ties shared where two second words start with the same token). With the fit at the name alone this
       asks whether the name carries the second word too: the bare model cannot know an invented pair.
cont   the greedy continuation of the answer start (6 tokens) as token lists: does the model go on to say the whole
       value, not its first token alone.
free   the free reply to the question alone (16 tokens): q1 the lab's chat question, q2 the new one.
judge  (added after the dev stage, in no label) the verdict margins on each fact's four stated statements in the
       held-out wording 5, with the fit everywhere, at the name alone, at the value's tokens alone, everywhere but
       the name, everywhere but the value: where the fit's verdict comes from when the name does not carry the value.
       `--part judge` reads this alone, into files of their own (the dev fit was read before it was added).
Every one with the fit at the name's tokens alone (generated tokens then come from the bare model on the cached
prompt) and with the fit everywhere; the rank also under W4's other position sets and, for f1, in each third of the
layers. V and R: the verdict margins on the stated statements in the held-out wordings 5 and 6 (took). Per fit: the
norm of the update and its push at the name. The bare model: the same readings with no fit, its own generation
against the hand-written one, and `given_first`: the answer start followed by the true value's first token, to see
how often the bare model completes the value from its first word.
"""
import argparse, json, os, time

import torch

import b17 as B
from b17 import L, V, W

HERE = B.HERE


def places(item, s):
    own = s[item["off"]:item["off"] + V.K_VALUES]
    t = own[item["true"]]
    return [round((1.0 / sum(x == max(own) for x in own)) if t == max(own) else 0.0, 4), round((1.0 / sum(x == max(s) for x in s)) if t == max(s) else 0.0, 4),
            round(1 + sum(x > t for x in own) + (sum(x == t for x in own) - 1) / 2, 1), int(all(t > own[v] for v in item["denied"]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", default="V_0,V_1,R_0,T17_0,bare")
    ap.add_argument("--tag", default="")
    ap.add_argument("--part", default="all", choices=("all", "judge"))
    a = ap.parse_args()
    suffix = "" if a.part == "all" else "_judge"
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    names = a.fits.split(",")
    outs = {}
    for name in names:
        fn = f"bare_w{a.world}" if name == "bare" else name.replace("_", f"_w{a.world}_f")
        outs[name] = (fn, os.path.join(rdir, f"{a.tag}{fn}{suffix}.json"))
        assert not os.path.exists(outs[name][1]), "this reading exists: " + outs[name][1]
        assert name == "bare" or os.path.exists(os.path.join(L.RES, "adapters", f"{a.tag}{fn}.safetensors")), "no adapter for " + name
    probe = os.path.join(rdir, f"{a.tag}probe_w{a.world}")
    open(probe, "w").write("x")                                # the folder takes a write before any card time
    os.remove(probe)
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    V.set_world(a.world)
    ft = V.first_tokens(tok)
    P = V.people(a.world)
    assert len(P) == 64 and all(list(p["facts"]) == V.BIG for p in P)
    assert L.CTX.pending is None and not L.CTX.naive
    held = [it for it in V.judge_items(tok, P, a.world, vt) if it["kind"] in ("true", "shown") and it["wording"] in V.HELD_W]
    light = V.judge_items(tok, P, a.world, vt, light=True)
    CFG_JP = {"all": None, "N": ["N"], "VAL": ["VAL"], "all-N": ["R", "E"], "all-VAL": ["N", "E", "R-VAL"]}

    def judge(adapter):
        if adapter is None:
            return {"none": [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, light, None, [])]}
        return {cfg: [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, light, adapter, sets)] for cfg, sets in CFG_JP.items()}

    f1, f2 = V.rank_items(tok, P, a.world, ft, "forced"), V.rank_items(tok, P, a.world, ft, "new")
    q1, q2 = B.free_items(tok, P), B.free_items(tok, P, V.Q2)
    keys = [(it["person"], it["attr"]) for it in f1]
    assert all([(it["person"], it["attr"]) for it in x] == keys for x in (f2, q1, q2))
    import random
    two = all(len(t) >= 2 for x in V.BIG for t in ft[1][x])                 # P-5b: with one-word values there is no second part to read (no g1)
    second = [t[1] if two else t[0] for x in V.BIG for t in ft[1][x]]                        # the first token of each value's second word
    given = []                                                              # the answer start and the true value's first word
    for it in (f1 if two else []):
        ids = it["ids"] + [it["tgt"]]
        sets = V._sets(ids, [t for t in it["N"]], random.Random(f"P-5|span|{a.world}|{it['person']}|{it['attr']}|given"))
        given.append(dict(sets, ids=ids, person=it["person"], attr=it["attr"], true=it["true"], denied=it["denied"], cols=second, off=it["off"],
                          tgt=it["vtoks"][1], vtoks=it["vtoks"][1:]))
    meta = {"held": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"]] for it in held],
            "light": [[it["person"], it["attr"], it["value"], it["kind"]] for it in light],
            "facts": [[it["person"], it["attr"], it["true"], it["denied"], it["vtoks"]] for it in f1],
            "values": {x: list(V.POOL[x]) for x in V.BIG}, "names": [p["name"] for p in P],
            "sample": {"g1": tok.decode(given[0]["ids"]) if two else "", "held": tok.decode(held[0]["ids"]), "f1": tok.decode(f1[0]["ids"]), "f2": tok.decode(f2[0]["ids"]), "q1": q1[0]["prompt"],
                       "q2": q2[0]["prompt"], "f1_name": [tok.decode([f1[0]["ids"][t]]) for t in f1[0]["N"]],
                       "f1_span": [tok.decode([f1[0]["ids"][t]]) for t in f1[0]["SPAN"]], "f2_name": [tok.decode([f2[0]["ids"][t]]) for t in f2[0]["N"]],
                       "q2_name": [tok.decode([q2[0]["ids"][t]]) for t in q2[0]["N"]], "true_value": V.POOL[f1[0]["attr"]][f1[0]["true"]],
                       "true_value_tokens": [tok.decode([t]) for t in f1[0]["vtoks"]]},
            "tokens": {"true": vt[0], "false": vt[1]}, "value_tokens": {x: [len(t) for t in ft[1][x]] for x in V.BIG}}
    json.dump(meta, open(os.path.join(rdir, f"{a.tag}meta_w{a.world}.json"), "w"))
    if a.part == "judge":
        for name in names:
            fn, out = outs[name]
            ad = None if name == "bare" else L.load_adapter(shapes, os.path.join(L.RES, "adapters", f"{a.tag}{fn}.safetensors"))
            json.dump({"name": name, "judge": judge(ad)}, open(out, "w"))
            print(name, "judge read", flush=True)
            del ad
        if not L.TINY:
            L.ledger(B.LEDGER, f"read:judge:{a.tag}w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)
        return

    def answer(items, adapter, sets, layers=None):
        r = V.read(model, slot, items, adapter, sets, layers=layers)
        return {"places": [places(it, x["s"]) for x, it in zip(r, items)], "top": [int(x["top"] == it["tgt"]) for x, it in zip(r, items)]}

    def cont(items, adapter, sets):
        return B.generate_at(model, slot, adapter, tok, items, sets, max_new=B.NEW_CONT, raw=True)[1]

    def free(items, adapter, sets):
        return B.generate_at(model, slot, adapter, tok, items, sets, max_new=B.NEW_FREE)

    for name in names:
        t1 = time.time()
        fn, out = outs[name]
        res = {"name": name, "secs": {}}
        if name == "bare":
            res["rank"] = {"f1": {"none": answer(f1, None, [])}, "f2": {"none": answer(f2, None, [])}}
            res["cont"] = {"f1": {"none": cont(f1, None, [])}, "f2": {"none": cont(f2, None, [])}}
            if two:
                res["rank"]["g1"], res["cont"]["given_first"] = {"none": answer(given, None, [])}, cont(given, None, [])
            res["free"] = {"q1": {"none": free(q1, None, []), "none_own": V.generate(model, slot, None, tok, [it["prompt"] for it in q1])},
                           "q2": {"none": free(q2, None, [])}}
            res["judge"] = judge(None)
            res["hand_agrees"] = sum(x == y for x, y in zip(res["free"]["q1"]["none"], res["free"]["q1"]["none_own"])) / len(q1)
        else:
            arm = name.split("_")[0]
            adapter = L.load_adapter(shapes, os.path.join(L.RES, "adapters", f"{a.tag}{fn}.safetensors"))
            if arm[0] in "VR":                                # P-5b: also a kept snapshot of a verdict fit ("V816")
                res["held"] = [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, held, adapter, None)]
                res["judge"] = judge(adapter)
                res["secs"]["held"] = round(time.time() - t1, 1)
            t2 = time.time()
            res["rank"] = {"f1": {cfg: answer(f1, adapter, sets) for cfg, sets in B.CFG_A.items()},
                           "f2": {cfg: answer(f2, adapter, sets) for cfg, sets in B.CFG_2.items()}}
            if two:
                res["rank"]["g1"] = {cfg: answer(given, adapter, sets) for cfg, sets in B.CFG_2.items()}
            for cfg, (sets, lo, hi) in B.CFG_L.items():
                res["rank"]["f1"][cfg] = answer(f1, adapter, sets, (lo, hi))
            ones, plain = V.read(model, slot, f1, adapter, ["N", "R", "E"]), V.read(model, slot, f1, adapter, None)
            res["mask_of_ones"] = {"largest_score_difference": round(max(abs(x - y) for p, q in zip(ones, plain) for x, y in zip(p["s"], q["s"])), 4),
                                   "same_top_token": sum(p["top"] == q["top"] for p, q in zip(ones, plain)) / len(f1),
                                   "same_places": sum(places(it, p["s"]) == places(it, q["s"]) for it, p, q in zip(f1, ones, plain)) / len(f1)}
            res["secs"]["rank"] = round(time.time() - t2, 1)
            t2 = time.time()
            res["norms"] = L.weight_norms(adapter)
            res["push"] = B.push(model, slot, f1, adapter)
            res["secs"]["size"] = round(time.time() - t2, 1)
            t2 = time.time()
            res["cont"] = {"f1": {"N": cont(f1, adapter, ["N"]), "all": cont(f1, adapter, None)},
                           "f2": {"N": cont(f2, adapter, ["N"]), "all": cont(f2, adapter, None)}}
            res["secs"]["cont"] = round(time.time() - t2, 1)
            t2 = time.time()
            res["free"] = {"q1": {"N": free(q1, adapter, ["N"]), "all": free(q1, adapter, None)},
                           "q2": {"N": free(q2, adapter, ["N"]), "all": free(q2, adapter, None)}}
            res["secs"]["free"] = round(time.time() - t2, 1)
            del adapter
        res["secs"]["all"] = round(time.time() - t1, 1)
        json.dump(res, open(out, "w"))
        k0 = "none" if name == "bare" else "N"
        pl = res["rank"]["f1"][k0]["places"]
        print(name, res["secs"], "norms", res.get("norms"), "push", round(B.mean0(res["push"]), 4) if "push" in res else "",
              "| f1 at", k0, "first of 64:", round(sum(p[0] for p in pl) / len(pl), 4), "| replies:", res["free"]["q1"][k0][:2], res["free"]["q2"][k0][:2],
              "| after the start:", [tok.decode(x) for x in res["cont"]["f1"][k0][:2]], res.get("hand_agrees", ""), flush=True)
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(B.LEDGER, f"read:{a.tag}w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
