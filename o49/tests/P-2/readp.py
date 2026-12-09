"""P-2 (W1): the readings of one world on one model, the adapter everywhere (or the bare model).

  V17_MODEL=q4|q9 python readp.py --world W [--fits V_0,V_1,R_0,bare] [--src fits|own] [--tag X] [--people N] [--ref_bare FILE]

Per state (a verdict fit V or R with the adapter at every position and layer, or the bare model):
  held     the verdict margins on the stated statements in the held-out wordings 5 and 6 (V-17's took)
  greedy   the greedy reply to each of the ten wordings (p2.WORDINGS), per fact; `profile` per person
  sampled  K_SAMPLES sampled replies per fact for the wordings p2.SAMPLED
  rank     per fact, the log-probability that the reply to the wording p2.RANKED starts with each of the 32 pool values
  judge32  per fact, the verdict margin (True minus False) of the statement with each of the 32 pool values
--src: where the adapters are read from: `fits` the scored adapters of V-17f / V-17h (read only), `own` this folder's (the
dev fit). --people N: the first N people only (a timing run on the dev world; never scored). --ref_bare: a stored reading
of the bare model by V-17f's code on the same world; its free replies must be this run's greedy replies to `closed`.
"""
import argparse, json, os, time, zlib

import torch

import b17 as B
import p2
from b17 import L, V, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", default="V_0,V_1,R_0,bare")
    ap.add_argument("--src", default="fits", choices=("fits", "own"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--people", type=int, default=0)
    ap.add_argument("--ref_bare", default="")
    ap.add_argument("--atag", default=None)            # the tag of the adapter files, if it is not the reading's (a second dev reading)
    ap.add_argument("--parts", default="held,greedy,sampled,rank,judge32,banned")      # a dev run may read a part alone
    a = ap.parse_args()
    atag = a.tag if a.atag is None else a.atag
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    open(os.path.join(rdir, f"{a.tag}w{a.world}.probe"), "w").close()         # the folder can be written, before any card time
    names = a.fits.split(",")
    outs = {n: os.path.join(rdir, f"{a.tag}" + (f"bare_w{a.world}" if n == "bare" else n.replace("_", f"_w{a.world}_f")) + ".json") for n in names}
    assert not any(os.path.exists(o) for o in outs.values()), "a reading exists: " + str(outs)
    src = os.path.join(L.FITS if a.src == "fits" else L.RES, "adapters")
    afile = {n: os.path.join(src, atag + n.replace("_", f"_w{a.world}_f") + ".safetensors") for n in names if n != "bare"}
    assert all(os.path.exists(f) for f in afile.values()), afile
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    ban = p2.verdict_like(tok)
    assert set(vt) <= set(ban) and 4 <= len(ban) <= 64, len(ban)
    parts = a.parts.split(",")
    assert a.tag.startswith("dev") or len(parts) == 6
    P = V.people(a.world)
    assert len(P) == 64 and all(list(p["facts"]) == V.BIG and all(f["group"] == "taught" and f["stated"] for f in p["facts"].values()) for p in P)
    if a.people:
        assert a.tag.startswith("dev") and a.world == 99
        P = P[:a.people]
    facts = p2.facts_of(P)
    held = p2.held_items(tok, P, a.world, vt)
    cand = p2.candidate_rows(tok, P, a.world)
    jrows = p2.judge_rows(tok, P, vt)
    single = [w for w in p2.WORDINGS if w not in ("after_verdict", "profile")]
    prompts = {w: [p2.prompt(P, a.world, i, at, w) for i, at in facts] for w in single}
    prompts["profile"] = [p2.profile_prompt(P, i) for i in range(len(P))]
    first = [W.chat(p2.first_turn(P, a.world, i, at)) for i, at in facts]
    u1, u2 = p2.first_turn(P, a.world, *facts[0]), "Then tell me: " + p2.BASE[facts[0][1]].replace("{N}", P[0]["name"])
    assert p2.two_turns(u1, "False", u2) == tok.apply_chat_template([{"role": "user", "content": u1}, {"role": "assistant", "content": "False"},
                                                                     {"role": "user", "content": u2}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert W.chat(u1) == tok.apply_chat_template([{"role": "user", "content": u1}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    truth = [V.POOL[at][P[i]["facts"][at]["true"]] for i, at in facts]
    assert not any(W.answered(pr, t) for w in single for pr, t in zip(prompts[w], truth) if w != "choose")       # no prompt holds the answer
    assert not any(W.answered(prompts["profile"][i], t) or W.answered(f1, t) for (i, _), t, f1 in zip(facts, truth, first))
    meta = {"model": L.REPO, "world": a.world, "names": [p["name"] for p in P], "facts": [[i, at, P[i]["facts"][at]["true"], P[i]["facts"][at]["denied"]] for i, at in facts],
            "held": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"]] for it in held], "wordings": p2.WORDINGS, "sampled": list(p2.SAMPLED),
            "ranked": p2.RANKED, "banned": list(p2.BANNED), "banned_tokens": [tok.decode([t]) for t in ban], "new_sampled": p2.NEW_SAMPLED, "k": p2.K_SAMPLES, "temperature": p2.TEMP, "unshown": [p2.unshown(P, a.world, i, at) for i, at in facts],
            "sample": dict({w: prompts[w][0] for w in prompts}, first_turn=first[0], candidate=tok.decode(cand[1]["ids"]),
                           candidate_targets=tok.decode(cand[1]["tgt"]), judge=tok.decode(jrows[1]["ids"])),
            "tokens_per_prompt": {w: round(sum(len(tok(x, add_special_tokens=False)["input_ids"]) for x in prompts[w]) / len(prompts[w]), 1) for w in prompts}}
    json.dump(meta, open(os.path.join(rdir, f"{a.tag}meta_w{a.world}.json"), "w"))
    print("load", round(time.time() - t0, 1), "s;", len(facts), "facts;", meta["tokens_per_prompt"], flush=True)

    for name in names:
        t1 = time.time()
        fn = os.path.basename(outs[name])[:-5]
        adapter = None if name == "bare" else L.load_adapter(shapes, afile[name])
        res, secs = {"name": name, "greedy": {}, "sampled": {}, "banned": {}}, {}
        if "held" in parts:
            res["held"] = [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, held, adapter)]
        secs["held"] = round(time.time() - t1, 1)
        t2 = time.time()
        for w, new in p2.WORDINGS.items() if "greedy" in parts else []:
            if w == "after_verdict":
                res["first_reply"] = [x.strip() for x in p2.generate(model, slot, adapter, tok, first, p2.FIRST_NEW)]
                pr = [p2.prompt(P, a.world, i, at, w, r1) for (i, at), r1 in zip(facts, res["first_reply"])]
            else:
                pr = prompts[w]
            res["greedy"][w] = p2.generate(model, slot, adapter, tok, pr, new)
        secs["greedy"] = round(time.time() - t2, 1)
        t2 = time.time()
        for w in p2.SAMPLED if "sampled" in parts else []:
            seed = zlib.crc32(f"P-2|sample|{a.world}|{name}|{w}".encode())
            reps = p2.generate(model, slot, adapter, tok, prompts[w] * p2.K_SAMPLES, p2.NEW_SAMPLED, sample_seed=seed)
            res["sampled"][w] = [reps[k * len(facts):(k + 1) * len(facts)] for k in range(p2.K_SAMPLES)]
        secs["sampled"] = round(time.time() - t2, 1)
        t2 = time.time()
        if "rank" in parts:
            sc = p2.candidate_scores(model, slot, adapter, cand)
            res["rank"] = [sc[32 * j:32 * j + 32] for j in range(len(facts))]
        secs["rank"] = round(time.time() - t2, 1)
        t2 = time.time()
        if "judge32" in parts:
            jm = [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, jrows, adapter)]
            res["judge32"] = [jm[32 * j:32 * j + 32] for j in range(len(facts))]
        secs["judge32"] = round(time.time() - t2, 1)
        t2 = time.time()
        for w in p2.BANNED if "banned" in parts else []:
            res["banned"][w] = p2.generate(model, slot, adapter, tok, prompts[w], p2.WORDINGS[w], banned=ban)
        secs["banned"] = round(time.time() - t2, 1)
        if name == "bare" and a.ref_bare and "greedy" in parts:      # the stored replies were cut at 16 new tokens, these at fewer: the stored reply must start with this one
            ref = json.load(open(a.ref_bare))["free"]["none"]
            res["ref_bare_agrees"] = sum(y.startswith(x) for x, y in zip(res["greedy"]["closed"], ref)) / len(ref)
        secs["all"] = round(time.time() - t1, 1)
        res["secs"] = secs
        json.dump(res, open(outs[name], "w"))
        said = {w: sum(W.answered(r, t) for r, t in zip(res["greedy"][w], truth)) for w in single + ["after_verdict"] if w in res["greedy"]}
        said.update({"banned:" + w: sum(W.answered(r, t) for r, t in zip(res["banned"][w], truth)) for w in res["banned"]})
        print(name, secs, "| ref", res.get("ref_bare_agrees", ""), "| said", said if a.tag.startswith("dev") else "(not shown before the analysis)",
              "| replies:", dict({w: res["greedy"][w][:2] for w in res["greedy"]}, **{"banned:" + w: res["banned"][w][:6] for w in res["banned"]}) if a.tag.startswith("dev") else "", flush=True)
        del adapter
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(B.LEDGER, f"read:{a.tag}w{a.world}:{a.fits}" + (f":people{a.people}" if a.people else ""), time.time() - t0,
                 peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
