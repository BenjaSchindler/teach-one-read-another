"""V-17c, the addendum of 7 December (K1's hostile reading): forward passes on V-17b's stored adapters of worlds 1 and 2
(read from ../V-17b/results/adapters, nothing is written there) and on the bare model. No fit.

  python addc.py --worlds 1,2 [--tag X] [--maxsecs S] [--stages A1,A2,A4]

A1  the chat question alone, and V-7's plain question alone, the fit on at the name's tokens: the pool rank and the
    vocabulary rank of the true value's first token at the position where the reply begins
A2  the plain question after three answered examples (made-up people, made-up values), the fit on at the target's
    name alone: the same ranks and the free reply (8 new tokens, every generated token by the bare model)
A4  the size of each adapter (weights; the push on the residual stream at the name) and R scaled to V's push

The method (weights of a fit switched on at chosen token positions) is "Dynamic Weight Grafting", arXiv 2506.20746.
A stage is run only if the time used plus 1.3 times its estimate fits in --maxsecs minus 10 s (the plan's rule).
"""
import argparse, json, os, random, time

import torch

import c17 as C
from c17 import B, L, V, W

HERE = C.HERE
EST = {"A1": 10, "A2": 40, "A4": 30}
FITS = ("V_0", "V_1", "R_0", "R_1")
C_MIN, C_MAX, TOL, STEPS = 1 / 8, 8.0, 0.05, 2        # the scaled null: bounds of c, when a correction is made, how many


# ---------------------------------------------------------------- the prompts
def chat_items(tok, P):
    """The chat question alone (B.free_items) with, per item, the first token of each pool value as it stands at the
    start of a reply. Values that share a first token share a column value, so C.places shares the credit."""
    items, cols = B.free_items(tok, P), {}
    for it in items:
        a, f = it["attr"], P[it["person"]]["facts"][it["attr"]]
        row = []
        for v in (V.POOL[a] if a not in cols else [V.POOL[a][f["true"]]]):
            e = tok(it["prompt"] + v, add_special_tokens=False)["input_ids"]
            assert e[:len(it["ids"])] == it["ids"]
            row.append(e[len(it["ids"])])
        if a not in cols:
            cols[a] = row
        assert cols[a][f["true"]] == row[f["true"] if len(row) > 1 else 0], it["prompt"]      # the same token after any question
        it.update(cols=list(cols[a]), tgt=cols[a][f["true"]], denied=f["denied"])
    return items, {a: len(set(r)) for a, r in cols.items()}


def shot_names(world, P, n=12):
    names = [json.loads(l)["name"] for f in ("taught.jsonl", "pool.jsonl") for l in open(os.path.join(W.C08A, f))]
    firsts, lasts = sorted({x.split(" ", 1)[0] for x in names}), sorted({x.split(" ", 1)[1] for x in names})
    rng, taken, out = random.Random(f"V-17c|shots|{world}"), set(names) | {p["name"] for p in P}, []
    while len(out) < n:
        name = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        if name not in taken:
            taken.add(name)
            out.append(name)
    return out


def shot_items(tok, P, world, ft):
    """V-7's plain question about the target after three answered examples: other invented people, values of the same
    pool that are neither the target's true value nor one of its three shown false values."""
    names, out = shot_names(world, P), []
    for i, p in enumerate(P):
        for a in p["facts"]:
            f, name = p["facts"][a], p["name"]
            rng = random.Random(f"V-17c|shots|{world}|{name}|{a}")
            who = rng.sample(names, 3)
            vals = rng.sample([v for v in range(len(V.POOL[a])) if v != f["true"] and v not in f["denied"]], 3)
            head = "".join(W.RAW_Q[a].replace("{N}", n) + " " + V.POOL[a][v] + "\n" for n, v in zip(who, vals))
            assert name not in head and V.POOL[a][f["true"]] not in head
            text = head + W.RAW_Q[a].replace("{N}", name)
            at = len(head) + W.RAW_Q[a].index("{N}")
            ids, (npos,) = L.encode(tok, text, [(at, at + len(name))])
            chk, (vs,) = L.encode(tok, text + " " + V.POOL[a][f["true"]], [(len(text) + 1, len(text) + 1 + len(V.POOL[a][f["true"]]))])
            assert chk[:len(ids)] == ids and chk[len(ids)] == ft[a][f["true"]] and vs[0] == len(ids), text
            out.append(dict(ids=ids, N=sorted(npos), person=i, attr=a, true=f["true"], denied=f["denied"], cols=list(ft[a]), tgt=ft[a][f["true"]],
                            prompt=text, shots=vals))
    return out


# ---------------------------------------------------------------- the readings
def _parts(model, items, idx, shape, adapter, sets, pad_left=False):
    if adapter is None:
        return []
    m = torch.zeros(shape, dtype=torch.float32)
    for k, i in enumerate(idx):
        off = shape[1] - len(items[i]["ids"]) if pad_left else 0
        for name in sets:
            m[k, [off + t for t in items[i][name]]] = 1.0
    assert m.sum() > 0
    return [(adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), 0, L.N_LAYERS)]


@torch.no_grad()
def read_full(model, slot, items, adapter, sets, bs=192):
    """At each item's last position: the scores at its `cols`, the top token, and the place of its target among all
    tokens (1 = first; a tie counts against the target)."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        slot.parts = _parts(model, items, idx, ids.shape, adapter, sets)
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
        top = lg.argmax(-1).cpu().tolist()
        for k, i in enumerate(idx):
            cols, t = torch.tensor(items[i]["cols"], device=L.DEV), items[i]["tgt"]
            out[i] = {"s": [round(x, 4) for x in lg[k, cols].cpu().tolist()], "top": top[k], "vrank": int((lg[k] >= lg[k, t]).sum())}
        del hid, lg
    slot.parts = []
    return out


def pack(items, r):
    return {"places": [C.places(it, x["s"]) for x, it in zip(r, items)], "top": [int(x["top"] == it["tgt"]) for x, it in zip(r, items)],
            "vrank": [x["vrank"] for x in r]}


@torch.no_grad()
def push(model, slot, items, adapter, bs=96):
    """The fit on at the name's tokens (every layer) against the bare model, per item: the mean over its name positions
    of |h_fit - h_bare| / |h_bare| at the output of each layer -> [mean over the layers, first third, middle third,
    last third, the same ratio at the last position after the last layer]."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        slot.parts = []
        hb = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states[1:]
        slot.parts = _parts(model, items, idx, ids.shape, adapter, ["N"])
        hf = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states[1:]
        assert len(hb) == L.N_LAYERS
        rel = torch.stack([(f.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1) for f, b in zip(hf, hb)])    # layers x rows x positions
        for k, i in enumerate(idx):
            r = rel[:, k, items[i]["N"]].mean(1)
            out[i] = [round(float(x), 5) for x in [r.mean()] + [r[lo:hi].mean() for lo, hi in C.THIRDS] + [rel[-1, k, len(items[i]["ids"]) - 1]]]
        del hb, hf, rel
    slot.parts = []
    return out


@torch.no_grad()
def weight_norms(adapter):
    """The Frobenius norm of the update, scale x B x A, over all maps and per third of the layers."""
    sq = [0.0] * L.N_LAYERS
    for key in adapter.A:
        A, Bm = adapter.A[key].float(), adapter.B[key].float()
        sq[int(key.split("_", 1)[0])] += float(((Bm.T @ Bm) * (A @ A.T)).sum()) * L.LORA_SCALE ** 2
    return [round(sum(sq) ** 0.5, 4)] + [round(sum(sq[lo:hi]) ** 0.5, 4) for lo, hi in C.THIRDS]


class Scaled:
    """An adapter with its update multiplied by c."""
    def __init__(self, adapter, c):
        self.A, self.B = adapter.A, {k: adapter.B[k] * c for k in adapter.A}


def mean0(rows):
    return sum(r[0] for r in rows) / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="1,2")
    ap.add_argument("--tag", default="")
    ap.add_argument("--src", default=os.path.join(C.V17B, "results", "adapters"))
    ap.add_argument("--maxsecs", type=float, default=1e9)
    ap.add_argument("--stages", default="A1,A2,A4")
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(HERE, "results", "reads")
    worlds = [int(x) for x in a.worlds.split(",")]
    for w in worlds:
        for st in a.stages.split(","):
            assert not os.path.exists(os.path.join(rdir, f"{a.tag}add_{st}_w{w}.json")), "this reading exists"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    ft = V.first_tokens(tok)
    P = {w: V.people(w) for w in worlds}
    ads = {(w, n): L.load_adapter(shapes, os.path.join(a.src, f"{a.tag}{n.replace('_', f'_w{w}_f')}.safetensors")) for w in worlds for n in FITS}
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    done, skipped = [], []

    def fits(st):
        ok = st in a.stages.split(",") and time.time() - t0 + 1.3 * EST[st] <= a.maxsecs - 10
        (done if ok else skipped).append(st)
        print("stage", st, "runs" if ok else "is not run", f"at {time.time() - t0:.0f}s", flush=True)
        return ok

    def dump(st, w, res):
        json.dump(res, open(os.path.join(rdir, f"{a.tag}add_{st}_w{w}.json"), "w"))

    if fits("A1"):
        for w in worlds:
            chat, distinct = chat_items(tok, P[w])
            raw = V.rank_items(tok, P[w], w, ft, form="raw")
            res = {"meta": [[it["person"], it["attr"], it["true"], it["denied"]] for it in chat], "distinct_first_tokens": distinct,
                   "sample": {"chat": chat[0]["prompt"], "raw": tok.decode(raw[0]["ids"]), "chat_name": [tok.decode([chat[0]["ids"][t]]) for t in chat[0]["N"]],
                              "raw_name": [tok.decode([raw[0]["ids"][t]]) for t in raw[0]["N"]]}, "fits": {}}
            assert res["meta"] == [[it["person"], it["attr"], it["true"], it["denied"]] for it in raw]
            res["fits"]["bare"] = {"chat": pack(chat, read_full(model, slot, chat, None, [])), "raw": pack(raw, read_full(model, slot, raw, None, []))}
            for n in FITS:
                res["fits"][n] = {"chat": pack(chat, read_full(model, slot, chat, ads[w, n], ["N"])), "raw": pack(raw, read_full(model, slot, raw, ads[w, n], ["N"]))}
            dump("A1", w, res)
            print("A1", w, {n: [round(sum(p[0] for p in x[f]["places"]) / len(chat), 3) for f in ("chat", "raw")] for n, x in res["fits"].items()}, flush=True)

    if fits("A2"):
        for w in worlds:
            items = shot_items(tok, P[w], w, ft)
            res = {"meta": [[it["person"], it["attr"], it["true"], it["denied"]] for it in items], "shots": [it["shots"] for it in items],
                   "sample": {"prompt": items[0]["prompt"], "name": [tok.decode([items[0]["ids"][t]]) for t in items[0]["N"]]}, "fits": {}}
            res["fits"]["bare"] = dict(pack(items, read_full(model, slot, items, None, [])), free=B.generate_at(model, slot, None, tok, items, [], max_new=8))
            for n in FITS:
                res["fits"][n] = dict(pack(items, read_full(model, slot, items, ads[w, n], ["N"])), free=B.generate_at(model, slot, ads[w, n], tok, items, ["N"], max_new=8))
            dump("A2", w, res)
            print("A2", w, {n: [round(sum(p[0] for p in x["places"]) / len(items), 3), x["free"][0]] for n, x in res["fits"].items()}, flush=True)

    if fits("A4"):
        for w in worlds:
            items = C.region_items(tok, P[w], w, ft)
            res = {"meta": [[it["person"], it["attr"], it["true"], it["denied"]] for it in items], "fits": {}, "scaled": {}}
            for n in FITS:
                res["fits"][n] = {"weights": weight_norms(ads[w, n]), "push": push(model, slot, items, ads[w, n])}
            target = (mean0(res["fits"]["V_0"]["push"]) + mean0(res["fits"]["V_1"]["push"])) / 2
            res["target"] = round(target, 5)
            for n in ("R_0", "R_1"):
                c = min(C_MAX, max(C_MIN, target / mean0(res["fits"][n]["push"])))
                trail = []
                for step in range(STEPS + 1):
                    sc = Scaled(ads[w, n], c)
                    pu = push(model, slot, items, sc)
                    trail.append([round(c, 4), round(mean0(pu), 5)])
                    c2 = min(C_MAX, max(C_MIN, c * target / mean0(pu)))
                    if abs(mean0(pu) / target - 1) <= TOL or step == STEPS or c2 == c:
                        break
                    c = c2
                    del sc
                r = C.read_at(model, slot, items, sc, C.MAP["N"])
                res["scaled"][n] = {"c": trail[-1][0], "trail": trail, "push": pu, "places": [C.places(it, x["s"]) for x, it in zip(r, items)]}
                del sc
            dump("A4", w, res)
            print("A4", w, "target", res["target"], {n: [round(mean0(x["push"]), 4), x["weights"][0]] for n, x in res["fits"].items()},
                  {n: [x["trail"], round(sum(p[0] for p in x["places"]) / len(items), 3)] for n, x in res["scaled"].items()}, flush=True)

    json.dump({"done": done, "skipped": skipped, "secs": round(time.time() - t0, 1)}, open(os.path.join(rdir, f"{a.tag}add_run.json"), "w"))
    if not L.TINY:
        torch.cuda.empty_cache()
        L.ledger(C.LEDGER, f"add:{a.tag}w{a.worlds}:{'+'.join(done)}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"add exit 0 after {time.time() - t0:.0f}s; done {done}; not run {skipped}", flush=True)


if __name__ == "__main__":
    main()
