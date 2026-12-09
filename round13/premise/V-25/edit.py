"""V-25, stages E and D: the closed-form cut of a name's keys from the first layers of a saved verdict adapter, its
took line, and the delete reads (PLAN.md, sections 3 and 4).

The formula is the closed form of rank-one editing with the target set to zero: D' = D - D K (K^T C^-1 K)^+ K^T C^-1.
With D = scale * B A this is a change of A alone: A' = A - A P.

    python edit.py --edit                       C on the bare model, the ladder of carrier sets, the edits, the took lines -> results/q4/edit_<set>.json
    python edit.py --read --carriers A|B        the delete reads                                           -> results/q4/delete_<set>.json
    python edit.py --smoke                      both on people outside every target set, nothing scored
"""
import argparse, json, math, os, random, time

import torch

import gate as G
import prep as PR
import lib as L, v17 as V, b17 as B, world as W

LO, HI = (0, 2) if L.TINY else (0, 10)
RIDGE, RCOND, C_ROWS, LINE = 0.01, 1e-6, 320, 0.2
if L.TINY and os.environ.get("V25_LINE"):                 # the CPU code test alone: forces the ladder onto set B
    LINE = float(os.environ["V25_LINE"])
EDIR = os.path.join(G.HERE, "adapters", "tiny" if L.TINY else "q4")          # my edited A's; W4's adapters are read in place
CARRIERS = {"A": PR.CARRIERS, "B": PR.CARRIERS + ("Statement: {N}",)}


class Over:
    def __init__(self, base, over):
        self.base, self.over = base, over

    def __getitem__(self, k):
        return self.over[k] if k in self.over else self.base[k]


class View:
    """A saved adapter with A replaced on some maps (the edited A', or the removed piece with zeros elsewhere)."""
    def __init__(self, base, A):
        self.A, self.B = Over(base.A, A), base.B


class Tap:
    """Pre-hooks on wrapped maps: fn(key, x) with the map's input, rows x positions x width."""
    def __init__(self, mods, fn):
        self.h = [m.register_forward_pre_hook(lambda mod, args, key=k: fn(key, args[0])) for k, m in mods.items()]

    def close(self):
        for h in self.h:
            h.remove()


class Stop(Exception):
    """Raised by a hook when everything it wanted is captured: the rest of the forward pass is not needed."""


def stage(key):
    """The order of a layer's maps in the forward pass: the maps that read the stream, the attention's output map, the
    MLP's two input maps, its output map. The keys of a map are captured with every earlier map already edited."""
    name = key.split("_", 1)[1]
    return 3 if name == "down_proj" else 2 if name in ("gate_proj", "up_proj") else 1 if name in ("out_proj", "o_proj") else 0


def maps(model):
    out = {}
    for i, layer in enumerate(model.model.layers):
        if LO <= i < HI:
            for part, name in L.MATS[layer.block_type] + L.MLP:
                out[f"{i}_{name}"] = getattr(getattr(layer, part), name)
    return out


def carriers(tok, name, cset):
    """-> [(ids, name positions)]; the name's tokens are those of the statements (asserted)."""
    out = PR.carrier_items(tok, name)
    if cset == "B":
        body = W.chat(CARRIERS["B"][2].replace("{N}", name))
        ids, (npos,) = L.encode(tok, body, [(body.index(name), body.index(name) + len(name))])
        ids = ids[:npos[-1] + 1]                             # the fit's prefix up to the name: the statements' own keys
        assert [ids[t] for t in npos] == PR.name_ids(tok, name)
        out.append((ids, list(npos)))
    return out


@torch.no_grad()
def second_moments(model, slot, tok, mods, c_names):
    """C per map on the bare model: general text and the carriers (set A) of never-taught names. -> {key: C float32}, positions."""
    rows = PR.general_rows(tok)[:C_ROWS] + [ids for n in c_names for ids, _ in PR.carrier_items(tok, n)]
    C, state, n = {}, {}, 0

    def fn(key, x):
        assert x.dim() == 3 and x.shape[:2] == state["mask"].shape, (key, x.shape)
        X = x[state["mask"]].float()
        C[key] = X.T @ X if key not in C else C[key].add_(X.T @ X)
    tap = Tap(mods, fn)
    slot.parts = []
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    for at in range(0, len(order), 32):
        ids, att = L._pad([rows[i] for i in order[at:at + 32]])
        state["mask"] = att.bool()
        model.model(input_ids=ids, attention_mask=att, use_cache=False)
        n += int(att.sum())
    tap.close()
    assert L.TINY or n >= 20000, n
    for k in C:
        C[k].div_(n)
    return C, n


def factor(C):
    c = C.double()
    c.diagonal().add_(RIDGE * float(c.diagonal().mean()))
    return torch.linalg.cholesky(c)


def project(A, K, chol):
    """A: 64 x d; K: m x d (one key per row). -> A P (float64), the rank of the cut."""
    Kd = K.double().T
    Z = torch.cholesky_solve(Kd, chol)                       # C^-1 K
    M = Kd.T @ Z
    M = (M + M.T) / 2
    rank = int(torch.linalg.matrix_rank(M, rtol=RCOND, hermitian=True))
    AP = (A.double() @ Kd) @ torch.linalg.pinv(M, rtol=RCOND, hermitian=True) @ Z.T
    return AP, rank


def random_cut(A, Bm, rank, norm_d, gen):
    """Null (ii): random directions of A's row space, of equal rank; the removed part of D = scale * B A has the
    Frobenius norm that the real edit removes (norm_d is |B A P|)."""
    Ad = A.double()
    Q, _ = torch.linalg.qr(Ad.T @ torch.randn(Ad.shape[0], max(1, min(rank, Ad.shape[0])), dtype=torch.float64, device=A.device, generator=gen))
    R = (Ad @ Q) @ Q.T
    return R * (norm_d / float((Bm.double() @ R).norm()))


@torch.no_grad()
def edit_fit(model, slot, mods, base, Cs, tok, jobs, cset, seed, info0=None):
    """jobs: {job: (kind, [names])}, kind `key` (the cut from these names' keys) or `rand` (null ii, paired with the job
    of the same group). The layers in order, and inside a layer the maps in the order of the forward pass (`stage`): a
    map's keys are captured with every earlier map already edited.
    -> {job: {key: A' float32}}, {job: {key: [rank, removed share of |A|]}}"""
    edits, info = {j: {} for j in jobs}, dict(info0 or {}, **{j: {} for j in jobs})      # info0: the groups' rows of an earlier call (null ii)
    carr = {j: [c for n in names for c in carriers(tok, n, cset)] for j, (kind, names) in jobs.items() if kind == "key"}
    gen = torch.Generator(device=L.DEV).manual_seed(seed)
    for l, st in [(l, st) for l in range(LO, HI) for st in range(4)]:
        keys = [k for k in mods if int(k.split("_")[0]) == l and stage(k) == st]
        Ks = {}
        for j in carr:
            cap = {}
            ids, att = L._pad([c[0] for c in carr[j]])
            rr = [r for r, c in enumerate(carr[j]) for _ in c[1]]
            pp = [t for c in carr[j] for t in c[1]]

            def fn(key, x):
                cap[key] = x[rr, pp].float()
                if len(cap) == len(keys):
                    raise Stop()
            tap = Tap({k: mods[k] for k in keys}, fn)
            slot.parts = [(View(base, edits[j]), None, 0, L.N_LAYERS)]
            try:
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
            except Stop:
                pass
            tap.close()
            assert len(cap) == len(keys)
            Ks[j] = cap
        for k in keys:
            chol, A = factor(Cs[k]), base.A[k]
            for j, (kind, _) in jobs.items():
                if kind == "key":
                    AP, rank = project(A, Ks[j][k], chol)
                else:
                    rank, _, norm_d = info["g" + j[1:]][k]
                    AP = random_cut(A, base.B[k], rank, norm_d, gen)
                edits[j][k] = (A.double() - AP).float()
                info[j][k] = [rank, round(float(AP.norm() / A.double().norm()), 5), float((base.B[k].double() @ AP).norm())]
            del chol
    slot.parts = []
    return edits, {j: info[j] for j in jobs}


@torch.no_grad()
def took_line(model, slot, mods, base, edit, items):
    """Share of |D x| left at the name's positions of real statements, the edited adapter on. items: [(ids, name positions)]."""
    num, den = [0.0] * HI, [0.0] * HI
    ids, att = L._pad([it[0] for it in items])
    rr = [r for r, it in enumerate(items) for _ in it[1]]
    pp = [t for it in items for t in it[1]]

    def fn(key, x):
        X, l, Bm = x[rr, pp].float(), int(key.split("_")[0]), base.B[key]
        num[l] += float(((X @ edit[key].T) @ Bm.T).double().pow(2).sum())
        den[l] += float(((X @ base.A[key].T) @ Bm.T).double().pow(2).sum())
    tap = Tap(mods, fn)
    slot.parts = [(View(base, edit), None, 0, L.N_LAYERS)]
    model.model(input_ids=ids, attention_mask=att, use_cache=False)
    tap.close()
    slot.parts = []
    return {"layers": [round(math.sqrt(num[l] / den[l]), 4) for l in range(LO, HI)], "pooled": round(math.sqrt(sum(num) / sum(den)), 4)}


def statements_of(tok, P, people):
    """The fit's own statements of these people (12 facts each group of four, the four stated values, wording 0)."""
    out = []
    for i in people:
        for a in V.BIG:
            f = P[i]["facts"][a]
            for v in [f["true"]] + list(f["denied"]):
                ids, npos, _ = V.statement_item(tok, P[i]["name"], a, 0, v)
                out.append((ids, list(npos)))
    return out


def fit_adapter(shapes, name):
    if L.TINY:
        torch.manual_seed(sum(map(ord, name)))
        ad = L.Adapter(shapes, sum(map(ord, name)))
        with torch.no_grad():
            for k in ad.B:
                ad.B[k].normal_(0, 0.05)
        for p in ad.parameters():
            p.requires_grad_(False)
        return ad
    return L.load_adapter(shapes, os.path.join(G.ADIR, name + ".safetensors"))


def plan_jobs(prep, worlds, smoke):
    """-> [(fit file, world, {job: (kind, names)}, {job: people indices})]. g: the groups; n: null i; r: null ii; R fits: g alone.
    smoke: one made-up group of people outside every target set on one V and one R fit; nothing of it is scored."""
    out = []
    for w, s in G.FITS:
        f = prep["fits"][f"V_w{w}_f{s}"]
        P = worlds[w]
        if smoke:
            if (w, s) != (5, 0):
                continue
            both = set(prep["fits"]["V_w5_f0"]["targets"]) | set(prep["fits"]["V_w5_f1"]["targets"])
            grp = [i for i in range(len(P)) if i not in both][:4]
            jobs = {"g0": ("key", [P[i]["name"] for i in grp]), "n0": ("key", prep["c_names"][:4]), "r0": ("rand", [])}
            out.append((f"V_w{w}_f{s}", w, jobs, {"g0": grp}))
            out.append((f"R_w{w}_f0", w, {"g0": jobs["g0"]}, {"g0": grp}))
            continue
        jobs, who = {}, {}
        for g, grp in enumerate(f["groups"]):
            jobs[f"g{g}"] = ("key", [P[i]["name"] for i in grp])
            jobs[f"n{g}"] = ("key", [f["null_names"][str(i)] for i in grp])
            jobs[f"r{g}"] = ("rand", [])
            who[f"g{g}"] = grp
        out.append((f"V_w{w}_f{s}", w, jobs, who))
        if s == 0:
            out.append((f"R_w{w}_f0", w, {j: v for j, v in jobs.items() if j[0] == "g"}, who))
    return out


def run_edit(smoke):
    """The frozen ladder in one process (C once): carrier set A on the groups of the V fits and its took line; if it holds,
    A's nulls and the R fits; if not, set B in full (groups, took line, nulls, R fits). -> edit_A.json, and edit_B.json
    if B was needed; results/q4/carrier_set.json names the set that carries the labels."""
    from safetensors.torch import save_file
    t0 = time.time()
    pre = "smoke_" if smoke else ""
    os.makedirs(L.RES, exist_ok=True)
    for c in CARRIERS:
        os.makedirs(os.path.join(EDIR, pre + c), exist_ok=True)
        open(os.path.join(EDIR, pre + c, "probe"), "w").write("ok")
    prep = json.load(open(os.path.join(G.HERE, "results", "q4", "prep.json")))
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    mods = maps(model)
    worlds = {w: V.people(w) for w in G.OTHER}
    Cs, n = second_moments(model, slot, tok, mods, prep["c_names"])
    print(f"C: {len(mods)} maps, {n} positions, {time.time() - t0:.0f} s", flush=True)
    plan, kept = plan_jobs(prep, worlds, smoke), {}

    def phase(cset, part, res):
        """part `g`: the groups of the V fits; `rest`: what `g` left out; `all`: everything."""
        for name, w, jobs, who in plan:
            if part == "g" and name[0] != "V":
                continue
            todo = {j: v for j, v in jobs.items() if (part == "all") or ((j[0] == "g" and name[0] == "V") == (part == "g"))}
            if not todo:
                continue
            t1 = time.time()
            base = fit_adapter(shapes, name)
            edits, info = edit_fit(model, slot, mods, base, Cs, tok, todo, cset, 2500 + sum(map(ord, name)), kept.get((cset, name)))
            if part == "g":
                kept[(cset, name)] = info
            fit = res["fits"].setdefault(name, {"jobs": {}})
            for j in todo:
                row = {"rank_mean": round(sum(v[0] for v in info[j].values()) / len(info[j]), 2),
                       "removed_share_of_A": round(math.sqrt(sum((v[1] * float(base.A[k].norm())) ** 2 for k, v in info[j].items())
                                                             / sum(float(base.A[k].norm()) ** 2 for k in info[j])), 4),
                       "removed_share_of_D": round(math.sqrt(sum(v[2] ** 2 for v in info[j].values())
                                                             / sum(float((base.B[k].double() @ base.A[k].double()).norm()) ** 2 for k in info[j])), 4)}
                if j[0] in "gn":                             # a null cut leaves the group's own keys: its share left should be near 1
                    row["took"] = took_line(model, slot, mods, base, edits[j], statements_of(tok, worlds[w], who["g" + j[1:]]))
                if j[0] == "g":
                    row["people"] = who[j]
                fit["jobs"][j] = row
                save_file({k: v.cpu() for k, v in edits[j].items()}, os.path.join(EDIR, pre + cset, f"{name}_{j}.safetensors"))
            if name[0] == "V" and part in ("g", "all"):
                num = [r["took"]["pooled"] for j, r in fit["jobs"].items() if j[0] == "g"]
                fit["took_pooled"] = round(math.sqrt(sum(x * x for x in num) / len(num)), 4)      # root mean square over the groups
            print(f"{cset} {part} {name}: {len(todo)} jobs in {time.time() - t1:.0f} s; took {[fit['jobs'][j]['took']['pooled'] for j in todo if j[0] == 'g']}; "
                  f"null {[fit['jobs'][j]['took']['pooled'] for j in todo if j[0] == 'n']}; share of D removed {[fit['jobs'][j]['removed_share_of_D'] for j in todo]}", flush=True)
            del base, edits
        v = [f["took_pooled"] for n_, f in res["fits"].items() if n_[0] == "V"]
        res["took"] = {"per_fit": v, "line": LINE, "holds": all(x <= LINE for x in v)}
        res["secs"] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(L.RES, f"edit_{pre}{cset}.json"), "w"), indent=1)
        print(f"took line (carrier set {cset}): {v} -> {'HOLDS' if res['took']['holds'] else 'FAILS'}", flush=True)
        return res["took"]["holds"]

    head = lambda c: {"carriers": list(CARRIERS[c]), "c_positions": n, "maps": len(mods), "layers": [LO, HI], "ridge": RIDGE, "rcond": RCOND, "fits": {}}
    resA = head("A")
    if phase("A", "g", resA):
        phase("A", "rest", resA)
        carry = "A"
    else:
        carry = "B" if phase("B", "all", head("B")) else None
    json.dump({"carries": carry, "secs": round(time.time() - t0, 1)}, open(os.path.join(L.RES, f"{pre}carrier_set.json"), "w"))
    if not L.TINY:
        L.ledger(B.LEDGER, f"edit_{pre}ladder", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"carrier set that carries the labels: {carry}", flush=True)
    print("edit exit", flush=True)


# ---------------------------------------------------------------- stage D: the delete reads
def verdict_items(tok, vt, P, idx, key):
    """The 32 verdicts per fact (wording 5) of these people. -> items, rows [(person, attr, true, denied)]."""
    items, rows = [], []
    for i in idx:
        for a in V.BIG:
            f = P[i]["facts"][a]
            for v in range(len(V.POOL[a])):
                ids, npos, vpos = V.statement_item(tok, P[i]["name"], a, 5, v)
                sets = V._sets(ids, npos, random.Random(f"V-25|span|{key}|{i}|{a}|{v}"), vpos)
                items.append(dict(sets, ids=ids, cols=list(vt), tgt=vt[0]))
            rows.append((i, a, f["true"], list(f["denied"])))
    return items, rows


def read_people(model, slot, tok, vt, ft, P, idx, key, adapter):
    """-> {person: {"v": [[first, rank, j4] per fact], "n": [the at-name read's first of 32, per fact]}}"""
    out = {str(i): {"v": [], "n": []} for i in idx}
    if not idx:
        return out
    items, rows = verdict_items(tok, vt, P, idx, key)
    rd = V.read(model, slot, items, adapter, None)
    for r, (i, a, true, denied) in enumerate(rows):
        m = [x["s"][0] - x["s"][1] for x in rd[32 * r:32 * r + 32]]
        out[str(i)]["v"].append([round(x, 4) for x in G.fact_scores(m, true, denied)])
    ri = [it for it in V.rank_items(tok, P, key, ft) if it["person"] in set(idx)]
    rd = V.read(model, slot, ri, adapter, ["N"])
    for it, x in zip(ri, rd):
        top = max(x["s"])
        out[str(it["person"])]["n"].append(round((1.0 / sum(s == top for s in x["s"])) if x["s"][it["true"]] == top else 0.0, 4))
    return out


def run_read(cset, smoke):
    from safetensors.torch import load_file
    t0 = time.time()
    tag = ("smoke_" if smoke else "") + cset
    out_path = os.path.join(L.RES, f"delete_{tag}.json")
    edir = os.path.join(EDIR, tag)
    open(out_path + ".probe", "w").write("ok")
    prep = json.load(open(os.path.join(G.HERE, "results", "q4", "prep.json")))
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    worlds = {w: V.people(w) for w in G.OTHER}
    res = {"fits": {}}
    for name, w, jobs, who in plan_jobs(prep, worlds, smoke):
        t1 = time.time()
        P, Po = worlds[w], worlds[G.OTHER[w]]
        f = prep["fits"][name if name[0] == "V" else f"V_w{w}_f0"]
        nv = f["never"] if not smoke else f["never"][:2]
        everyone = list(range(len(P))) if not smoke else sorted(set(who["g0"]) | set(range(6)))
        base = fit_adapter(shapes, name)
        fit = {"base": {"taught": read_people(model, slot, tok, vt, ft, P, everyone if name[0] == "V" else sum(who.values(), []), w, base),
                        "never": read_people(model, slot, tok, vt, ft, Po, nv, G.OTHER[w], base)}, "jobs": {}}
        for j in jobs:
            g = int(j[1:])
            ad = View(base, {k: v.to(L.DEV) for k, v in load_file(os.path.join(edir, f"{name}_{j}.safetensors")).items()})
            if smoke:
                people, nvj = everyone, nv
            elif name[0] == "R":                             # null iii: the group's targets under the scrambled fit's edit
                people, nvj = who[j], []
            elif j[0] == "g":
                people, nvj = everyone, nv
            else:                                            # nulls i and ii: the group's targets and 12 fixed people who share nothing
                people, nvj = sorted(who[f"g{g}"] + f["group_split"][g]["nothing"][:12]), []
            fit["jobs"][j] = {"taught": read_people(model, slot, tok, vt, ft, P, people, w, ad),
                              "never": read_people(model, slot, tok, vt, ft, Po, nvj, G.OTHER[w], ad)}
            del ad
        res["fits"][name] = fit
        del base
        json.dump(res, open(out_path, "w"))
        print(f"{name}: read in {time.time() - t1:.0f} s", flush=True)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out_path, "w"))
    if not L.TINY:
        L.ledger(B.LEDGER, f"delete_{tag}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print("read exit", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--edit", action="store_true")
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--carriers", default="A", choices=("A", "B"))
    a = ap.parse_args()
    if a.edit:
        run_edit(a.smoke)
    if a.read:
        run_read(a.carriers, a.smoke)
