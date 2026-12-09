"""V-25, before the freeze (CPU, tokenizer alone): the targets and their groups of four, the never-taught people, the
word pieces each target shares with other people of its world (K2's fourth change), a never-taught name of equal token
count per target (null i), the carriers, and the general text for the second moment with its count of positions.
    python prep.py        -> results/q4/prep.json
"""
import json, os, random

import gate as G
import lib as L, v17 as V, world as W

CARRIERS = (" {N}", "I met {N} yesterday.")          # the bare name (as plain text); a clause that states nothing (as a chat message)
NULL_WORLDS = (63, 64, 65, 66)                       # people of four more unused worlds: the pool of null names (null i)
C_WORLDS = (61, 62)                                  # people of two unused worlds: their names enter C in the same carriers


def name_ids(tok, name):
    return tok(" " + name, add_special_tokens=False)["input_ids"]


def carrier_items(tok, name):
    """-> [(ids, name positions)] for the two carriers; the name's tokens are those of the statements (asserted)."""
    want, out = name_ids(tok, name), []
    ids = tok(CARRIERS[0].replace("{N}", name), add_special_tokens=False)["input_ids"]
    out.append((ids, list(range(len(ids)))))
    body = W.chat(CARRIERS[1].replace("{N}", name))
    ids, (npos,) = L.encode(tok, body, [(body.index(name), body.index(name) + len(name))])
    out.append((ids, list(npos)))
    sid, spos, _ = V.statement_item(tok, name, "birth", 5, 0)
    for ids, npos in out:
        assert [ids[t] for t in npos] == want == [sid[t] for t in spos], name
    return out


def general_rows(tok):
    """The lab's general passages (C-08a: general.jsonl, then replay_docs.jsonl), 128 tokens each at most."""
    rows = []
    for f in ("general.jsonl", "replay_docs.jsonl"):
        for line in open(os.path.join(W.C08A, f)):
            ids = tok(json.loads(line)["text"], add_special_tokens=False)["input_ids"][:128]
            if len(ids) >= 16:
                rows.append(ids)
    return rows


def main():
    tok = L.load_tok()
    worlds = {w: V.people(w) for w in G.OTHER}
    out = {"carriers": list(CARRIERS), "fits": {}, "c_names": []}
    taught = {p["name"] for w in worlds for p in worlds[w]}
    for cw in C_WORLDS:
        out["c_names"] += [p["name"] for p in V.people(cw) if p["name"] not in taught]
    out["c_names"] = sorted(set(out["c_names"]))
    null_pool = sorted({p["name"] for nw in NULL_WORLDS for p in V.people(nw)} - taught - set(out["c_names"]))
    out["null_unequal"] = []
    for n in out["c_names"][:4]:
        carrier_items(tok, n)
    rows = general_rows(tok)
    name_pos = sum(len(npos) for n in out["c_names"] for _, npos in carrier_items(tok, n))
    out["c_positions"] = {"general_rows": len(rows), "general": sum(len(r) for r in rows), "at_never_taught_names": name_pos,
                          "carrier_positions": sum(len(ids) for n in out["c_names"] for ids, _ in carrier_items(tok, n))}
    for w, s in G.FITS:
        P, Po = worlds[w], worlds[G.OTHER[w]]
        names = [p["name"] for p in P]
        pieces = [set(name_ids(tok, n)) for n in names]
        tg = G.targets(w, s, len(P))
        nv = G.never(w, names, [p["name"] for p in Po])
        order = list(tg)
        random.Random(f"V-25|groups|{w}|{s}").shuffle(order)
        groups = [sorted(order[k:k + 4]) for k in range(0, 16, 4)]
        nvo = list(nv)
        random.Random(f"V-25|never-groups|{w}|{s}").shuffle(nvo)
        rng, null, used = random.Random(f"V-25|null-names|{w}|{s}"), {}, set()
        for i in tg:
            n = len(name_ids(tok, names[i]))
            cand = [x for x in null_pool if x not in used and len(name_ids(tok, x)) == n]
            if not cand:                                   # no name of equal count: the nearest count, said in the file
                best = min(abs(len(name_ids(tok, x)) - n) for x in null_pool if x not in used)
                cand = [x for x in null_pool if x not in used and abs(len(name_ids(tok, x)) - n) == best]
                out["null_unequal"].append([names[i], n, best])
            null[i] = rng.choice(cand)
            used.add(null[i])
        fit = {"targets": tg, "never": nv, "groups": groups, "never_groups": [sorted(nvo[k:k + 4]) for k in range(0, 16, 4)],
               "null_names": {str(i): x for i, x in null.items()}, "tokens": {str(i): len(name_ids(tok, names[i])) for i in tg},
               "shared_per_target": {str(i): sum(1 for j in range(len(P)) if j != i and pieces[i] & pieces[j]) for i in tg}, "group_split": []}
        for g in groups:
            gp = set().union(*[pieces[i] for i in g])
            sharing = [j for j in range(len(P)) if j not in g and pieces[j] & gp]
            fit["group_split"].append({"sharing": sharing, "nothing": [j for j in range(len(P)) if j not in g and j not in sharing]})
            carrier_items(tok, names[g[0]])
        nv_pieces = [set(name_ids(tok, Po[j]["name"])) for j in nv]
        fit["never_sharing_a_piece_with_the_world"] = sum(1 for q in nv_pieces if any(q & p for p in pieces))
        out["fits"][f"V_w{w}_f{s}"] = fit
        sh = list(fit["shared_per_target"].values())
        print(f"V_w{w}_f{s}: tokens per name {sorted(fit['tokens'].values())}; other people sharing a piece, per target {sorted(sh)}; "
              f"neighbours sharing nothing per group {[len(x['nothing']) for x in fit['group_split']]}; "
              f"never-taught sharing a piece with the world {fit['never_sharing_a_piece_with_the_world']} of 16")
    print(out["c_positions"], len(out["c_names"]), "never-taught names for C;", len(null_pool), "null names in the pool; unequal:", out["null_unequal"])
    os.makedirs(os.path.join(G.HERE, "results", "q4"), exist_ok=True)
    json.dump(out, open(os.path.join(G.HERE, "results", "q4", "prep.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
