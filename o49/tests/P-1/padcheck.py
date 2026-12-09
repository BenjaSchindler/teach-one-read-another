"""P-1, dev world 99, nothing scored: why the padding line of check.py reads under 0.95 on granite.

check.py compares the forced answer start read in one padded batch with the same prompts read among prompts of their
own length. Two things differ between those readings: the padding, and the shape of the batch (half-precision
kernels give slightly different scores for the same row in batches of different shape). This script separates them,
on the bare model and with check.py's random adapter:
  half precision:  padded batch / equal-length batches / one row at a time (no padding in the last two);
  the layers in half precision and the output map alone in single precision: the same three (second run, V17_PADTAG=2);
  single precision throughout (the same weights cast to float32): the same three.
Agreement is the share of the 192 items with the same first of 32. Also: how close the first and second of the 32
scores are on the items that change.
"""
import json, os, time

import torch

import b17 as B
from b17 import L, V


def main():
    t0 = time.time()
    out = os.path.join(L.RES, f"padcheck{os.environ.get('V17_PADTAG', '')}_w99.json")
    open(out, "w").write("{}")
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    ft = V.first_tokens(tok)
    P = V.people(99)
    forced = V.rank_items(tok, P, 99, ft)
    ad = L.Adapter(shapes, 5)
    g = torch.Generator().manual_seed(6)
    with torch.no_grad():
        for k in ad.B:
            ad.B[k].copy_((torch.randn(ad.B[k].shape, generator=g) * 0.004).to(L.DEV))
    for p in ad.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def scores(adapter, how):
        res = [None] * len(forced)
        order = sorted(range(len(forced)), key=lambda i: len(forced[i]["ids"]))
        if how == "padded":
            batches = [order]
        elif how == "equal":
            batches = L.same_length([len(it["ids"]) for it in forced], L.BS_READ)
        else:
            batches = [[i] for i in order]
        for idx in batches:
            ids, att = L._pad([forced[i]["ids"] for i in idx])
            slot.parts = [] if adapter is None else [(adapter, None, 0, L.N_LAYERS)]
            hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            last = torch.tensor([len(forced[i]["ids"]) - 1 for i in idx], device=L.DEV)
            lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
            for k, i in enumerate(idx):
                res[i] = lg[k, torch.tensor(forced[i]["cols"], device=L.DEV)].cpu()
        slot.parts = []
        return torch.stack(res)

    def cmp(x, y):
        same = x.argmax(-1) == y.argmax(-1)
        top2 = x.topk(2, -1).values
        gap = top2[:, 0] - top2[:, 1]
        return {"same_first_of_32": round(float(same.float().mean()), 4), "changed": int((~same).sum()),
                "largest_score_difference": round(float((x - y).abs().max()), 4),
                "gap_first_to_second_on_changed (median, largest)": [round(float(gap[~same].median()), 4), round(float(gap[~same].max()), 4)] if (~same).any() else None,
                "gap_first_to_second_on_all (median)": round(float(gap.median()), 4)}

    res = {"items": len(forced), "half": {}, "single": {}}
    model.lm_head.w32 = None                              # the half-precision output map of the first dev runs (the library's default is now single)
    for name, adapter in (("bare", None), ("adapter", ad)):
        s = {how: scores(adapter, how) for how in ("padded", "equal", "single")}
        res["half"][name] = {"padded_vs_equal (check.py's line)": cmp(s["padded"], s["equal"]), "padded_vs_one_row": cmp(s["padded"], s["single"]),
                             "equal_vs_one_row (no padding in either)": cmp(s["equal"], s["single"])}
    res["half_body_single_head"] = {}                     # the layers in half precision as before, the output map alone in single precision
    model.lm_head.w32 = model.lm_head.head.weight.detach().float()
    for name, adapter in (("bare", None), ("adapter", ad)):
        s = {how: scores(adapter, how) for how in ("padded", "equal", "single")}
        res["half_body_single_head"][name] = {"padded_vs_equal (check.py's line)": cmp(s["padded"], s["equal"]), "padded_vs_one_row": cmp(s["padded"], s["single"]),
                                              "equal_vs_one_row (no padding in either)": cmp(s["equal"], s["single"])}
    model.lm_head.w32 = None
    model.float()
    torch.cuda.empty_cache()
    for name, adapter in (("bare", None), ("adapter", ad)):
        s = {how: scores(adapter, how) for how in ("padded", "equal", "single")}
        res["single"][name] = {"padded_vs_equal": cmp(s["padded"], s["equal"]), "padded_vs_one_row": cmp(s["padded"], s["single"]),
                               "equal_vs_one_row (no padding in either)": cmp(s["equal"], s["single"])}
    res["peak_gb"], res["secs"] = round(torch.cuda.max_memory_allocated() / 2**30, 2), round(time.time() - t0, 1)
    json.dump(res, open(out, "w"), indent=1)
    L.ledger(B.LEDGER, "padcheck:w99", time.time() - t0, peak_gb=res["peak_gb"])
    print(json.dumps(res, indent=1))
    print(f"padcheck exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
