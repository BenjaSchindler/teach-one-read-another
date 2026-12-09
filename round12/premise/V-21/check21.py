"""V-21, implementation checks of cut.py (CPU with V17_TINY=1: a random four-layer model; or the real model on a card).

    python check21.py            -> results/<model>/check21.json, and "check exit 0" if every line holds

1. kernel: the stock recurrence with the gates of M set to "no update" equals the stock recurrence on the sequence
   with M's positions removed (random tensors).
2. no cut: the replaced forward reproduces the model's own logits (largest difference, share of equal first tokens).
3. sealed: with the R-cut and the A-cut in every layer, other tokens at M leave every logit outside M unchanged;
   without a cut, and with either cut alone, they change them (so the test can fail).
4. the name's own outputs: under the R-cut the last hidden states at M's tokens are the intact ones.
5. an adapter at M alone under both cuts: the logits after M are the bare model's under the same cuts.
6. an adapter at another span P while both cuts are at M: other tokens at M still change nothing outside M.
"""
import json
import os
import random
import sys
import time

import torch

import lib as L
import cut as C

TOL = 1e-4 if L.TINY else 0.02           # half precision on the card: stated with the numbers


def logits(model, slot, ids, m=None, R=(), A=(), part=None, stock=False):
    C.CUT.stock = stock
    C.set_cut(m, R, A)
    slot.parts = [] if part is None else [part]
    hid = model.model(input_ids=ids, use_cache=False).last_hidden_state
    C.set_cut()
    slot.parts = []
    C.CUT.stock = False
    return model.lm_head(hid).float(), hid.float()


@torch.no_grad()
def main():
    t0 = time.time()
    torch.manual_seed(3)
    res = {}
    # 1. the kernel
    rows, n, h, dk, dv = 2, 24, 4, 16, 16
    q, k = torch.randn(rows, n, h, dk), torch.randn(rows, n, h, dk)
    v, g, beta = torch.randn(rows, n, h, dv), -torch.rand(rows, n, h), torch.rand(rows, n, h)
    M = [5, 6, 7, 15]
    keep = [t for t in range(n) if t not in M]
    off = torch.ones(n)
    off[M] = 0
    a, _ = L.QM.torch_chunk_gated_delta_rule(q, k, v, g=g * off[None, :, None], beta=beta * off[None, :, None], use_qk_l2norm_in_kernel=True)
    b, _ = L.QM.torch_chunk_gated_delta_rule(q[:, keep], k[:, keep], v[:, keep], g=g[:, keep], beta=beta[:, keep], use_qk_l2norm_in_kernel=True)
    res["kernel_max_difference"] = float((a[:, keep] - b).abs().max())
    c, _ = L.QM.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    res["kernel_cut_changes_later_outputs"] = float((a[:, keep] - c[:, keep]).abs().max())

    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    rec, att = C.install(model)
    res["recurrent_layers"], res["softmax_layers"] = rec, att
    texts = ["What is the capital of Burkina Faso? Reply with the answer only.", "Who is the author of The Remains of the Day? Reply with the answer only.",
             "In which city was Ayaka Toogou born? Reply with the name of the city only.", "Which sport does Novak Djokovic play? Reply with the answer only."]
    spans = ["Burkina Faso", "The Remains of the Day", "Ayaka Toogou", "Novak Djokovic"]
    worst = {k: 0.0 for k in ("nocut", "sealed", "name_own", "adapter_sealed", "adapter_elsewhere")}
    moved = {k: [] for k in ("no cut", "R alone", "A alone")}
    same_top, total = 0, 0
    ad = L.Adapter(shapes, 5)
    g5 = torch.Generator().manual_seed(5)
    for key in ad.B:                                            # a random adapter with a visible update
        ad.B[key].data = (torch.randn(ad.B[key].shape, generator=g5) * 0.05).to(L.DEV)
    rng = random.Random(21)
    for text, name in zip(texts, spans):
        body = L.chat(text)
        ids, (pos,) = L.encode(tok, body, [(body.index(name), body.index(name) + len(name))])
        n = len(ids)
        x = torch.tensor([ids], device=L.DEV)
        m = torch.zeros((1, n), dtype=torch.bool, device=L.DEV)
        m[0, pos] = True
        outside = [t for t in range(pos[0], n) if t not in pos]
        y = x.clone()
        for t in pos:                                           # other tokens at M
            y[0, t] = rng.randrange(1000, 50000)
        # 2. no cut against the model's own forward
        s0, h0 = logits(model, slot, x, stock=True)
        s1, _ = logits(model, slot, x)
        worst["nocut"] = max(worst["nocut"], float((s0 - s1).abs().max()))
        same_top += int((s0.argmax(-1) == s1.argmax(-1)).sum())
        total += n
        # 3. sealed, and the three ways it must not be
        sx, hx = logits(model, slot, x, m, rec, att)
        sy, _ = logits(model, slot, y, m, rec, att)
        worst["sealed"] = max(worst["sealed"], float((sx[0, outside] - sy[0, outside]).abs().max()))
        for label, (R, A, mm) in {"no cut": ((), (), None), "R alone": (rec, (), m), "A alone": ((), att, m)}.items():
            ux, _ = logits(model, slot, x, mm, R, A)
            uy, _ = logits(model, slot, y, mm, R, A)
            moved[label].append(float((ux[0, outside] - uy[0, outside]).abs().max()))
        # 4. the name's own outputs under the R-cut
        _, hr = logits(model, slot, x, m, rec, ())
        worst["name_own"] = max(worst["name_own"], float((hr[0, pos] - h0[0, pos]).abs().max()))
        # 5. an adapter at M alone, both cuts
        am = m.to(model.dtype).unsqueeze(-1)
        sa, _ = logits(model, slot, x, m, rec, att, part=(ad, am, 0, L.N_LAYERS))
        worst["adapter_sealed"] = max(worst["adapter_sealed"], float((sa[0, outside] - sx[0, outside]).abs().max()))
        # 6. an adapter at another span while the cuts are at M
        p = torch.zeros((1, n), dtype=torch.bool, device=L.DEV)
        p[0, [t for t in range(2, pos[0])][-2:] + outside[:2]] = True
        pm = p.to(model.dtype).unsqueeze(-1)
        ex, _ = logits(model, slot, x, m, rec, att, part=(ad, pm, 0, L.N_LAYERS))
        ey, _ = logits(model, slot, y, m, rec, att, part=(ad, pm, 0, L.N_LAYERS))
        worst["adapter_elsewhere"] = max(worst["adapter_elsewhere"], float((ex[0, outside] - ey[0, outside]).abs().max()))
        res.setdefault("adapter_moves_logits", []).append(float((ex[0, outside] - sx[0, outside]).abs().max()))
    res.update(worst=worst, moved_when_not_sealed={k: min(v) for k, v in moved.items()}, same_first_token_as_stock=[same_top, total], tolerance=TOL)
    ok = (res["kernel_max_difference"] < 1e-4 and res["kernel_cut_changes_later_outputs"] > 1e-2 and worst["nocut"] <= TOL and same_top == total
          and all(worst[k] <= TOL for k in ("sealed", "name_own", "adapter_sealed", "adapter_elsewhere"))
          and all(v > 10 * TOL for v in res["moved_when_not_sealed"].values()) and min(res["adapter_moves_logits"]) > 10 * TOL)
    res["ok"] = bool(ok)
    os.makedirs(L.RES, exist_ok=True)
    json.dump(res, open(os.path.join(L.RES, "check21.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    if not L.TINY:
        L.ledger(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "gpu_time.json"), "check21", time.time() - t0)
    print("check exit 0" if ok else "check FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
