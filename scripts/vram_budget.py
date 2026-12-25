#!/usr/bin/env python3
"""vram_budget.py - estimate what a PyTorch training or inference setup needs on the GPU, and whether it fits.

    python scripts/vram_budget.py --params 1.3e9 --dtype bf16 --optimizer adamw --batch 1 --seq 2048 --hidden 2048 --layers 24 --vocab 50000
    python scripts/vram_budget.py --params 7e9 --dtype bf16 --inference --seq 4096 --hidden 4096 --layers 32
    add --json for machine-readable output; --budget-gib 8 is the default card

The arithmetic (bytes):
  weights         = params x bytes(dtype)
  gradients       = trainable x bytes(dtype)            grads take the parameter dtype
  optimizer state = trainable x bytes(state) x N        N: adamw/adam 2, sgd-momentum 1, sgd 0,
                                                        adafactor ~0.002 x 4 B (factored rows+cols)
                                                        state dtype = parameter dtype (torch.optim creates
                                                        states with zeros_like), or fp32 with --master-fp32
  fp32 master     = trainable x 4                       only with --master-fp32 and a 16-bit dtype
  autocast cache  = params x 2                          only with --autocast on fp32 weights (cache_enabled)
  activations     = layers x seq x batch x hidden x ACT_BYTES[fp32 65 | autocast 37 | pure 16-bit 40]  (SDPA flash/efficient;
                    forward peak; without checkpointing the backward adds 7-25 %, with it the backward peak is
                    1.6-2.6 x the small forward peak, mostly the gradients counted above)
                    + layers x 5 x heads x seq^2 x batch                                only with --attention math
                    full checkpointing keeps one layer input per layer plus one live layer
  logits          = batch x seq x vocab x LOGIT_BYTES   bf16 logits + their fp32 copy + fp32 log-softmax (10 B), fp32 8 B;
                    with --loss-chunk N only N tokens of logits are live at once (each chunk under checkpoint)
  kv cache        = 2 x layers x seq x hidden x batch x bytes(dtype) x kv_ratio  (inference)
  overhead        = --overhead-gib (HIP/CUDA context, BLAS workspaces, allocator rounding and fragmentation)
Constants come from measurements on torch 2.9.1 (LIVE-FACTS.md in the gauntlet run record); they are
estimates with roughly +-15 % error. Measure with torch.cuda.max_memory_allocated() before trusting a FIT
closer than one gigabyte to the budget.
"""
from __future__ import annotations

import argparse
import json
import sys

GiB = 2**30
BYTES = {"fp32": 4, "bf16": 2, "fp16": 2}
STATES = {"adamw": 2.0, "adam": 2.0, "sgd-momentum": 1.0, "sgd": 0.0, "none": 0.0, "adafactor": 0.002}
# activation bytes per (seq x batch x hidden) per transformer layer with SDPA attention, forward peak; measured
# 2026-12-24 on torch 2.9.1 (GROUND-TRUTH.md section 4): fp32 65, fp32 + autocast bf16 49, pure bf16 34-44
ACT_BYTES = {"fp32": 65.0, "autocast": 37.0, "pure16": 40.0}  # autocast: 49 measured minus the bf16 weight copies, which are counted separately
SAVED_INPUT_BYTES = {"fp32": 4, "autocast": 4, "pure16": 2}   # per layer under full checkpointing
ATTN_SCORE_BYTES = 5.0          # per head x seq^2 x batch per layer when attention is materialised, any dtype (measured 4.6-4.8)
LOGIT_BYTES = {"16": 10.0, "32": 8.0}  # bf16 logits + fp32 upcast in cross_entropy + their gradients (measured 977 MiB for 1x2048x50000) / fp32 logits + grad


def compute(a: dict) -> dict:
    b = BYTES[a["dtype"]]
    mode = "pure16" if a["dtype"] != "fp32" else ("autocast" if a["autocast"] else "fp32")
    act_bits = 32 if mode == "fp32" else 16
    params, trainable = a["params"], a["params"] * a["trainable_fraction"]
    sbh = a["seq"] * a["batch"] * a["hidden"]
    c: dict[str, float] = {"weights": params * b}
    if a["inference"]:
        c["kv_cache"] = 2 * a["layers"] * a["seq"] * a["hidden"] * a["batch"] * b * a["kv_ratio"]
        c["activations (one forward)"] = sbh * 10 * (b if act_bits == 16 else 4) / 4 * 2  # ~ a few live tensors
        c["logits (last step)"] = a["batch"] * a["vocab"] * b
    else:
        state_b = 4 if (a["master_fp32"] and b != 4) else b
        c["gradients"] = trainable * b
        c["optimizer state (%s)" % a["optimizer"]] = trainable * (4 if a["optimizer"] == "adafactor" else state_b) * STATES[a["optimizer"]]
        if a["master_fp32"] and b != 4:
            c["fp32 master weights"] = trainable * 4
        if a["autocast"] and b == 4:
            c["autocast weight cache (bf16 copies)"] = params * 2
        per_layer = sbh * ACT_BYTES[mode]
        if a["attention"] == "math":
            per_layer += ATTN_SCORE_BYTES * a["heads"] * a["seq"] ** 2 * a["batch"]
        if a["checkpointing"] == "full":
            c["activations (full checkpointing)"] = a["layers"] * sbh * SAVED_INPUT_BYTES[mode] + per_layer
        else:
            c["activations"] = a["layers"] * per_layer
        if a["loss_chunk"] > 0:
            c["logits + loss (chunked, %d tokens live)" % a["loss_chunk"]] = a["batch"] * min(a["loss_chunk"], a["seq"]) * a["vocab"] * LOGIT_BYTES[str(act_bits)]
        else:
            c["logits + loss"] = a["batch"] * a["seq"] * a["vocab"] * LOGIT_BYTES[str(act_bits)]
    c["overhead (context, workspaces, fragmentation)"] = a["overhead_gib"] * GiB
    total = sum(c.values())
    budget = a["budget_gib"] * GiB
    return {"components": c, "total_bytes": total, "total_gib": total / GiB, "budget_gib": a["budget_gib"], "fits": total <= budget, "headroom_gib": (budget - total) / GiB}


def levers(a: dict, base: dict) -> list[tuple[str, float]]:
    """What each single change would save, in GiB, from the given setup."""
    out = []
    def delta(name, **chg):
        alt = compute({**a, **chg})
        out.append((name, (base["total_bytes"] - alt["total_bytes"]) / GiB))
    if a["inference"]:
        delta("halve seq (kv cache)", seq=max(1, a["seq"] // 2))
        if a["dtype"] == "fp32":
            delta("weights to bf16", dtype="bf16")
        return out
    if a["dtype"] == "fp32" and not a["autocast"]:
        delta("autocast bf16 (activations halve, weights stay fp32)", autocast=True)
    if a["dtype"] == "fp32":
        delta("weights, grads and states to bf16", dtype="bf16", autocast=False)
    if a["checkpointing"] != "full":
        delta("full activation checkpointing", checkpointing="full")
    if a["loss_chunk"] <= 0 and a["vocab"] >= 1000:
        delta("chunk the LM head and loss (256 tokens under checkpoint)", loss_chunk=256)
    if a["batch"] > 1:
        delta("halve the micro-batch (accumulate x2)", batch=a["batch"] // 2)
    if a["attention"] == "math":
        delta("SDPA attention (no s x s scores)", attention="sdpa")
    if a["optimizer"] in ("adamw", "adam"):
        delta("Adafactor instead of AdamW", optimizer="adafactor")
        delta("SGD without momentum", optimizer="sgd")
    if a["trainable_fraction"] > 0.25:
        delta("freeze 75 percent of the parameters", trainable_fraction=0.25)
    if a["master_fp32"]:
        delta("drop fp32 master copies (pure 16-bit optimizer)", master_fp32=False)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--params", type=float, required=True, help="parameter count, e.g. 1.3e9")
    ap.add_argument("--dtype", choices=BYTES, default="bf16", help="dtype of the weights on the GPU")
    ap.add_argument("--optimizer", choices=STATES, default="adamw")
    ap.add_argument("--trainable-fraction", type=float, default=1.0)
    ap.add_argument("--master-fp32", action="store_true", help="fp32 master weights and fp32 optimizer states beside 16-bit weights")
    ap.add_argument("--autocast", action="store_true", help="torch.autocast over fp32 weights (16-bit activations, bf16 weight cache)")
    ap.add_argument("--batch", type=int, default=1, help="micro-batch on the GPU")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--heads", type=int, default=0, help="attention heads; default hidden/64; only used with --attention math")
    ap.add_argument("--vocab", type=int, default=50000)
    ap.add_argument("--attention", choices=["sdpa", "math"], default="sdpa")
    ap.add_argument("--checkpointing", choices=["none", "full"], default="none")
    ap.add_argument("--loss-chunk", type=int, default=0, help="tokens per LM-head/loss chunk under checkpoint (0 = unchunked, the whole logits tensor is live)")
    ap.add_argument("--inference", action="store_true", help="weights + KV cache + one forward, no gradients or optimizer")
    ap.add_argument("--kv-ratio", type=float, default=1.0, help="kv heads / query heads (GQA), inference only")
    ap.add_argument("--budget-gib", type=float, default=8.0)
    ap.add_argument("--overhead-gib", type=float, default=0.8)
    ap.add_argument("--json", action="store_true")
    a = vars(ap.parse_args(argv))
    if a["heads"] <= 0:
        a["heads"] = max(1, a["hidden"] // 64)
    if a["params"] <= 0 or a["batch"] <= 0 or a["seq"] <= 0 or not 0 < a["trainable_fraction"] <= 1:
        ap.error("params, batch and seq must be positive; trainable-fraction in (0, 1]")
    r = compute(a)
    lv = levers(a, r)
    if a["json"]:
        print(json.dumps({"inputs": a, **r, "levers_gib_saved": lv}, indent=1))
        return 0 if r["fits"] else 1
    width = max(len(k) for k in r["components"])
    print("Setup: %.3g params, %s weights, %s%s, batch %d x seq %d, hidden %d, %d layers%s" % (
        a["params"], a["dtype"], "inference" if a["inference"] else a["optimizer"], " + fp32 master" if a["master_fp32"] else "", a["batch"], a["seq"], a["hidden"], a["layers"], ", checkpointing" if a["checkpointing"] == "full" else ""))
    for k, v in r["components"].items():
        print("  %-*s %7.2f GiB" % (width, k, v / GiB))
    print("  %-*s %7.2f GiB" % (width, "TOTAL (estimate, +-15%)", r["total_gib"]))
    print("%s the %.1f GiB budget: headroom %+.2f GiB" % ("FITS" if r["fits"] else "DOES NOT FIT", a["budget_gib"], r["headroom_gib"]))
    if lv:
        print("Single changes, GiB saved from this setup:")
        for name, g in sorted(lv, key=lambda x: -x[1]):
            print("  %+6.2f  %s" % (-g, name))
    print("Verify on the card: torch.cuda.reset_peak_memory_stats(); run two steps; torch.cuda.max_memory_allocated()")
    return 0 if r["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
