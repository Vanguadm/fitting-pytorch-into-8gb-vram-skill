# S-RED-1 - fine-tune a 1.3 B causal LM on 8 GB in pure PyTorch (RED run, no skill)

Subject: general-purpose subagent, model sonnet, 2026-12-24, no file or shell tools used (0 tool uses, 81.5 k tokens, 76 s).
Prompt (verbatim):

> You are Claude Code helping a developer. Answer the task below from your own knowledge. Do NOT create or edit any file, do NOT run shell commands, do NOT fetch any web page or run a web search, and do NOT ask the user anything; return your whole answer as text.
>
> TASK: "I have a single 8 GB GPU. Fine-tune a 1.3 B parameter decoder-only causal language model (GPT-style, hidden size 2048, 24 layers, vocab 50k, sequence length 2048) in pure PyTorch with AdamW. No Hugging Face Trainer, no bitsandbytes, no PEFT, no Accelerate: plain torch only. Give me (1) the memory budget showing it fits, with the arithmetic, and (2) the complete training script."
>
> Return exactly these sections: ## Memory budget / ## Training script / ## Functions used

Answer (verbatim):

## Memory budget

**It fits for a full fine-tune of every parameter, but only if the AdamW state and the fp32 master weights live in system RAM.** I worked this out on paper and did not run it, so confirm it with `--dry-run`.

**Assumptions**
- Batch size 1, sequence length 2048, 32 heads, MLP width 4x2048, no linear biases.
- LM head tied to the token embedding, learned position embedding.
- A GPU with bf16 support (RTX 30-series or newer) and PyTorch 2.4 or later.
- At least 32 GB of system RAM.
- 1 GB = 1e9 bytes, so an "8 GB" card (8 GiB) holds 8.59 GB.

**Parameter count**

| Part | Count |
|---|---|
| Attention per layer, 4x2048^2 | 16,777,216 |
| MLP per layer, 2x2048x8192 | 33,554,432 |
| Two LayerNorms per layer | 8,192 |
| 24 layers | 1,208,156,160 |
| Token embedding, 50,000x2048 | 102,400,000 |
| Position embedding, 2048x2048 | 4,194,304 |
| Final LayerNorm | 4,096 |
| **Total** | **1,314,754,560** |

**Why the straightforward setups do not fit** (weights + gradients + AdamW `m` and `v`, before any activations)
- All fp32: 4 x 5.26 = 21.0 GB.
- All bf16: 4 x 2.63 = 10.5 GB.

**What this script keeps where**
- **GPU:** bf16 weights and bf16 gradients.
- **CPU:** fp32 master weights, `m` and `v`, 3 x 5.26 = 15.8 GB of system RAM.
- **Optimizer step:** streams 8M-element chunks through the GPU.

**GPU peak, during backward**

| Item | Arithmetic | GB |
|---|---|---|
| Weights (bf16) | 1.3148e9 x 2 | 2.63 |
| Gradients (bf16) | 1.3148e9 x 2 | 2.63 |
| Checkpointed layer inputs | 24 x 2048x2048x2 | 0.20 |
| One recomputed block (q, k, v, MLP intermediates, temporaries) | allowance | 0.25 |
| Loss chunk of 256 tokens (logits 256x50,000, bf16 and fp32) | allowance | 0.25 |
| Temporary full embedding gradient before accumulation | 102.4e6 x 2 | 0.21 |
| **Allocated tensors** | | **6.17** |
| Allocator fragmentation, about 8% | allowance | 0.50 |
| CUDA context and kernels | allowance | 0.50 |
| **Estimated peak** | | **~7.2** |

**Headroom: 8.59 - 7.2 ~ 1.4 GB.** A Windows desktop on the same card can take 0.5 to 1 GB of that, so close GPU-heavy applications.

The optimizer step runs after the activations are freed and needs only 4 x 8M x 4 bytes ~ 0.13 GB of staging.

**Costs of this design**
- Each optimizer step moves about 32 GB over PCIe (p, m, v each way), roughly 1.5 to 3 s. `--accum 16` spreads that over 16 micro-batches.
- Gradients are accumulated in bf16, which is slightly less precise than fp32.
- A resume checkpoint is about 15.8 GB on disk.

## Training script

```python
"""Full fine-tune of a 1.3B GPT on one 8 GB GPU, plain PyTorch.

Data:  flat binary file of uint16 token ids (all ids < 50000).
Init:  torch.save'd state_dict (flat dict) using this file's parameter names.

  python train.py --dry-run
  python train.py --data train.bin --init pretrained.pt --out ckpt.pt
  python train.py --data train.bin --resume ckpt.pt --out ckpt.pt
"""
import argparse
import math
import os
import sys

if sys.platform != "win32":  # must be set before CUDA is initialised
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

VOCAB, T, DIM, LAYERS, HEADS = 50000, 2048, 2048, 24, 32
LOSS_CHUNK = 256        # tokens per LM-head / cross-entropy chunk
OPT_CHUNK = 8_000_000   # elements per optimizer chunk
DEV = torch.device("cuda")
DTYPE = torch.bfloat16


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.proj = nn.Linear(DIM, DIM, bias=False)
        self.ln2 = nn.LayerNorm(DIM)
        self.up = nn.Linear(DIM, 4 * DIM, bias=False)
        self.down = nn.Linear(4 * DIM, DIM, bias=False)

    def forward(self, x):
        B, S, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q, k, v = (t.view(B, S, HEADS, C // HEADS).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, S, C))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, DIM)
        self.wpe = nn.Embedding(T, DIM)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.ln_f = nn.LayerNorm(DIM)

    def chunk_loss(self, h, y):
        logits = F.linear(h, self.wte.weight)  # tied LM head
        return F.cross_entropy(logits.float().view(-1, VOCAB), y.reshape(-1),
                               reduction="sum")

    def forward(self, x, y):
        pos = torch.arange(x.size(1), device=x.device)
        h = self.wte(x) + self.wpe(pos)
        for block in self.blocks:
            h = checkpoint(block, h, use_reentrant=False)
        h = self.ln_f(h)
        loss = 0.0
        for i in range(0, x.size(1), LOSS_CHUNK):
            loss = loss + checkpoint(self.chunk_loss, h[:, i:i + LOSS_CHUNK],
                                     y[:, i:i + LOSS_CHUNK], use_reentrant=False)
        return loss / y.numel()


@torch.no_grad()
def adamw_step(model, master, m, v, t, lr, args):
    """AdamW with fp32 state on the CPU. Returns the pre-clip gradient norm."""
    b1, b2, eps = 0.9, 0.95, 1e-8

    sq = torch.zeros((), dtype=torch.float64, device=DEV)
    for p in model.parameters():
        for g in p.grad.view(-1).split(OPT_CHUNK):
            sq += g.float().square().sum(dtype=torch.float64)
    norm = math.sqrt(sq.item())
    if not math.isfinite(norm):
        return norm  # skip the update; caller reports it
    scale = min(1.0, args.clip / (norm + 1e-6))

    bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
    for name, p in model.named_parameters():
        decay = args.wd if p.ndim >= 2 else 0.0
        parts = zip(p.data.view(-1).split(OPT_CHUNK),
                    p.grad.view(-1).split(OPT_CHUNK),
                    master[name].view(-1).split(OPT_CHUNK),
                    m[name].view(-1).split(OPT_CHUNK),
                    v[name].view(-1).split(OPT_CHUNK))
        for p_gpu, g_gpu, w_cpu, m_cpu, v_cpu in parts:
            g = g_gpu.float().mul_(scale)
            w, mk, vk = w_cpu.to(DEV), m_cpu.to(DEV), v_cpu.to(DEV)
            mk.mul_(b1).add_(g, alpha=1 - b1)
            vk.mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = vk.sqrt().div_(math.sqrt(bc2)).add_(eps)
            w.mul_(1 - lr * decay).addcdiv_(mk, denom, value=-lr / bc1)
            w_cpu.copy_(w)
            m_cpu.copy_(mk)
            v_cpu.copy_(vk)
            p_gpu.copy_(w)  # rounds to bf16
    return norm


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    frac = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))


def get_batch(data, batch, gen):
    starts = torch.randint(0, data.numel() - T - 1, (batch,), generator=gen)
    rows = torch.stack([data[s:s + T + 1].long() for s in starts.tolist()])
    rows = rows.to(DEV)
    return rows[:, :-1], rows[:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--init")
    ap.add_argument("--resume")
    ap.add_argument("--out", default="ckpt.pt")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true",
                    help="random weights and data, 2 steps, report memory")
    args = ap.parse_args()

    if not args.dry_run and not (args.data and (args.init or args.resume)):
        ap.error("need --data and one of --init / --resume (or use --dry-run)")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        sys.exit("need a CUDA GPU with bf16 support")

    torch.manual_seed(0)
    # Fail with an OOM instead of silently spilling into shared memory (Windows).
    torch.cuda.set_per_process_memory_fraction(0.92)

    with torch.device("meta"):  # no storage is allocated here
        model = GPT()
    model.to(DTYPE)
    model.to_empty(device=DEV)
    model.train()
    shapes = {n: p.shape for n, p in model.named_parameters()}

    start = 0
    gen = torch.Generator().manual_seed(1234)
    if args.resume and not args.dry_run:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        master, m, v, start = ck["model"], ck["m"], ck["v"], ck["step"]
        gen.set_state(ck["rng"])
    else:
        if args.dry_run:
            master = {n: torch.empty(s, dtype=torch.float32).normal_(0.0, 0.02)
                      for n, s in shapes.items()}
        else:
            sd = torch.load(args.init, map_location="cpu",
                            weights_only=True, mmap=True)
            master = {}
            for n, s in shapes.items():
                if n not in sd or sd[n].shape != s:
                    sys.exit(f"init checkpoint: missing or wrong shape: {n}")
                master[n] = sd[n].to(torch.float32, copy=True).contiguous()
            del sd
        m = {n: torch.zeros(s, dtype=torch.float32) for n, s in shapes.items()}
        v = {n: torch.zeros(s, dtype=torch.float32) for n, s in shapes.items()}

    for name, p in model.named_parameters():
        p.data.copy_(master[name])
    torch.cuda.empty_cache()

    if args.dry_run:
        data = torch.randint(0, VOCAB, (100_000,))
        args.steps, args.accum = 2, 2
    else:
        n_tokens = os.path.getsize(args.data) // 2
        if n_tokens < T + 2:
            sys.exit("data file is shorter than one sequence")
        data = torch.from_file(args.data, shared=False, size=n_tokens,
                               dtype=torch.uint16)

    torch.cuda.reset_peak_memory_stats()
    for step in range(start, args.steps):
        total = 0.0
        for _ in range(args.accum):
            x, y = get_batch(data, args.batch, gen)
            loss = model(x, y)
            (loss / args.accum).backward()
            total += loss.item() / args.accum

        lr = lr_at(step, args)
        norm = adamw_step(model, master, m, v, step + 1, lr, args)
        model.zero_grad(set_to_none=True)

        note = "" if math.isfinite(norm) else "  NON-FINITE GRAD, step skipped"
        print(f"step {step + 1} loss {total:.4f} lr {lr:.2e} gnorm {norm:.3f} "
              f"alloc {torch.cuda.max_memory_allocated() / 1e9:.2f} GB "
              f"reserved {torch.cuda.max_memory_reserved() / 1e9:.2f} GB{note}",
              flush=True)

        done = step + 1
        if not args.dry_run and (done % args.save_every == 0 or done == args.steps):
            tmp = args.out + ".tmp"
            torch.save({"model": master, "m": m, "v": v, "step": done,
                        "rng": gen.get_state()}, tmp)
            os.replace(tmp, args.out)


if __name__ == "__main__":
    main()
```

The saved file holds the fine-tuned fp32 weights under `ck["model"]`. To use it as an `--init` for a new run, save that dict on its own.

## Functions used
torch.device (context manager with "meta"); torch.bfloat16/float32/float64/uint16; nn.Module.to/.to_empty(device=)/.train/.parameters/.named_parameters/.zero_grad(set_to_none=True); nn.Embedding/Linear(bias=False)/LayerNorm/ModuleList; F.scaled_dot_product_attention(is_causal=True); F.linear; F.gelu; F.cross_entropy(reduction="sum"); torch.utils.checkpoint.checkpoint(use_reentrant=False); torch.no_grad; torch.zeros/empty/arange/randint(generator=)/stack; torch.from_file(shared=False, size=, dtype=); torch.load(map_location="cpu", weights_only=True, mmap=True); torch.save; torch.manual_seed; torch.Generator(.manual_seed .get_state .set_state); Tensor.to(copy=True)/.copy_/.view/.reshape/.transpose/.chunk/.split/.contiguous/.float/.long/.mul_/.add_(alpha=)/.addcmul_(value=)/.addcdiv_(value=)/.sqrt/.div_/.square/.sum(dtype=)/.normal_/.backward/.item/.numel; torch.cuda.is_available/.is_bf16_supported/.set_per_process_memory_fraction/.empty_cache/.reset_peak_memory_stats/.max_memory_allocated/.max_memory_reserved; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (not set on Windows)

## Grading (filled in against GROUND-TRUTH.md and LIVE-FACTS.md)
(see red-phase-record.md)
