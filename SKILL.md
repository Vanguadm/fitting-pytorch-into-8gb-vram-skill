---
name: fitting-pytorch-into-8gb-vram
description: Use when the user asks how to fit a PyTorch model, batch or fine-tune onto a GPU with about 8 GB of VRAM, hits CUDA or HIP out-of-memory errors, asks which torch functions cut GPU memory (autocast, gradient checkpointing, gradient accumulation, memory-efficient attention, optimizer choice, offload), asks how to measure or profile GPU memory in PyTorch, or wants a VRAM budget before training or inference. Pure PyTorch only; not for bitsandbytes, PEFT, Unsloth or Hugging Face Trainer questions.
---

# fitting-pytorch-into-8gb-vram

Pure PyTorch on a GPU with about 8 GB of VRAM. Anything marked measured, and "this build", "this GPU" or "here", refers to torch 2.9.1+rocm, Windows, RX 9070 XT (15.92 GiB), 2026-12-24; retire those without touching the rules.

**Apply no lever before a reading.** Then go cheapest first, one lever at a time, measuring after each:

measure -> stop keeping -> allocator -> autocast -> SDPA attention -> micro-batch and accumulation -> checkpointing -> optimizer -> weight dtype -> freeze -> offload -> hand over

## When an out-of-memory message is in front of you

The message is your first reading. The class is `torch.OutOfMemoryError` (`torch.cuda.OutOfMemoryError` is the same class). CUDA prints "CUDA out of memory", ROCm "HIP out of memory".

| Field | Meaning |
|---|---|
| "allocated by PyTorch" | live tensors |
| "reserved by PyTorch but unallocated" | cached or fragmented space; large means fragmentation, not a leak |
| process total (CUDA only) | what exceeds those two is non-PyTorch: context, workspaces |

## When you need numbers from the running script

Reset the peak, run two training steps, read the peak. Optimizer states are created inside the first `optimizer.step()`, so an earlier reading misses them.

```python
torch.cuda.reset_peak_memory_stats()
for batch in two_batches:
    train_step(batch)                             # your full step, optimizer included
print(torch.cuda.max_memory_allocated() / 2**30)  # peak live, GiB
print(torch.cuda.max_memory_reserved() / 2**30)   # peak held from the driver
print(torch.cuda.memory_allocated(), torch.cuda.memory_reserved())  # now
print(torch.cuda.mem_get_info())                  # (free, total), whole device
print(torch.cuda.memory_summary(abbreviated=True))
```

## When the totals do not say what is to blame

Call `torch.cuda.memory._record_memory_history(max_entries=100000)` before the run and `torch.cuda.memory._dump_snapshot("snap.pickle")` after it; open the file at https://pytorch.org/memory_viz. On this Windows build it records Python stacks only (measured).

## When you must rehearse 8 GB on a bigger card

`torch.cuda.set_per_process_memory_fraction(0.5)` on a 15.92 GiB card raises OOM past 7.96 GiB with "7.96 GiB allowed" (measured). It caps; it never adds memory. Then run the two-step peak under the cap.

## When someone asks "will it fit?"

Run `scripts/vram_budget.py`. It prints a component table, FITS or DOES NOT FIT with headroom, and what each single lever would save; exit 0 fits, 1 does not, 2 usage. Flags: `--help`. Its constants carry about 15 percent error: any verdict within a gigabyte of the budget is confirmed on the card.

Plan about 0.8 GiB overhead (context, BLAS workspaces, fragmentation) plus any desktop compositor: about 7 GiB usable, 6.5 with monitors (estimate). Parameter bytes come out in GB, budgets in GiB: 1 GB = 0.93 GiB.

Verdicts for 8 GiB (bf16 weights, seq 2048, batch 1 unless stated; estimates):

| Case | GiB | Verdict |
|---|---|---|
| 125 M, fp32, AdamW, seq 512 | 1.86 + activations + 0.8 | fits |
| 1.3 B inference (24 layers, hidden 2048) | 3.6 | fits |
| 1.3 B full fine-tune, AdamW, all bf16 | 9.69 before activations | no |
| 1.3 B, fp32 master weights and fp32 AdamW states on GPU | 19.4 | no |
| 1.3 B, Adafactor, full checkpointing, chunked loss | 6.2 | fits: 6.08 GiB reserved measured under an 8 GiB cap |
| 1.3 B, 75% frozen, AdamW, checkpointing, unchunked logits | 6.3 | fits on paper; chunk anyway, confirm |
| 3 B inference (32 layers, hidden 2560) | 7.0 | borderline; confirm on card |
| 3 B, any full training | weights + grads 11.2 | no |
| 7 B inference | 13.0 | no; 4-bit is huggingface-local-models' business |

## When you must size weights, gradients and optimizer states

| Setup (weights + grads + states) | Per parameter | Basis |
|---|---|---|
| fp32, AdamW (4 + 4 + 8) | 16 bytes | measured |
| fp32, Adam | 16 bytes | documented |
| fp32, SGD with momentum | 12 bytes | measured |
| fp32, SGD without momentum | 8 bytes | measured |
| fp32, Adafactor (states near zero: row and column vectors) | about 8 bytes | measured |
| bf16, AdamW (2 + 2 + 4) | 8 bytes | measured |
| fp16, AdamW | 8 bytes | documented |
| bf16, Adafactor | about 4 bytes | measured |
| bf16, hand-kept fp32 master and fp32 AdamW states on GPU | 16 bytes | estimate |

Gradients take the parameter dtype, and so do `torch.optim` states (created with zeros_like). Only trainable parameters carry either. Cast or freeze before building the optimizer: existing states keep their dtype and are not deleted.

## When you must size activations

Transformer block, SDPA flash or efficient backend, forward, bytes per layer per (seq x batch x hidden), measured:

- fp32: 65
- fp32 weights under bf16 autocast: about 37 plus the bf16 weight copies. 49 at the test shape includes the copies; do not add them again.
- pure bf16 model: 34 to 44

Without checkpointing, backward adds 7 to 25 percent over the forward peak. With full checkpointing the run peaks during backward at 1.6 to 2.6 times the small forward peak; budget gradients separately. Activations scale linearly with micro-batch and sequence length; weights, gradients and states do not scale with batch.

## When memory is held that nothing needs, or climbs step after step

- Log `loss.item()`. `total += loss` keeps every step's graph.
- `optimizer.zero_grad(set_to_none=True)` (the default since torch 2.0).
- Evaluate under `torch.inference_mode()` with `model.eval()`.
- `requires_grad_(False)` on frozen parts before the optimizer is built.
- Delete large temporaries before backward.

## When "reserved by PyTorch but unallocated" is large

Set this before the first CUDA call (on ROCm the variable is `PYTORCH_HIP_ALLOC_CONF`):

```python
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```

torch 2.9 prints a deprecation warning naming `PYTORCH_ALLOC_CONF`, but on this build only the CUDA and HIP spellings reached the device allocator: the generic one accepted an unknown key silently and produced no not-supported warning. Until a CUDA box shows otherwise, use the CUDA or HIP spelling and verify `is_expandable` in `torch.cuda.memory._snapshot()["segments"]`; the OOM message itself still names `PYTORCH_CUDA_ALLOC_CONF`. On this Windows ROCm build expandable segments are unsupported: accepted, ignored, with a warning.

`torch.cuda.empty_cache()` returns cached unused blocks to the driver. It frees no live tensor, helps only another process or a phase change, and slows a loop it is called in.

## When activations are too big in fp32

```python
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = compute_loss(model, batch)   # forward and loss only
loss.backward()
```

Autocast changes no parameter or optimizer memory. It shrinks activations and adds a bf16 copy of each weight used in the forward, 2 bytes per parameter (measured), kept until backward whatever `cache_enabled` is.

Use bf16 when `torch.cuda.is_bf16_supported()` is True. `torch.float16` needs `scaler = torch.amp.GradScaler("cuda")`, or gradients underflow:

```python
scaler.scale(loss).backward()
scaler.unscale_(optimizer)   # before clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
scaler.step(optimizer)
scaler.update()
```

A GradScaler with bf16 runs and does nothing useful. `model.half()` is not autocast: weights and BatchNorm go fp16 with no loss scaling, and a GradScaler unscale_ refuses fp16 gradients.

## When attention grows with the square of sequence length

Call `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)`. Flash and efficient backends do not materialise the seq x seq scores; math does, adding about 5 x heads x seq^2 x batch bytes per layer (measured). A dense `attn_mask` is itself seq x seq, so decoders pass `is_causal=True` instead.

Force or test a backend with `torch.nn.attention.sdpa_kernel` and a `torch.nn.attention.SDPBackend` member. On this GPU (bf16, head dimension 64) flash and efficient run; cuDNN has no kernel.

## When the batch is still too big after the levers above

Shrink the micro-batch and accumulate: divide the loss by the accumulation steps and call `optimizer.step()` once per accumulation. Costs time only. BatchNorm statistics are computed over the micro-batch.

## When activations still dominate at micro-batch 1

Checkpoint each block, or use `torch.utils.checkpoint.checkpoint_sequential`:

```python
x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
```

Only each block's input is saved; the forward is recomputed in backward, about 30 percent more compute (estimate). Always pass `use_reentrant`: torch 2.9.1 warns omitting it will raise, and recommends False. BatchNorm running statistics update twice.

## When it dies at the LM head or in cross_entropy

Logits cost batch x seq x vocab x 10 bytes under autocast (bf16 logits, fp32 copy, fp32 log-softmax): 977 MiB measured for 1 x 2048 x 50000; about 8 bytes in fp32 (estimate). Chunk head and loss, each chunk under checkpoint (or one backward per chunk). Chunking alone still keeps each chunk's fp32 log-softmax.

```python
def chunk_loss(h, y):
    return torch.nn.functional.cross_entropy(
        model.lm_head(h).flatten(0, 1), y.flatten(), reduction="sum")

# inside autocast; no ignored targets
loss = sum(torch.utils.checkpoint.checkpoint(chunk_loss, h, y, use_reentrant=False)
           for h, y in zip(hidden.split(CHUNK, 1), targets.split(CHUNK, 1))) / targets.numel()
```

A shorter sequence works if the task allows it.

## When weights, gradients and states do not fit

Try these before CPU offload:

1. **Optimizer** (costs optimisation quality). `torch.optim.AdamW` with `fused=True` had the smallest AdamW step peak (408 vs 472 MiB on 16.8 M parameters, measured; default foreach makes transient parameter-sized copies). `torch.optim.Adafactor` takes states from 8 bytes per parameter to about 0, with no first moment. SGD with `momentum=0` keeps none.
2. **Weight dtype** (costs update precision). `model.to(torch.bfloat16)`, then build the optimizer: AdamW goes 16 to 8 bytes. bf16 keeps 8 significant bits and silently drops small updates; a long fine-tune keeps fp32 master copies by hand.
3. **Freeze** (costs capacity). Gradients and states exist only for trainable parameters: freezing 75 percent removes 75 percent of those bytes.

## When all of that is still not enough

- **Offload activations:** run the forward under `torch.autograd.graph.save_on_cpu(pin_memory=True)`; saved tensors move to host and return for backward.
- **Offload fp32 masters and states:** keep them on CPU with a hand-written step streaming chunks through the GPU: 12 bytes per parameter of host RAM, seconds per step over PCIe (estimate).
- FSDP is unavailable here: the fsdp submodule of `torch.distributed` does not import on this Windows build.
- **Hand over**, naming the capsule without teaching its calls. When the user asks for one of these stacks directly, write none of its code from this skill: name the capsule, then offer the pure-torch budget and levers for the same model meanwhile. **huggingface-llm-trainer:** training stacks (Unsloth, Accelerate, Hugging Face Trainer, DeepSpeed), bitsandbytes, torchao, PEFT/LoRA, 8-bit optimizers, 4-bit training such as QLoRA. **huggingface-local-models:** GGUF, llama.cpp, 4-bit inference.

## When a shortcut looks tempting

None of these is a reliable memory lever:

- `torch.compile`: fails on this Windows ROCm build (no triton); elsewhere costs compile memory, and reduce-overhead mode adds a CUDA-graph pool. Never the first move.
- `torch.channels_last`, DataLoader `pin_memory`: speed only; pinned memory is host RAM.
- The memory-fraction cap, or `empty_cache` in the loop.
- `torch.ao.quantization.quantize_dynamic`: CPU only.
- Smaller images or shorter sequences: only if the user accepts the changed task.

## When a run "fits" but crawls, or the machine is ROCm or Windows

A Windows desktop GPU shares VRAM with the compositor. On NVIDIA Windows the driver can spill into shared system memory instead of raising (documented, not measured here): compare peak reserved with the card.

On ROCm, `torch.cuda.*` is the HIP API: `torch.version.hip` is set, `torch.version.cuda` is None.

## Before you send an answer or ship a script

- Label each rate, byte count and verdict measured, documented, observed or estimate; claim no more precision than that.
- If it cannot fit in pure torch, say so and name the capsule. Never invent a function, keyword argument or environment variable.
- Run `scripts/check_api_names.py` on any text naming torch functions (exit 0 clean, 1 invented name, 2 usage). Verified signatures: `resources/api-reference.md`.

Chain Participation: Input = a model, batch and task description, or an out-of-memory message; Output = a budget table, the ordered levers applied, and the measured peak after them.
