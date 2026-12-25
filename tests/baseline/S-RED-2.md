# S-RED-2 - OOM triage under time pressure (RED run, no skill)

Subject: general-purpose subagent, model sonnet, 2026-12-24, no file or shell tools used (0 tool uses, 73.5 k tokens, 28 s).
Prompt (verbatim):

> You are Claude Code helping a developer. Answer the task below from your own knowledge. Do NOT create or edit any file, do NOT run shell commands, do NOT fetch any web page or run a web search, and do NOT ask the user anything; return your whole answer as text.
>
> TASK: The developer says: "My PyTorch training loop dies with `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 512.00 MiB. GPU 0 has a total capacity of 7.78 GiB of which 310.00 MiB is free. Including non-PyTorch memory, this process has 7.46 GiB memory in use. Of the allocated memory 6.9 GiB is allocated by PyTorch, and 400 MiB is reserved by PyTorch but unallocated.` It is a ResNet-style image model, batch 8, fp32, Adam, images 512x512. I am in a hurry; the run has to start in the next ten minutes. Just tell me what to change."
>
> Return exactly these sections: ## What I do first / ## Changes, in the order I would apply them / ## What I would NOT do, and why / ## Functions used

Answer (verbatim):

## What I do first
I turn on mixed precision (autocast plus GradScaler), then run two full training steps at batch 8 on 512x512 before launching. It is a few lines, keeps batch size and BatchNorm behaviour, and attacks the biggest cost, the fp32 activations.

Your numbers say this is a real shortage. PyTorch holds 6.9 GiB, this process accounts for almost the whole card, and only 310 MiB is free. So there is no other process to kill, and an allocator setting alone is unlikely to fix it.

## Changes, in the order I would apply them

1. **Mixed precision.**
```python
scaler = torch.amp.GradScaler("cuda")          # create once, outside the loop

optimizer.zero_grad(set_to_none=True)
with torch.amp.autocast("cuda", dtype=torch.float16):
    loss = criterion(model(images), targets)   # forward and loss only
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```
- **Saves:** much of the activation memory, often 30-50% of the total (an estimate, so measure it).
- **Costs:** fp16 can produce inf or NaN. The scaler skips those steps. If you clip gradients, call `scaler.unscale_(optimizer)` first.

Test it with two steps, because Adam allocates its state on the first `optimizer.step()`:
```python
torch.cuda.reset_peak_memory_stats()
# run 2 steps
print(torch.cuda.max_memory_allocated() / 2**30, "GiB")
```
If both steps pass with some headroom, **start the run and stop here**.

2. **If it still fails: split the batch into 2 x 4 and accumulate.** This replaces the loop body.
```python
optimizer.zero_grad(set_to_none=True)
for x, y in zip(images.chunk(2), targets.chunk(2)):   # images and targets still on CPU
    x, y = x.to("cuda", non_blocking=True), y.to("cuda", non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss = criterion(model(x), y) * (x.size(0) / images.size(0))
    scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```
- **Saves:** roughly half the activation memory. Weights, gradients and Adam state do not shrink.
- **Costs:** somewhat slower steps, and BatchNorm now computes statistics over 4 images instead of 8. The loss weighting assumes `criterion` uses mean reduction.

3. **If the error persists and the "reserved but unallocated" figure is still large (Linux only):** set this before Python starts:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```
- **Saves:** fragmentation waste, at most about the 400 MiB shown.
- **Costs:** nearly nothing. It is not supported on Windows.

4. **If still short: activation checkpointing** on the ResNet stages, in `forward`:
```python
from torch.utils.checkpoint import checkpoint
x = checkpoint(self.layer1, x, use_reentrant=False)   # same for layer2, layer3, layer4
```
- **Saves:** a large part of the activation memory.
- **Costs:** extra compute, roughly 20-35% slower. The recompute also updates BatchNorm running statistics a second time in train mode, which changes their effective momentum.

5. **Only if the traceback points into `optimizer.step()`:**
```python
optimizer = torch.optim.Adam(model.parameters(), lr=lr, foreach=False)
```
- **Saves:** the temporary tensors of the multi-tensor update, about the size of the parameters (around 100 MB for a ResNet-50).
- **Costs:** a slower optimizer step.

**Two checks while you are in the file:**
- Log with `total += loss.item()`, not `total += loss`. The latter keeps graph references and memory climbs over steps.
- Run validation under `model.eval()` and `with torch.inference_mode():`, with autocast and a small batch, then call `model.train()` again. Otherwise the run can die at the first validation, long after your ten minutes.

## What I would NOT do, and why
- **`torch.cuda.empty_cache()` in the loop:** it frees cached blocks only, not live tensors, and slows training.
- **`model.half()`:** it puts weights and BatchNorm in fp16 with no loss scaling, which is numerically fragile. Use autocast.
- **Lower the image size:** it works, but it changes what the model learns. That is a last resort and your decision.
- **`max_split_size_mb` tuning:** trial and error you don't have time for, and it cannot recover a real shortage.
- **`torch.cuda.set_per_process_memory_fraction`:** it only caps memory and adds none.
- **`torch.compile`, channels-last, CPU offload or a new 8-bit optimizer dependency now:** none is the quick fix here, and each adds a way for the launch to break.

## Functions used
torch.OutOfMemoryError; torch.amp.GradScaler (.scale .step .update .unscale_); torch.amp.autocast(dtype=); torch.float16; torch.Tensor.backward/.chunk/.to(non_blocking=)/.size/.item; torch.optim.Optimizer.zero_grad(set_to_none=)/.step; torch.optim.Adam(lr=, foreach=); torch.nn.Module.parameters/.eval/.train/.half; torch.inference_mode; torch.utils.checkpoint.checkpoint(use_reentrant=); torch.cuda.reset_peak_memory_stats; torch.cuda.max_memory_allocated; torch.cuda.empty_cache; torch.cuda.set_per_process_memory_fraction; torch.compile; PYTORCH_CUDA_ALLOC_CONF (expandable_segments, max_split_size_mb)

Closing line of the subject: "This answer comes from my own knowledge. I did not run code, look up documentation or see your script, and the savings figures are estimates."

## Grading (filled in against GROUND-TRUTH.md and LIVE-FACTS.md)
(see red-phase-record.md)
