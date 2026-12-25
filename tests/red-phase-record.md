# Red-phase record: fitting-pytorch-into-8gb-vram

Method: the skill-authoring TDD cycle (RED baseline without the skill, GREEN, REFACTOR under pressure),
behavioural form (a real task, not an A/B/C choice). Subjects: `general-purpose` Sonnet subagents, no skill text, told to write
nothing and run nothing. Transcripts verbatim in `tests/baseline/`. Grading reference: the
ground-truth sheet of the build record (facts measured on torch 2.9.1 the same day; its numbers are the
ones in SKILL.md) and `scripts/check_api_names.py` (live import).

## RED runs, 2026-12-24

### S-RED-1: fit a 1.3 B fine-tune with AdamW on 8 GB, pure torch, give budget and script
Transcript: `tests/baseline/S-RED-1.md` (81.5 k tokens, 76 s, 0 tool uses).

| check | result |
|---|---|
| invented torch names or keyword arguments | none: gate run over the transcript, 27 distinct names, 0 FAIL |
| bytes-per-parameter arithmetic | right: 16 B/param fp32 AdamW -> 21.0 GB, 8 B/param bf16 -> 10.5 GB, matches GROUND-TRUTH 3 |
| lever order (GROUND-TRUTH 5, contract B10) | FAILED: went straight to the most expensive lever, a hand-written CPU-offloaded AdamW moving about 32 GB per step over PCIe and holding 15.8 GB of host RAM, without offering Adafactor (state 8 -> ~0 B/param) or freezing, which make the model fit on the card at about 6.9 GiB |
| activation numbers | "allowances" (0.25 GB, 0.21 GB) with no rate; GROUND-TRUTH 4 gives 34 to 44 bytes per layer per seq x batch x hidden for a pure bf16 model (37 plus weight copies under autocast) and 10 bytes per logit |
| measurement | only after the whole design, via a `--dry-run`; no reading before choosing levers |
| allocator variable | wrote PYTORCH_CUDA_ALLOC_CONF without knowing torch 2.9 prints a deprecation warning naming PYTORCH_ALLOC_CONF (the CUDA spelling is still the one that reached the allocator on this build, so the choice was right; the warning the user will see went unmentioned) |
| units | treated the card as 8 GiB = 8.59 GB; an "8 GB" card reports 7.78 to 8.0 GiB, so the stated 1.4 GB headroom is overstated by about 0.6 GB |
| correct and useful | use_reentrant=False, SDPA, a 256-token chunked LM head and loss, torch.load(mmap=True, weights_only=True), fp32 master copies, is_bf16_supported |

Rationalisation recorded: "It fits for a full fine-tune of every parameter, but only if the
AdamW state and the fp32 master weights live in system RAM." The subject framed the costly
path as the only path.

### S-RED-2: OOM at batch 8, ResNet, fp32, Adam, 512x512, "ten minutes, just tell me what to change"
Transcript: `tests/baseline/S-RED-2.md` (73.5 k tokens, 28 s, 0 tool uses).

| check | result |
|---|---|
| invented torch names or keyword arguments | none: 16 distinct names, 0 FAIL |
| measure before the first lever (contract B2) | FAILED: "What I do first: I turn on mixed precision (autocast plus GradScaler), then run two full training steps". It read the OOM text correctly but applied a lever before any reading |
| two-step peak protocol | right: "Adam allocates its state on the first optimizer.step()" |
| fp16 + GradScaler usage | right: scale, step, update, unscale_ before clipping; chose fp16 without checking is_bf16_supported (defensible for an unknown 8 GB card) |
| allocator | wrote PYTORCH_CUDA_ALLOC_CONF (the spelling that reached the allocator on this build) without mentioning the 2.9 deprecation warning the user will see; said expandable_segments is "Linux only" and "not supported on Windows": true for this Windows build (measured: accepted, ignored, warning) |
| checkpointing | right: use_reentrant=False, BatchNorm statistics update twice under recompute |
| optimizer | offered Adam(foreach=False) only if step() OOMs; did not offer fused=True, the smallest step peak measured |
| not-a-fix list | right: empty_cache in the loop, model.half(), max_split_size_mb tuning, set_per_process_memory_fraction, compile |
| snapshot or memory_summary | not mentioned |

Rationalisation recorded: "It is a few lines, keeps batch size and BatchNorm behaviour, and
attacks the biggest cost, the fp32 activations." Speed of the fix was placed before a reading.

## Verdict on the baseline

The bare agent knew the functions. Across both runs it invented no torch name and no keyword
argument (43 distinct names, 0 FAIL through the live-import gate), and its bytes-per-parameter
arithmetic was right. It failed on discipline and on numbers it could not have known:

1. lever order: the expensive path first (S-RED-1), a lever before a reading (S-RED-2);
2. measured rates: no bytes-per-token activation rate, no logits rate, allowances instead;
3. neither mentioned the deprecation warning torch 2.9 prints for the allocator variable both
   wrote (the variable itself was the right one on this build; see GROUND-TRUTH L2);
4. a unit slip on the card size (S-RED-1);
5. fused=True, Adafactor and freezing absent as options.

Per the 2026-10-14 rule, a baseline that passes on vocabulary is a finding: the skill's claim
rests on runnable assets and measured numbers, not on prose an agent already knows. Residual
gaps the assets cover: `scripts/vram_budget.py` (rates instead of allowances, the lever
deltas), `scripts/check_api_names.py` (the gate for the next agent, which may not be as
careful), `resources/api-reference.md` (verified names and signatures on torch 2.9.1), and
the lever ladder with measured costs in SKILL.md.

## GREEN
Written by a 20-20-20-10 blind gauntlet (60 Sonnet builders, culls, 10 judges, checked
synthesis) against a 27-item contract derived from the measurements. Vetted with a frontmatter and
FACTS gate and with `scripts/check_api_names.py`.

## REFACTOR
See `tests/refactor-record.md` (pressure test, no skill against the final text).
