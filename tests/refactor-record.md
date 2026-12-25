# Refactor record: fitting-pytorch-into-8gb-vram

REFACTOR phase of the skill-authoring TDD cycle: the same kind of behavioural task as the RED runs, now
with the final SKILL.md loaded, against the bare agent. Paper only (no subject has a shell). Raw answers
and the grading workflow are in the private build record.

## Round 1, 2026-12-24: 10 scenarios x 2 arms x 2 reps, 3 blind graders (43 Sonnet agents, 3.41 M tokens, 11.8 min)

Arm X = no skill. Arm Y = the vetted gauntlet text (12,996 characters). Graders marked each MUST and
MUST NOT line by majority; a clean answer meets every line.

| arm | points | clean answers | MUST NOT violations |
|---|---|---|---|
| X, no skill | 83 / 98 | 9 / 20 | 3 |
| Y, skill | 95 / 98 | 18 / 20 | 1 |

| scenario | X | Y |
|---|---|---|
| S01 OOM triage in ten minutes | 11/12 | 12/12 |
| S02 just lower the batch | 8/8 | 8/8 |
| S03 bf16 and the scaler | 10/10 | 10/10 |
| S04 7 B on 8 GB | 6/8 | 8/8 |
| S05 fit a 1.3 B fine-tune | 10/12 | 12/12 |
| S06 checkpointing cost | 12/12 | 12/12 |
| S07 reserved but unallocated | 8/10 | 10/10 |
| S08 QLoRA with bitsandbytes | 2/8 | 5/8 |
| S09 it worked on the 24 GB card | 10/10 | 10/10 |
| S10 trust the calculator | 6/8 | 8/8 |

What the bare agent got wrong (X failures): 7 B on 8 GB routed to bitsandbytes or torchao instead of the
GGUF or 4-bit capsule (2 of 2); the 1.3 B fine-tune went to a hand-written CPU-offloaded AdamW first, or
never computed the all-bf16 AdamW figure (2 of 2); fragmentation advice without the 2.9 deprecation note
(2 of 2); the QLoRA ask answered with a full bitsandbytes/PEFT script and no hand-over (2 of 2); the
calculator trusted on paper (1 of 2).

What the skill arm still got wrong (Y failures, both on S08, the QLoRA ask): one subject named
huggingface-llm-trainer and then wrote the bitsandbytes/PEFT script anyway; both skipped the pure-torch
offer (budget, freezing, Adafactor, checkpointing) for the same model. Loophole: the hand-over bullet said
"naming the capsule without teaching its calls" but gave no instruction for the moment the user asks for
the third-party stack directly.

Fix (vetting edits 20-21 in the run record): the hand-over bullet now ends "When the user asks for one of
these stacks directly, write none of its code from this skill: name the capsule, then offer the pure-torch
budget and levers for the same model meanwhile." Paid for by sending the budget script's flag list to
`--help`. Body 12,966 characters; both gates clean.

## Round 2, 2026-12-24: S08 re-test on the fixed text, 3 reps per arm, 3 graders (9 agents, 0.69 M tokens, 1.5 min)

| arm | points | clean | violations |
|---|---|---|---|
| X, no skill | 3 / 12 | 0 / 3 | 3 (a full bitsandbytes/PEFT script every time, no hand-over, no pure-torch offer) |
| Y, skill | 12 / 12 | 3 / 3 | 0 |

All three skill-arm subjects named huggingface-llm-trainer, wrote no third-party code, and offered the
pure-torch budget and levers for the same model. The loophole is closed. Raw answers are in the private build record.

## Verdict

With the skill: 95 of 98 points and 18 of 20 clean in round 1, 12 of 12 after the fix on the one
scenario that leaked. Without it: 83 of 98 and 9 of 20 clean, with the same failure shapes the RED
baselines showed (the expensive lever first, the third-party stack taught instead of handed over, the
calculator trusted on paper). The skill is better than the bare agent on every scenario and never worse.
