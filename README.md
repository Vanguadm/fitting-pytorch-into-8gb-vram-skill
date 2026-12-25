# fitting-pytorch-into-8gb-vram

A Claude Code skill for making PyTorch models train or run on a GPU with about 8 GB of VRAM, in pure
PyTorch. It carries measured numbers (bytes per parameter per optimizer and dtype, activation bytes per
layer per token, the logits spike), a lever ladder ordered by what each lever costs, the traps seen live,
and two scripts: a VRAM budget calculator and a gate that live-imports every torch name a text cites.

Measured on torch 2.9.1 (ROCm build, Windows, a 16 GiB card capped to 8 GiB); the rules are general, the
machine-bound observations are labelled and dated inside `SKILL.md`.

## Install

Clone or copy this folder into your Claude Code skills directory under the skill's name:

```
git clone https://github.com/Vanguadm/fitting-pytorch-into-8gb-vram-skill ~/.claude/skills/fitting-pytorch-into-8gb-vram
```

Claude Code picks the skill up at the next session. The frontmatter in `SKILL.md` holds the triggers.

## The scripts

`scripts/vram_budget.py` needs only Python:

```
python scripts/vram_budget.py --params 1.3e9 --dtype bf16 --optimizer adafactor --seq 2048 --hidden 2048 --layers 24 --vocab 50000 --checkpointing full --loss-chunk 256
python scripts/vram_budget.py --params 7e9 --dtype bf16 --inference --hidden 4096 --layers 32 --seq 4096
python scripts/vram_budget.py --help
```

It prints the component table, FITS or DOES NOT FIT with headroom, and what each single lever would save.
Exit 0 fits, 1 does not fit, 2 usage. Its constants carry about 15 percent error: confirm any verdict within
a gigabyte of the budget on the card (reset the peak, run two steps, read `torch.cuda.max_memory_allocated`).

`scripts/check_api_names.py` needs a Python with torch installed. It resolves every dotted `torch.` name and
every keyword argument in the files you give it against the installed library, and fails on an invented one:

```
python scripts/check_api_names.py SKILL.md resources/api-reference.md
```

## Tests

```
python -m unittest tests.test_vram_budget            # 20 tests, no torch needed
python -m unittest tests.test_check_api_names        # 7 tests, needs torch
```

## How it was made

Written by a blind gauntlet of 60 builder agents with distinct lenses, culled and ranked by 10 judges
against a 27-item contract derived from measurements, then vetted by hand and by an outside model review,
then pressure-tested against an agent with no skill (95 of 98 points and 18 of 20 clean answers with the
skill, 83 of 98 and 9 of 20 without). `tests/red-phase-record.md` holds the baseline runs that justify the
skill; `tests/refactor-record.md` holds the pressure test.

## License

MIT. See `LICENSE`.
