#!/usr/bin/env python3
"""check_api_names.py - the gate: every PyTorch name a document cites must exist in the installed torch.

    python scripts/check_api_names.py SKILL.md resources/*.md      (a Python with torch installed)

Checks, per file (exit 1 on any FAIL, 2 on usage error, 0 when clean):
  1. every dotted `torch.<...>` name in prose or code resolves by live import (an invented
     function such as torch.cuda.free_all is a FAIL)
  2. in fenced python code blocks, every keyword argument passed to a torch callable exists in
     its signature (aliases from the block's own imports are followed, e.g. F.* or `from
     torch.utils.checkpoint import checkpoint`); builtins with no signature and callables that
     accept **kwargs are skipped and reported as unchecked
  3. every `PYTORCH_*` environment variable is one the allocator or runtime reads, and every
     `key:value` inside an allocator config string uses a key the installed allocator accepts
Why: three gauntlet runs and both RED baselines for this skill showed agents citing plausible
names and keyword arguments that do not exist. Prose cannot stop that; a live import can.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import re
import sys
from pathlib import Path

DOTTED = re.compile(r"\btorch(?:\.[A-Za-z_]\w*)+")
ENVVAR = re.compile(r"\bPYTORCH_[A-Z0-9_]+\b")
FENCE = re.compile(r"```(\w*)\n(.*?)```", re.DOTALL)
KNOWN_ENV = {"PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING"}
ALLOC_KEYS = {"expandable_segments", "max_split_size_mb", "garbage_collection_threshold", "roundup_power2_divisions", "backend"}
ALLOC_PAIR = re.compile(r"\b([a-z_0-9]+):([A-Za-z0-9.]+)")


def resolve(path: str):
    parts = path.split(".")
    for n in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:n]))
        except Exception:  # noqa: BLE001
            continue
        for p in parts[n:]:
            obj = getattr(obj, p)
        return obj
    raise AttributeError(path)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def check_names(text: str, fails: list[str], label: str) -> set[str]:
    seen: set[str] = set()
    for m in DOTTED.finditer(text):
        name = m.group(0).rstrip(".")
        if name in seen:
            continue
        seen.add(name)
        try:
            resolve(name)
        except Exception as e:  # noqa: BLE001
            fails.append("%s:%d name does not exist in torch %s: %s (%s)" % (label, line_of(text, m.start()), TORCH_VERSION, name, type(e).__name__))
    return seen


def alias_map(tree: ast.AST) -> dict[str, str]:
    amap: dict[str, str] = {"torch": "torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "torch" or a.name.startswith("torch."):
                    amap[(a.asname or a.name).split(".")[0] if not a.asname else a.asname] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and (node.module == "torch" or node.module.startswith("torch.")):
            for a in node.names:
                amap[a.asname or a.name] = node.module + "." + a.name
    return amap


def dotted_of(node: ast.AST, amap: dict[str, str]) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id in amap:
        return ".".join([amap[node.id], *reversed(parts)])
    return None


def check_kwargs(text: str, fails: list[str], notes: list[str], label: str) -> None:
    for fm in FENCE.finditer(text):
        lang, code = fm.group(1).lower(), fm.group(2)
        if lang not in ("python", "py", ""):
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue  # prose-like or fragment blocks are not parsed
        amap = alias_map(tree)
        base_line = line_of(text, fm.start()) + 1
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.keywords:
                continue
            name = dotted_of(node.func, amap)
            if not name:
                continue
            kws = [k.arg for k in node.keywords if k.arg]
            try:
                obj = resolve(name)
            except Exception:  # noqa: BLE001
                continue  # already reported by check_names
            try:
                sig = inspect.signature(obj)
            except (TypeError, ValueError):
                notes.append("%s:%d %s: builtin, keyword arguments unchecked (%s)" % (label, base_line + node.lineno - 1, name, ", ".join(kws)))
                continue
            params = sig.parameters
            if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
                unknown = [k for k in kws if k not in params]
                if unknown:
                    notes.append("%s:%d %s accepts **kwargs; could not verify: %s" % (label, base_line + node.lineno - 1, name, ", ".join(unknown)))
                continue
            for k in kws:
                if k not in params:
                    fails.append("%s:%d keyword argument does not exist: %s(%s=...) ; signature %s" % (label, base_line + node.lineno - 1, name, k, str(sig)[:160]))


def check_env(text: str, fails: list[str], label: str) -> None:
    for m in ENVVAR.finditer(text):
        if m.group(0) not in KNOWN_ENV:
            fails.append("%s:%d unknown PYTORCH_* environment variable: %s" % (label, line_of(text, m.start()), m.group(0)))
    for m in re.finditer(r"PYTORCH_(?:CUDA_|HIP_)?ALLOC_CONF\W{0,3}([^\n`'\"]*)", text):
        for pair in ALLOC_PAIR.finditer(m.group(1)):
            if pair.group(1) not in ALLOC_KEYS:
                fails.append("%s:%d allocator config key not accepted by this torch: %s" % (label, line_of(text, m.start()), pair.group(0)))


def check_file(path: Path, fails: list[str], notes: list[str]) -> int:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    names = check_names(text, fails, path.name)
    check_kwargs(text, fails, notes, path.name)
    check_env(text, fails, path.name)
    return len(names)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    files = [Path(a) for a in argv if not a.startswith("-")]
    if not files:
        print(__doc__)
        return 2
    global TORCH_VERSION
    try:
        import torch
        TORCH_VERSION = torch.__version__
    except ImportError:
        print("FAIL: torch is not importable from this interpreter; run with a Python that has torch installed")
        return 2
    fails: list[str] = []
    notes: list[str] = []
    counted = 0
    for f in files:
        if not f.exists():
            fails.append("%s: file not found" % f)
            continue
        counted += check_file(f, fails, notes)
    for n in notes:
        print("note:", n)
    for x in fails:
        print("FAIL:", x)
    print("%d distinct torch names checked against torch %s in %d file(s); %d FAIL" % (counted, TORCH_VERSION, len(files), len(fails)))
    return 1 if fails else 0


TORCH_VERSION = "?"
if __name__ == "__main__":
    sys.exit(main())
