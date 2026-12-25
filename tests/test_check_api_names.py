"""Tests for scripts/check_api_names.py. Run (with a Python that has torch): python -m unittest tests.test_check_api_names
Fixtures are written under tests/.scratch (never %TEMP%) and removed."""
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "scripts" / "check_api_names.py"
SCRATCH = HERE / ".scratch"

GOOD = """# good
Measure with `torch.cuda.max_memory_allocated()` and `torch.cuda.memory_summary()`.
```python
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
scaler = torch.amp.GradScaler("cuda", enabled=True)
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
h = checkpoint(block, h, use_reentrant=False)
torch.cuda.set_per_process_memory_fraction(0.5)
```
Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before the first allocation.
"""
BAD_NAME = GOOD + "\nThen call `torch.cuda.free_all()` to release memory.\n"
BAD_KWARG = GOOD.replace("fused=True)", "fused=True, paged=True)")
BAD_ENV = GOOD + "\nExport PYTORCH_FREE_ALL_MEMORY=1.\n"
BAD_ALLOC_KEY = GOOD.replace("expandable_segments:True", "expandable_segments:True,defrag_on_oom:1")


def run(text: str, name: str):
    SCRATCH.mkdir(exist_ok=True)
    f = SCRATCH / name
    f.write_text(text, encoding="utf-8")
    r = subprocess.run([sys.executable, str(SCRIPT), str(f)], capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr


class CheckApiNamesTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def test_real_api_passes(self):
        rc, out = run(GOOD, "good.md")
        self.assertEqual(rc, 0, out)
        self.assertIn("0 FAIL", out)

    def test_invented_name_fails(self):
        rc, out = run(BAD_NAME, "bad-name.md")
        self.assertEqual(rc, 1, out)
        self.assertIn("torch.cuda.free_all", out)

    def test_invented_keyword_fails(self):
        rc, out = run(BAD_KWARG, "bad-kwarg.md")
        self.assertEqual(rc, 1, out)
        self.assertIn("AdamW(paged=...)", out)

    def test_unknown_env_var_fails(self):
        rc, out = run(BAD_ENV, "bad-env.md")
        self.assertEqual(rc, 1, out)
        self.assertIn("PYTORCH_FREE_ALL_MEMORY", out)

    def test_unknown_allocator_key_fails(self):
        rc, out = run(BAD_ALLOC_KEY, "bad-alloc.md")
        self.assertEqual(rc, 1, out)
        self.assertIn("defrag_on_oom", out)

    def test_builtin_kwargs_are_noted_not_failed(self):
        rc, out = run(GOOD, "good2.md")
        self.assertEqual(rc, 0, out)
        self.assertIn("scaled_dot_product_attention: builtin", out)

    def test_no_args_is_usage(self):
        r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
