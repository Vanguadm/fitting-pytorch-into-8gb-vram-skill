"""Tests for scripts/vram_budget.py (arithmetic only; no GPU). Run: python -m unittest tests.test_vram_budget"""
import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "scripts" / "vram_budget.py"
spec = importlib.util.spec_from_file_location("vram_budget", SCRIPT)
vb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vb)
GiB = 2**30


def args(**kw):
    base = dict(params=1.3e9, dtype="bf16", optimizer="adamw", trainable_fraction=1.0, master_fp32=False, autocast=False,
                batch=1, seq=2048, hidden=2048, layers=24, heads=32, vocab=50000, attention="sdpa", checkpointing="none",
                loss_chunk=0, inference=False, kv_ratio=1.0, budget_gib=8.0, overhead_gib=0.8)
    base.update(kw)
    return base


class BudgetArithmetic(unittest.TestCase):
    def test_bf16_adamw_states_inherit_dtype(self):
        c = vb.compute(args())["components"]
        self.assertAlmostEqual(c["weights"], 2.6e9)
        self.assertAlmostEqual(c["gradients"], 2.6e9)
        self.assertAlmostEqual(c["optimizer state (adamw)"], 5.2e9)  # 2 states x 2 bytes

    def test_full_1p3b_adamw_does_not_fit_8gib(self):
        self.assertFalse(vb.compute(args())["fits"])

    def test_master_fp32_adds_fp32_copies_and_fp32_states(self):
        c = vb.compute(args(master_fp32=True))["components"]
        self.assertAlmostEqual(c["fp32 master weights"], 5.2e9)
        self.assertAlmostEqual(c["optimizer state (adamw)"], 10.4e9)

    def test_fp32_autocast_cache_is_two_bytes_per_param(self):
        c = vb.compute(args(dtype="fp32", autocast=True, params=1e8))["components"]
        self.assertAlmostEqual(c["autocast weight cache (bf16 copies)"], 2e8)

    def test_activation_formula_sdpa(self):
        c = vb.compute(args(params=1e6, layers=4, seq=1024, batch=2, hidden=1024, vocab=1))["components"]
        self.assertAlmostEqual(c["activations"], 4 * 1024 * 2 * 1024 * 40.0)

    def test_checkpointing_keeps_one_input_per_layer_plus_one_layer(self):
        a = args(params=1e6, layers=4, seq=1024, batch=2, hidden=1024, vocab=1, checkpointing="full")
        c = vb.compute(a)["components"]
        sbh = 1024 * 2 * 1024
        self.assertAlmostEqual(c["activations (full checkpointing)"], 4 * sbh * 2 + sbh * 40.0)

    def test_math_attention_adds_scores(self):
        base = vb.compute(args(params=1e6, vocab=1))["components"]["activations"]
        math_ = vb.compute(args(params=1e6, vocab=1, attention="math"))["components"]["activations"]
        self.assertAlmostEqual(math_ - base, 24 * 5.0 * 32 * 2048**2 * 1)

    def test_logits_spike_is_counted(self):
        c = vb.compute(args(params=1e6))["components"]
        self.assertAlmostEqual(c["logits + loss"], 2048 * 50000 * 10.0)

    def test_small_model_fp32_fits(self):
        r = vb.compute(args(params=1.25e8, dtype="fp32", seq=512, hidden=768, layers=12, vocab=50000))
        self.assertTrue(r["fits"], r)

    def test_inference_7b_bf16_does_not_fit_and_3b_does(self):
        self.assertFalse(vb.compute(args(params=7e9, inference=True, hidden=4096, layers=32, seq=2048))["fits"])
        self.assertTrue(vb.compute(args(params=3e9, inference=True, hidden=2560, layers=32, seq=2048))["fits"])

    def test_kv_cache_formula(self):
        c = vb.compute(args(params=1, inference=True, hidden=4096, layers=32, seq=2048, batch=1, kv_ratio=0.25))["components"]
        self.assertAlmostEqual(c["kv_cache"], 2 * 32 * 2048 * 4096 * 2 * 0.25)

    def test_levers_report_positive_savings(self):
        a = args(dtype="fp32", batch=4)
        lv = dict(vb.levers(a, vb.compute(a)))
        self.assertGreater(lv["weights, grads and states to bf16"], 0)
        self.assertGreater(lv["full activation checkpointing"], 0)
        self.assertGreater(lv["halve the micro-batch (accumulate x2)"], 0)

    def test_cli_json_and_exit_code(self):
        r = subprocess.run([sys.executable, str(SCRIPT), "--params", "1.3e9", "--json"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertFalse(json.loads(r.stdout)["fits"])
        r = subprocess.run([sys.executable, str(SCRIPT), "--params", "1.25e8", "--dtype", "fp32", "--seq", "512", "--hidden", "768", "--layers", "12"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("FITS", r.stdout)

    def test_bad_input_is_usage_error(self):
        r = subprocess.run([sys.executable, str(SCRIPT), "--params", "0"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)


class CalibrationConstants(unittest.TestCase):
    def test_autocast_rate_sits_between_fp32_and_pure16(self):
        self.assertEqual(vb.ACT_BYTES["fp32"], 65.0)
        self.assertEqual(vb.ACT_BYTES["autocast"], 37.0)  # 49 measured inside the context, minus 12 of bf16 weight copies at that shape
        self.assertLess(vb.ACT_BYTES["autocast"], vb.ACT_BYTES["pure16"])

    def test_autocast_weight_copies_counted_once(self):
        a = args(params=1e8, dtype="fp32", autocast=True, layers=4, seq=1024, batch=2, hidden=1024, vocab=1)
        c = vb.compute(a)["components"]
        self.assertAlmostEqual(c["autocast weight cache (bf16 copies)"], 2e8)
        self.assertAlmostEqual(c["activations"], 4 * 1024 * 2 * 1024 * 37.0)

    def test_autocast_mode_uses_fp32_saved_inputs(self):
        a = args(params=1e6, dtype="fp32", autocast=True, layers=4, seq=1024, batch=2, hidden=1024, vocab=1, checkpointing="full")
        c = vb.compute(a)["components"]
        sbh = 1024 * 2 * 1024
        self.assertAlmostEqual(c["activations (full checkpointing)"], 4 * sbh * 4 + sbh * 37.0)

    def test_chunked_loss_keeps_one_chunk_of_logits_live(self):
        c = vb.compute(args(params=1, layers=0, loss_chunk=256))["components"]
        self.assertAlmostEqual(c["logits + loss (chunked, 256 tokens live)"], 1 * 256 * 50000 * 10.0)

    def test_ground_truth_table_row_1p3b_adafactor_chunked(self):
        # GROUND-TRUTH section 6: 2.42 + 2.42 + ~0 + 0.34 + 0.25 + 0.8 = 6.2 GiB, fits on paper
        r = vb.compute(args(optimizer="adafactor", checkpointing="full", loss_chunk=256))
        self.assertTrue(r["fits"])
        self.assertAlmostEqual(r["total_gib"], 6.2, delta=0.15)

    def test_measured_logits_spike_reproduced(self):
        c = vb.compute(args(params=1, dtype="bf16", seq=2048, batch=1, vocab=50000, layers=0))["components"]
        self.assertAlmostEqual(c["logits + loss"] / 2**20, 976.6, delta=1.0)


if __name__ == "__main__":
    unittest.main()
