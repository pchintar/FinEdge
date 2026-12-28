import tempfile
import unittest
from pathlib import Path
import numpy as np

from deployment.quantize_dory import (adapter_pairs, audit_counts, audit_sum,
                                      protected_types, imatrix_data, read_model)
from deployment.bench_gguf import numeric_counts


class QuantizationTests(unittest.TestCase):
    def setUp(self):
        self.names = {
            "blk.0.ffn_up.weight": ("BF16", 1024, (32, 32)),
            "blk.1.attn_k.weight": ("BF16", 1024, (32, 32)),
            "blk.2.ffn_down.weight": ("BF16", 1024, (32, 32)),
            "state_update.weight": ("BF16", 1024, (32, 32)),
            "blk.1.ssm_alpha.weight": ("BF16", 128, (32, 4)),
            "blk.1.loop_gamma.weight": ("BF16", 128, (32, 4)),
            "loop_entry_norm.weight": ("F32", 32, (32,)),
        }
        self.core = list(self.names)[:3]
        self.stats = {
            k: ({n: np.array([512 * (k if j == 1 else 1)], dtype=float)
                 for j, n in enumerate(self.core)},
                {n: np.arange(32, dtype=float)*(k if j == 1 else 1)
                 for j, n in enumerate(self.core)})
            for k in (1, 2, 3, 4)
        }

    def test_coverage_and_missing_loop(self):
        result = audit_counts(self.stats, 1, 1, self.names)
        self.assertEqual(result["tokens_per_budget"], 512)
        self.stats[4][0][self.core[1]][0] = 512
        with self.assertRaisesRegex(ValueError, "Loop coverage failure"):
            audit_counts(self.stats, 1, 1, self.names)

    def test_sum_and_bad_merge(self):
        merged = tuple({n: sum(data[i][n] for data in self.stats.values())
                        for n in self.core} for i in (0, 1))
        audit_sum(self.stats, merged)
        merged[1][self.core[1]][0] += 1
        with self.assertRaisesRegex(ValueError, "accumulation mismatch"):
            audit_sum(self.stats, merged)

    def test_protected(self):
        protected = protected_types(self.names)
        self.assertEqual(set(protected), {"state_update.weight", "blk.1.ssm_alpha.weight",
                                          "blk.1.loop_gamma.weight"})

    def test_adapter_keys(self):
        prefix = "base_model.model.model.layers.14.mixer.q_proj.lora_"
        self.assertEqual(adapter_pairs([prefix+"A.weight", prefix+"B.weight"]),
            {"model.layers.14.mixer.q_proj.weight": dict(A=prefix+"A.weight", B=prefix+"B.weight")})
        for bad in ([prefix+"A.weight"], ["unexpected.weight"]):
            with self.assertRaises(ValueError):
                adapter_pairs(bad)

    def test_numbers(self):
        self.assertEqual(numeric_counts("1,000.0 and 25%", "1000 and 25"), (1, 2, 2))

    def test_real_gguf_metadata_and_matrix(self):
        try:
            from gguf import GGUFWriter
        except ImportError:
            self.skipTest("Set PYTHONPATH to pinned llama.cpp/gguf-py")
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "model.gguf"
            w = GGUFWriter(model, "dory2")
            w.add_input_layer_count(1)
            w.add_recurrent_layer_count(1)
            for n in self.core:
                w.add_tensor(n, np.ones((32, 32), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            ni, nr, names = read_model(model)
            self.assertEqual((ni, nr), (1, 1))
            self.assertEqual(set(names), set(self.core))
            im = Path(d) / "imatrix.gguf"
            w = GGUFWriter(im, "dory2")
            for n in self.core:
                w.add_tensor(n+".counts", np.array([[512]], dtype=np.float32))
                w.add_tensor(n+".in_sum2", np.ones((1, 32), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            counts, sums = imatrix_data(im)
            self.assertEqual(counts[self.core[0]].item(), 512)
            self.assertEqual(sums[self.core[0]].shape, (32,))


if __name__ == "__main__":
    unittest.main()
