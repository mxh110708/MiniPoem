"""Offline checks using a tiny random model and synthetic data."""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer

from dataset.lm_dataset import SFTDataset
from model.model_lora import apply_lora, load_lora, save_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

ROOT = Path(__file__).resolve().parents[1]


class BaselineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64
        )).eval()

    @torch.no_grad()
    def test_adapter_roundtrip_and_reject_extra_key(self):
        x = torch.tensor([[1, 3, 4]])
        original = self.model(x).logits.clone()
        apply_lora(self.model)
        torch.testing.assert_close(original, self.model(x).logits)
        adapters = [m.lora for m in self.model.modules() if hasattr(m, "lora")]
        self.assertEqual(len(adapters), 2)
        adapters[0].B.weight.normal_()
        changed = self.model(x).logits.clone()
        self.assertFalse(torch.allclose(original, changed))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "adapter.pth"
            save_lora(self.model, path)
            adapters[0].B.weight.zero_()
            load_lora(self.model, path)
            torch.testing.assert_close(changed, self.model(x).logits)
            weights = torch.load(path, weights_only=True)
            torch.save(dict(weights, unexpected=torch.zeros(1)), path)
            with self.assertRaises(ValueError):
                load_lora(self.model, path)

    @torch.no_grad()
    def test_single_token_cache(self):
        x = torch.tensor([[1, 7, 9, 12]])
        expected = self.model(x).logits[:, -1].clone()
        cache = self.model(x[:, :-1], use_cache=True).past_key_values
        actual = self.model(x[:, -1:], past_key_values=cache).logits[:, -1]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_supervised_targets(self):
        tok = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)
        row = {"conversations": [{"role": "user", "content": "示例"},
                                 {"role": "assistant", "content": "春风"}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.jsonl"
            path.write_text(json.dumps(row), encoding="utf8")
            x, y, mask = SFTDataset(path, tok, 128)[0]
            self.assertEqual(len(x), 127)
            self.assertEqual(tok.decode(y[mask.bool()]), "春风<|im_end|>\n")
