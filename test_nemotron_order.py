# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-decision==1.4.0", "mlx-lm==0.32.2", "mlx==0.32.5", "numpy==2.5.5", "tokenizers==0.23.3", "transformers==5.26.0", "huggingface-hub==2.6.0"]
# ///
"""Regression test (no weights): the Nemotron backend keeps option order, so reversing the options reverses
the token sequence read. Real tokenizer and request encoding; only the backbone forward is stubbed."""
import json, re, unittest
import mlx.core as mx
from nemotron_backend import NemotronDecision, resolve_snapshot
import importlib.util, os, hashlib
from mlx_lm.tokenizer_utils import load as load_tokenizer

REPO = "MrKingLollipop/NVIDIA-Nemotron-3.5-Decision-8B-MLX-8bit"


class OrderTest(unittest.TestCase):
    def test_reversal_reaches_the_model(self):
        path = resolve_snapshot(REPO)
        spec = importlib.util.spec_from_file_location("nem", os.path.join(path, "nemotron_decision_mlx.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        tok = load_tokenizer(__import__("pathlib").Path(path))
        d = mod.NemotronDecisionMLX(None, tok, json.load(open(f"{path}/decision.json")), json.load(open(f"{path}/config.json")))
        seen = []
        def fake(ids, marks, positions=None, mask=None):
            seen.append(list(ids)); return mx.zeros((1, 131072))
        d._forward_readout_logits = fake
        shell = NemotronDecision.__new__(NemotronDecision)       # use the real request builder
        labels = ["good", "bad", "neutral", "very_good"]         # not in lexical order
        def read(opts):
            d.decide(shell.request("sst5", "Fast and easy.", opts), attention_layout="state_sees_own_question")
            return seen[-1]
        f, r = read(labels), read(labels[::-1])
        self.assertNotEqual(f, r)
        listed = lambda ids: [m[1] for m in re.findall(r'"code": "([^"]+)", "label": "([^"]+)"', d._hf_tok.decode(ids))]
        self.assertEqual(listed(f), labels)
        self.assertEqual(listed(r), labels[::-1])
        self.assertEqual(f[:next(i for i, (a, b) in enumerate(zip(f, r)) if a != b)], r[:next(i for i, (a, b) in enumerate(zip(f, r)) if a != b)])

if __name__ == "__main__":
    unittest.main()
