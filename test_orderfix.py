# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-decision==1.4.0"]
# ///
"""Encoder regression tests, without loading the backbone weights."""
import unittest
from pathlib import Path

from mlx_decision import Choice
from mlx_decision.models.clef import encode
from mlx_decision.types import Request
from tokenizers import Tokenizer


class OrderTest(unittest.TestCase):
    def test_real_token_reversal_preserves_semantics_and_restores_encoder(self):
        # the canonical data lists can be misleading, so test a non-lexical input
        labels = ["good", "bad", "neutral"]
        def request(order):
            return Request(state="Fast and easy.", questions={"answer": Choice(
                instructions="How was the experience?", criteria={x: x.upper() for x in order})})
        forward = request(labels)
        reverse = request(sorted(labels, reverse=True))
        tok = Tokenizer.from_file(str(Path(__file__).parent / "clef-flash-q4/tokenizer.json"))
        old = encode.encode_request(tok, forward)
        from orderfix import choice_insertion_order
        with choice_insertion_order():
            corrected = encode.encode_request(tok, reverse)
        self.assertEqual(old.questions[0].option_ids, tuple(sorted(labels)))
        self.assertEqual(corrected.questions[0].option_ids, old.questions[0].option_ids[::-1])
        self.assertNotEqual(corrected.input_ids, old.input_ids)
        self.assertEqual(corrected.input_ids[:corrected.prefix_length], old.input_ids[:old.prefix_length])
        def semantic_tokens(result):
            return {key: result.input_ids[start:end]
                    for key, (start, end) in zip(result.questions[0].option_ids, result.questions[0].option_spans, strict=True)}
        self.assertEqual(semantic_tokens(old), semantic_tokens(corrected))
        self.assertEqual(encode.encode_request(tok, reverse), old)


if __name__ == "__main__":
    unittest.main()
