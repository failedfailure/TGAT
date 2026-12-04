"""Unit tests for Phase 2 multi-model rescoring and untied selective row updates."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from tgat_phase2.rescoring_generic import GenericFrozenUnigram
from tgat_phase2.untied_rows import (
    UntiedRows,
    attach_selective_rows,
    load_selective_rows,
    selective_row_param_count,
    verify_rows_updated,
)


class _DummyUntiedLM(nn.Module):
    def __init__(self, vocab=32, hidden=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.head = nn.Linear(hidden, vocab, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids):
        return self.head(self.emb(input_ids))


class Phase2UntiedRowsTests(unittest.TestCase):
    def test_untied_rows_zero_init_grad_and_exact_reload(self):
        torch.manual_seed(0)
        model = _DummyUntiedLM(vocab=32, hidden=8)
        x = torch.tensor([[1, 5, 12, 5, 3]])
        base_logits = model(x).detach().clone()

        rows = attach_selective_rows(model, [3, 5, 12], trainable=True)
        self.assertIsInstance(rows, UntiedRows)
        self.assertEqual(selective_row_param_count(rows), 3 * 8 * 2)

        # Zero-initialized deltas preserve logits identically.
        zero_logits = model(x)
        self.assertTrue(torch.equal(base_logits, zero_logits))

        # Both input and output deltas receive non-zero gradients and update.
        loss = zero_logits.square().mean()
        loss.backward()
        self.assertIsNotNone(rows.in_delta.grad)
        self.assertIsNotNone(rows.out_delta.grad)
        self.assertGreater(rows.in_delta.grad.abs().sum().item(), 0.0)
        self.assertGreater(rows.out_delta.grad.abs().sum().item(), 0.0)

        with torch.no_grad():
            rows.in_delta.add_(0.1 * rows.in_delta.grad)
            rows.out_delta.add_(0.1 * rows.out_delta.grad)
        verify_rows_updated(rows)
        updated_logits = model(x).detach().clone()
        self.assertFalse(torch.equal(base_logits, updated_logits))

        # Save & reload onto a fresh copy of the exact base weights reproduces logits bit-for-bit.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.safetensors"
            rows.save(path)
            fresh = _DummyUntiedLM(vocab=32, hidden=8)
            fresh.load_state_dict(model.state_dict(), strict=False)
            load_selective_rows(fresh, path, [3, 5, 12], trainable=False)
            reloaded_logits = fresh(x)
            self.assertTrue(torch.equal(updated_logits, reloaded_logits))

            with self.assertRaises(ValueError):
                fresh2 = _DummyUntiedLM(vocab=32, hidden=8)
                load_selective_rows(fresh2, path, [3, 5, 13], trainable=False)


class Phase2GenericRescoringTests(unittest.TestCase):
    def test_in_vocab_special_token_at_id_zero(self):
        # Mimics SmolLM2 where <|endoftext|> lives at ID 0 inside vocab!
        from tgat_phase1.rescoring import VISIBLE_BYTES

        symbol_from_byte = {b: chr(b) for b in VISIBLE_BYTES}
        symbol_from_byte.update(
            {b: chr(i) for i, b in enumerate(sorted(set(range(256)) - VISIBLE_BYTES), 256)}
        )
        vocab = [["<|endoftext|>", 0.0]]
        for b in range(256):
            vocab.append([symbol_from_byte[b], -5.0])
        vocab.append(["walk", -1.0])
        vocab.append(["ed", -1.2])
        vocab.append(["walked", -0.8])
        added = [{"id": 0, "content": "<|endoftext|>", "special": True}]

        seg = GenericFrozenUnigram(vocab, added_tokens=added, pre_tokenizer=None)
        # Without bonus: prefers single token "walked"
        base_ids = seg.encode("walked")
        self.assertEqual(len(base_ids), 1)
        # With morph bonus at offset 4 ("walk|ed"): splits into "walk" + "ed"
        split_ids = seg.encode("walked", rewards={4: 5.0})
        self.assertEqual(len(split_ids), 2)
        self.assertEqual(seg.boundaries("walked", split_ids), {4})
        # Handles literal in-vocab special token cleanly
        with_eos = seg.encode("<|endoftext|>walked")
        self.assertEqual(with_eos[0], 0)
        self.assertEqual(with_eos[1:], base_ids)


if __name__ == "__main__":
    unittest.main()
