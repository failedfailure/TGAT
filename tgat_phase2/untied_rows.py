"""Selective embedding row updates supporting both tied and untied causal LMs.

- For tied models (Qwen3, SmolLM2): delegates to tgat_phase1.tied_rows.TiedRows.
- For untied models (OLMo-2): attaches UntiedRows with separate FP32 deltas
  on input_embeddings and lm_head for the exact same selected token IDs.
"""

import torch
from torch import nn
from torch.nn import functional as F

from tgat_phase1.tied_rows import TiedRows, attach_tied_rows, load_tied_rows
from .models import is_tied_weights


class UntiedRows(nn.Module):
    def __init__(self, in_weight, out_weight, ids, in_delta, out_delta, trainable):
        super().__init__()
        self.register_buffer("ids", ids)
        self.register_buffer("base_in_rows", in_weight.detach().index_select(0, ids), persistent=False)
        self.register_buffer("base_out_rows", out_weight.detach().index_select(0, ids), persistent=False)
        init_in = torch.zeros_like(self.base_in_rows, dtype=torch.float32)
        init_out = torch.zeros_like(self.base_out_rows, dtype=torch.float32)
        if in_delta is not None:
            if (in_delta.shape != init_in.shape or in_delta.dtype != init_in.dtype
                    or not torch.isfinite(in_delta).all()):
                raise ValueError("Invalid untied input-row delta shape, precision, or values")
            init_in.copy_(in_delta)
        if out_delta is not None:
            if (out_delta.shape != init_out.shape or out_delta.dtype != init_out.dtype
                    or not torch.isfinite(out_delta).all()):
                raise ValueError("Invalid untied output-row delta shape, precision, or values")
            init_out.copy_(out_delta)
        self.in_delta = nn.Parameter(init_in, requires_grad=trainable)
        self.out_delta = nn.Parameter(init_out, requires_grad=trainable)

    def effective_in_rows(self):
        return (self.base_in_rows.float() + self.in_delta).to(self.base_in_rows.dtype)

    def effective_out_rows(self):
        return (self.base_out_rows.float() + self.out_delta).to(self.base_out_rows.dtype)

    def correct_embeddings(self, module, args, kwargs, output):
        tokens = args[0] if args else kwargs["input"]
        positions = torch.searchsorted(self.ids, tokens.contiguous()).clamp_max(len(self.ids) - 1)
        selected = tokens == self.ids[positions]
        replacement = F.embedding(positions, self.effective_in_rows())
        return torch.where(selected.unsqueeze(-1), replacement, output)

    def correct_logits(self, module, args, kwargs, output):
        hidden = args[0] if args else kwargs["input"]
        change = self.effective_out_rows().float() - self.base_out_rows.float()
        correction = F.linear(hidden.float(), change).to(output.dtype)
        return output.index_add_(-1, self.ids, correction)

    def save(self, path):
        from safetensors.torch import save_file

        in_d = self.in_delta.detach().cpu()
        out_d = self.out_delta.detach().cpu()
        if not torch.isfinite(in_d).all() or not torch.isfinite(out_d).all():
            raise ValueError("Cannot save non-finite untied-row updates")
        save_file({"ids": self.ids.cpu(), "in_delta": in_d, "out_delta": out_d}, str(path))


def attach_selective_rows(model, token_ids, *, trainable=True):
    """Attach TiedRows or UntiedRows automatically based on model weight tying."""
    if is_tied_weights(model):
        return attach_tied_rows(model, token_ids, trainable=trainable)

    if hasattr(model, "untied_rows") or hasattr(model, "tied_rows"):
        raise ValueError("Selective rows are already attached")
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if not isinstance(embedding, nn.Embedding) or not isinstance(head, nn.Linear) or head.bias is not None:
        raise ValueError("Selective rows require an nn.Embedding and a bias-free nn.Linear head")
    if embedding.weight.requires_grad or head.weight.requires_grad:
        raise ValueError("Base input and output weights must be frozen before attaching UntiedRows")

    ids = list(token_ids)
    if (not ids or any(type(i) is not int or not 0 <= i < embedding.num_embeddings for i in ids)
            or ids != sorted(set(ids))):
        raise ValueError("Selected row IDs must be nonempty, sorted, unique, and within vocabulary")
    selected = torch.tensor(ids, dtype=torch.long, device=embedding.weight.device)
    rows = UntiedRows(embedding.weight, head.weight, selected, None, None, trainable)
    model.add_module("untied_rows", rows)
    embedding.register_forward_hook(rows.correct_embeddings, with_kwargs=True)
    head.register_forward_hook(rows.correct_logits, with_kwargs=True)
    return rows


def load_selective_rows(model, path, token_ids, *, trainable=False):
    """Reload either TiedRows or UntiedRows from safetensors and verify IDs."""
    if is_tied_weights(model):
        return load_tied_rows(model, path, token_ids, trainable=trainable)

    from safetensors.torch import load_file

    saved = load_file(str(path))
    ids = list(token_ids)
    if (saved.keys() != {"ids", "in_delta", "out_delta"} or saved["ids"].dtype != torch.int64
            or saved["ids"].ndim != 1 or saved["ids"].tolist() != ids):
        raise ValueError("Saved untied-row IDs differ from the experiment manifest")
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    selected = torch.tensor(ids, dtype=torch.long, device=embedding.weight.device)
    rows = UntiedRows(embedding.weight, head.weight, selected,
                      saved["in_delta"], saved["out_delta"], trainable)
    model.add_module("untied_rows", rows)
    embedding.register_forward_hook(rows.correct_embeddings, with_kwargs=True)
    head.register_forward_hook(rows.correct_logits, with_kwargs=True)
    return rows


def get_selective_rows_module(model):
    if hasattr(model, "tied_rows"):
        return model.tied_rows
    if hasattr(model, "untied_rows"):
        return model.untied_rows
    raise AttributeError("No selective rows module attached to model")


def selective_row_param_count(rows_module):
    if isinstance(rows_module, TiedRows):
        return rows_module.delta.numel()
    return rows_module.in_delta.numel() + rows_module.out_delta.numel()


def verify_rows_updated(rows_module):
    if isinstance(rows_module, TiedRows):
        if not torch.isfinite(rows_module.delta).all() or not torch.count_nonzero(rows_module.delta):
            raise RuntimeError("Tied row updates are missing or non-finite")
        return
    for name, p in (("in_delta", rows_module.in_delta), ("out_delta", rows_module.out_delta)):
        if not torch.isfinite(p).all() or not torch.count_nonzero(p):
            raise RuntimeError(f"Untied row {name} updates are missing or non-finite")
