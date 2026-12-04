"""Export token log probabilities alongside the historical downstream score."""

from dataclasses import dataclass
from itertools import islice
import math

from tgat_phase1.downstream import PROTOCOL


@dataclass(frozen=True)
class TokenSequenceScore:
    logps: tuple[float, ...]
    total: float


@dataclass(frozen=True)
class ScoreNoise:
    max_token_delta: float
    max_sentence_delta: float
    max_margin_delta: float


def score_token_sequences(model, sequences, eos, device, batch_size):
    """Score complete token paths in input order, with the Table 12 batch geometry."""
    import torch

    positions = PROTOCOL["batch_positions"]
    if any(not 0 < len(sequence) <= positions for sequence in sequences):
        raise ValueError(f"Every sentence needs 1–{positions} targets for complete-sentence scoring")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    results = [None] * len(sequences)
    # Keep ties in caller order so that inputs produce the same batches as score_sequences.
    order = iter(sorted(range(len(sequences)), key=lambda index: -len(sequences[index])))
    model.eval()
    with torch.inference_mode():
        while (first := next(order, None)) is not None:
            width = len(sequences[first])
            batch = [first, *islice(order, min(batch_size, positions // width) - 1)]
            scores = _score_batch(model, [sequences[index] for index in batch], eos, device, width)
            for index, score in zip(batch, scores, strict=True):
                results[index] = score
    return results


def score_fixed_sequences(model, sequences, eos, device, *, width, batch_size):
    """Score ordered intervention slots with identical tensor shapes across routes."""
    import torch

    if width < 1 or batch_size < 1 or width * batch_size > PROTOCOL["batch_positions"]:
        raise ValueError("Fixed batch dimensions must be positive and within the scoring budget")
    if any(not 0 < len(sequence) <= width for sequence in sequences):
        raise ValueError("Every sentence needs a nonempty path within the fixed scoring width")

    results = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = list(sequences[start:start + batch_size])
            actual = len(batch)
            # A valid duplicate keeps the final tensor shape without an all-masked row.
            batch.extend([batch[-1]] * (batch_size - actual))
            results.extend(_score_batch(model, batch, eos, device, width)[:actual])
    return results


def _score_batch(model, sequences, eos, device, width):
    import torch
    from torch.nn import functional as F

    input_rows, target_rows, masks = [], [], []
    for ids in sequences:
        pads = width - len(ids)
        input_rows.append([eos, *ids[:-1], *([eos] * pads)])
        target_rows.append([*ids, *([-100] * pads)])
        masks.append([1] * len(ids) + [0] * pads)
    inputs = torch.tensor(input_rows, dtype=torch.long, device=device)
    targets = torch.tensor(target_rows, dtype=torch.long, device=device)
    mask = torch.tensor(masks, dtype=torch.long, device=device)
    logits = model(input_ids=inputs, attention_mask=mask, use_cache=False).logits
    loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none")
    losses = loss.view(len(sequences), width)
    # Match the original reduction, including the zero contributions from pads.
    totals = (-losses.sum(dim=1, dtype=torch.float64)).tolist()
    token_logps = (-losses).tolist()
    scores = []
    for ids, logps, total in zip(sequences, token_logps, totals, strict=True):
        if not math.isfinite(total) or total > 0:
            raise RuntimeError("Non-finite or positive sentence log likelihood")
        scores.append(TokenSequenceScore(tuple(logps[:len(ids)]), total))
    return scores


def region_totals(score, start, end):
    """Sum the prefix, target and suffix at half-open token indices."""
    if not 0 <= start < end <= len(score.logps):
        raise ValueError("Target indices must enclose a nonempty token span")
    return (math.fsum(score.logps[:start]), math.fsum(score.logps[start:end]),
            math.fsum(score.logps[end:]))


def score_noise(reference, comparison):
    """Compare repeated scores for the same ordered good/bad paths."""
    if len(reference) != len(comparison) or len(reference) % 2:
        raise ValueError("Repeated scores must have the same number of complete good/bad pairs")
    token_delta = max((abs(a - b)
                       for first, second in zip(reference, comparison, strict=True)
                       for a, b in zip(first.logps, second.logps, strict=True)), default=0.0)
    sentence_delta = max((abs(first.total - second.total)
                          for first, second in zip(reference, comparison, strict=True)), default=0.0)
    margin_delta = 0.0
    for index in range(0, len(reference), 2):
        first_margin = reference[index].total - reference[index + 1].total
        second_margin = comparison[index].total - comparison[index + 1].total
        margin_delta = max(margin_delta, abs(first_margin - second_margin))
    return ScoreNoise(token_delta, sentence_delta, margin_delta)
