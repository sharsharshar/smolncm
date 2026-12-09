"""How much of one training batch's gradient is shared signal and how much is batch noise.

The gradient of batch i is g_i = mu + e_i: mu is what every batch agrees on, e_i is that batch's
own noise. From n batches, E|g_i|^2 = |mu|^2 + s2 and E|mean g|^2 = |mu|^2 + s2 / n, which gives
both |mu|^2 and s2 without storing the gradients. Noise shrinks in proportion to the batch, so
s2 / |mu|^2 is also the factor by which the batch would have to grow for signal to match noise.
"""

import math
from contextlib import nullcontext

import torch

from smolncm.generator.loss import generator_loss
from smolncm.generator.teacher import teacher_forward


def noise_summary(norms_sq: list[float], mean_grad_sq: float) -> dict:
    """norms_sq: |g_i|^2 for each batch; mean_grad_sq: |mean of the g_i|^2."""
    n = len(norms_sq)
    if n < 2:
        raise ValueError("need at least two batches to tell signal from noise")
    mean_sq = sum(norms_sq) / n
    noise_sq = max(0.0, (mean_sq - mean_grad_sq) * n / (n - 1))
    signal_sq = max(0.0, mean_sq - noise_sq)
    norms = [math.sqrt(x) for x in norms_sq]
    mean_norm = sum(norms) / n
    return {
        "batches": n,
        "batch_grad_norm": mean_norm,
        "batch_grad_norm_sd": math.sqrt(sum((x - mean_norm) ** 2 for x in norms) / (n - 1)),
        "mean_grad_norm": math.sqrt(mean_grad_sq),
        "signal_norm": math.sqrt(signal_sq),
        "noise_norm": math.sqrt(noise_sq),
        "noise_to_signal": noise_sq / signal_sq if signal_sq > 0 else math.inf,
        "signal_share": signal_sq / mean_sq if mean_sq > 0 else 0.0,
    }


def gradient_noise(model, tokenizer, batches, attention: str = "sdpa", autocast=None) -> dict:
    """The summary over `batches` (GeneratorBatch, already on the model's device), each graded as
    in training: corrupted input canvas, the model's own loss weighting."""
    params = [p for p in model.parameters() if p.requires_grad]
    total = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    norms_sq, losses = [], []
    for batch in batches:
        model.zero_grad(set_to_none=True)
        with autocast if autocast is not None else nullcontext():
            output, inputs = teacher_forward(model, tokenizer, batch, corrupt=True, attention=attention)
            loss = generator_loss(output, inputs, weighting=model.config.loss_weighting).total
        loss.backward()
        sq = 0.0
        for kept, p in zip(total, params):
            if p.grad is not None:  # level 0's head is not graded in pretraining
                grad = p.grad.float()
                sq += float(grad.pow(2).sum())
                kept += grad
        norms_sq.append(sq)
        losses.append(loss.item())
    model.zero_grad(set_to_none=True)
    mean_grad_sq = sum(float((kept / len(norms_sq)).pow(2).sum()) for kept in total)
    return {**noise_summary(norms_sq, mean_grad_sq), "loss": sum(losses) / len(losses)}
