"""Generator evaluations (DESIGN.md, "how we'll know it works"), teacher-forced on held-out data."""

from collections.abc import Sequence
from dataclasses import replace

import torch

from smolncm.generator.loss import generator_loss
from smolncm.generator.model import NCMGenerator
from smolncm.generator.teacher import IGNORE, GeneratorBatch, teacher_forward
from smolncm.tokenizer import NCMTokenizer


@torch.no_grad()
def evaluate_generator(model: NCMGenerator, tokenizer: NCMTokenizer, batches: Sequence[GeneratorBatch]) -> dict:
    """Per-level loss and accuracy, level 0, BLANK / MORE, and the blank-the-prompt test."""
    config = model.config
    was_training = model.training
    model.eval()
    levels = config.num_levels + len(config.two_step_levels)  # two-step levels report both passes
    correct, graded, loss_sum = [0] * levels, [0] * levels, [0.0] * levels
    counts = {"level0": 0, "level0_exact": 0, "level0_within_1": 0, "blank": 0, "blank_right": 0, "more": 0, "more_right": 0}
    real_loss = empty_loss = 0.0
    for batch in batches:
        output, inputs = teacher_forward(model, tokenizer, batch, corrupt=False)
        loss = generator_loss(output, inputs, weighting=config.loss_weighting)
        for level, (logits, labels) in enumerate(zip(output.level_logits, inputs.labels)):
            mask = labels != IGNORE
            predicted = logits.argmax(dim=-1)
            correct[level] += int((predicted[mask] == labels[mask]).sum())
            graded[level] += int(mask.sum())
            if loss.levels[level] is not None:
                loss_sum[level] += float(loss.levels[level]) * int(mask.sum())
            if level == config.trim_level:
                # Recall on spare regions, and false cuts on real regions' first positions.
                cut = labels == config.trim_blank_id
                first = mask & ~cut & (torch.arange(labels.shape[1], device=labels.device) % config.schedule[level] == 0)
                counts["trim"] = counts.get("trim", 0) + int(cut.sum())
                counts["trim_right"] = counts.get("trim_right", 0) + int((predicted[cut] == config.trim_blank_id).sum())
                counts["kept"] = counts.get("kept", 0) + int(first.sum())
                counts["kept_cut"] = counts.get("kept_cut", 0) + int((predicted[first] == config.trim_blank_id).sum())
            if level == 0:
                for name, special in (("blank", config.blank_id), ("more", config.more_id)):
                    is_special = labels == special
                    counts[name] += int(is_special.sum())
                    counts[f"{name}_right"] += int((predicted[is_special] == special).sum())
        labeled = inputs.level0_labels != IGNORE
        if output.level0_logits is not None and labeled.any():
            guess = output.level0_logits.argmax(dim=-1)[labeled]
            truth = inputs.level0_labels[labeled]
            counts["level0"] += int(labeled.sum())
            counts["level0_exact"] += int((guess == truth).sum())
            counts["level0_within_1"] += int(((guess - truth).abs() <= 1).sum())
        # Blank-the-prompt test: how much harder is the answer without its question?
        empty = replace(batch, prompt_len=torch.zeros_like(batch.prompt_len))
        real_loss += float(loss.total)
        empty_loss += float(generator_loss(*teacher_forward(model, tokenizer, empty, corrupt=False),
                                           weighting=config.loss_weighting).total)
    model.train(was_training)
    ratio = lambda a, b: a / b if b else None  # noqa: E731
    return {
        "level_loss": [ratio(s, n) for s, n in zip(loss_sum, graded)],
        "level_accuracy": [ratio(c, n) for c, n in zip(correct, graded)],
        "level0_exact": ratio(counts["level0_exact"], counts["level0"]),
        "level0_within_1": ratio(counts["level0_within_1"], counts["level0"]),
        "blank_accuracy": ratio(counts["blank_right"], counts["blank"]),
        "more_accuracy": ratio(counts["more_right"], counts["more"]),
        **({"trim_accuracy": ratio(counts["trim_right"], counts["trim"]),
            "trim_false_cuts": ratio(counts["kept_cut"], counts["kept"])} if "trim" in counts else {}),
        "prompt_dependence": ratio(empty_loss, real_loss) - 1 if real_loss else None,
    }
