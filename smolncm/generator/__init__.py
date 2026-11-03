"""The NCM generator: predicts each level's codes from the question and the canvas so far."""

from smolncm.generator.config import GeneratorConfig
from smolncm.generator.generate import Generation, GenerationSettings, generate
from smolncm.generator.loss import GeneratorLoss, generator_loss
from smolncm.generator.model import GeneratorOutput, LevelBlock, NCMGenerator
from smolncm.generator.teacher import GeneratorBatch, TeacherInputs, build_teacher_inputs, teacher_forward

__all__ = [
    "Generation",
    "GenerationSettings",
    "GeneratorBatch",
    "GeneratorConfig",
    "GeneratorLoss",
    "GeneratorOutput",
    "LevelBlock",
    "NCMGenerator",
    "TeacherInputs",
    "build_teacher_inputs",
    "generate",
    "generator_loss",
    "teacher_forward",
]
