"""The NCM generator: predicts each level's codes from the question and the canvas so far."""

from ncm_llm.generator.config import GeneratorConfig
from ncm_llm.generator.generate import Generation, GenerationSettings, generate
from ncm_llm.generator.loss import GeneratorLoss, generator_loss
from ncm_llm.generator.model import GeneratorOutput, LevelBlock, NCMGenerator
from ncm_llm.generator.teacher import GeneratorBatch, TeacherInputs, build_teacher_inputs, teacher_forward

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
