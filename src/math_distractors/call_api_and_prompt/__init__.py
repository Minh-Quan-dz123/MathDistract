"""Generation side: solution methods, error injection and wrong branches.

Modules:

* ``pipeline`` – ``generate_branches``, the entry point for the result side;
* ``generate`` – ``DistractorGenerator``, which runs steps B1–B7;
* ``filters`` – drops wrong or duplicate methods and duplicate branches;
* ``parsing`` – validates the JSON items returned by the LLM;
* ``prompts`` – prompt templates;
* ``llm`` – the LLM client;
* ``labeler`` – local embedding labelers sharing one encoder;
* ``catalog`` – loads ``errors_labels.json``.
"""

from .catalog import load_error_catalog
from .generate import DistractorGenerator
from .labeler import EmbeddingLabeler, Labeler
from .llm import LLMClient, LLMConfigError, LLMError, OpenAICompatibleClient
from .pipeline import build_default_generator, generate_branches

__all__ = [
    "DistractorGenerator",
    "EmbeddingLabeler",
    "LLMClient",
    "LLMConfigError",
    "LLMError",
    "Labeler",
    "OpenAICompatibleClient",
    "build_default_generator",
    "generate_branches",
    "load_error_catalog",
]
