import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trusted_rag import Assistant  # noqa: E402
from trusted_rag.config import Settings  # noqa: E402
from trusted_rag.llm import ExtractiveLLM  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    return replace(Settings(), audit_path=tmp_path / "audit.jsonl")


@pytest.fixture
def assistant(settings):
    return Assistant(settings, llm=ExtractiveLLM())
