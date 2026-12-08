import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lpe.kb import KnowledgeBase, load_references, parse_criteria  # noqa: E402


@pytest.fixture
def criteria() -> dict:
    return json.loads((FIXTURES / "criteria.json").read_text(encoding="utf-8"))


@pytest.fixture
def kb(criteria) -> KnowledgeBase:
    return KnowledgeBase(criteria=parse_criteria(criteria),
                         references=load_references(FIXTURES / "references"))


@pytest.fixture
def plan_text() -> str:
    return (FIXTURES / "plan_5e.md").read_text(encoding="utf-8")
