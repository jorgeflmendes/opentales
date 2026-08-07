import pytest
from test_models import valid_plan

from opentales.models import ProductionPlan
from opentales.planner import (
    PlannerError,
    _assert_script_preserved,
    _with_reproducibility_defaults,
)


def test_script_preservation_accepts_markdown_title():
    plan = ProductionPlan.model_validate(valid_plan())
    script = "# Test\n\nThe door opened slowly. Then, there was silence."
    _assert_script_preserved(script, plan)


def test_script_preservation_rejects_rewrite():
    plan = ProductionPlan.model_validate(valid_plan())
    with pytest.raises(PlannerError, match="changed or omitted"):
        _assert_script_preserved("The door opened quickly.", plan)


def test_planner_adds_reproducibility_defaults():
    plan = ProductionPlan.model_validate(valid_plan())

    seeded = _with_reproducibility_defaults(plan, 42)

    assert seeded.generation_seed == 42
    assert seeded.narrator_voice_seed is not None
