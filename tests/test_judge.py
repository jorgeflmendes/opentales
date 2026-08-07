import urllib.error

from opentales.config import AppConfig, ModelConfig
from opentales.judge import judge_plan
from opentales.models import Delivery, Emotion, ProductionPlan, Scene


def test_judge_graceful_offline(monkeypatch):
    def mock_urlopen(*args, **kwargs):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", mock_urlopen)

    plan = ProductionPlan(
        schema_version="1.0",
        title="Test",
        language="en-US",
        synopsis="Synopsis",
        narrator_persona="Narrator long enough",
        scenes=[
            Scene(
                id="scene-1",
                narration="Test narration",
                delivery=Delivery(
                    emotion=Emotion.neutral,
                    intensity=0.5,
                    pace_wpm=100,
                    style="test style",
                    direction="test direction",
                ),
            )
        ],
    )
    config = AppConfig(models=ModelConfig(planner_url="http://localhost:8080/v1/chat/completions"))

    result = judge_plan(plan, config)
    assert "offline" in result.lower() or "connection refused" in result.lower()
