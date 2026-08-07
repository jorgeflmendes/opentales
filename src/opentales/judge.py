from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import AppConfig
from .models import ProductionPlan

SYSTEM_PROMPT = """You are an Audio Mixing Engineer and Dramaturg.
Critique the provided Production Plan based on acoustic and pacing rules.
Rules:
- Pacing Fatigue: Warn if multiple consecutive scenes have high PACE (>110).
- Emotional Contrast: Warn if tension cues enter abruptly without dramatic pauses.
- Clutter/Masking: Warn if heavy SFX start with high gain without ducking underneath voice.
- Do not use emojis, special Unicode characters, or symbols in your report.

Output a concise Markdown bulleted list of issues. If the script is perfect, output "No issues found."
"""


def judge_plan(plan: ProductionPlan, config: AppConfig) -> str:
    url = config.models.planner_url

    payload = {
        "model": config.models.planner_model,
        "temperature": 0.4,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"PRODUCTION PLAN:\n{plan.model_dump_json(indent=2)}"},
        ],
    }

    try:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30.0) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        return f"Warning: LLM Judge offline or timed out: {error}"
