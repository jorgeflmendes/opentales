from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .config import AppConfig
from .models import ProductionPlan
from .seeds import derive_seed

SYSTEM_PROMPT = """You are an audio director and dramaturg for narrative audio and voice-led media.
Transform the script into a rigorous production plan for its declared format, genre, audience, and
tone. Do not impose a documentary, cinematic, or podcast style unless the source requests it.
Fully preserve the narrator's words:
the narration field of all scenes, concatenated, must preserve the script's content; you may only
split paragraphs between scenes. Write audio prompts in English, making them concrete and acoustic.

Rules:
- Each scene must be a short dramatic unit built around time, space, and action.
- Derive performance, pacing, sound design, and music from the source's intended genre and medium.
- Preserve the source's tense, point of view, factual framing, humor, and dramatic register.
- Do not imitate or reproduce phrases from reference works; apply only editorial principles.
- Divide each scene into performance_beats of one to three sentences. The concatenation of beats must
  reproduce narration fully and in the same order.
- Each beat describes its own emotion, rhythm, intensity, breath, emphasis, and intent.
- Vary the rhythm within the scene; do not use the same pace_wpm in all beats.
- Reserve long pauses for revelations, time shifts, or final images.
- A pause and an SFX use an EXACT and unambiguous substring of narration as an anchor.
- Use occurrence when the substring repeats.
- SFX must contain source, material, space, distance, perspective, and temporal evolution.
- BGM is instrumental and must leave intelligible spectral space for spoken material.
- An identical continuity_group means the musical texture must continue between scenes.
- Mark SFX as hero, support, or ambience. A hero represents an essential narrative action.
- For physical sequences, create separate and synchronized micro-events, not a composite prompt.
- Do not create SFX for every sentence. Select readable and narratively relevant actions.
- Use en-US unless instructed otherwise.
- Reply only with valid JSON in the provided schema.
"""


class PlannerError(RuntimeError):
    pass


def _with_reproducibility_defaults(plan: ProductionPlan, seed: int) -> ProductionPlan:
    generation_seed = plan.generation_seed if plan.generation_seed is not None else seed
    updates = {"generation_seed": generation_seed}
    if plan.narrator_voice_seed is None:
        updates["narrator_voice_seed"] = derive_seed(generation_seed, "voice", "narrator")
    return plan.model_copy(update=updates)


def _assert_local_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise PlannerError("The planner may only use a local endpoint (localhost/loopback).")


def plan_script(script: str, config: AppConfig) -> ProductionPlan:
    url = config.models.planner_url
    _assert_local_url(url)
    schema = ProductionPlan.model_json_schema()
    payload = {
        "model": config.models.planner_model,
        "temperature": 0.2,
        "seed": config.seed,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"SCRIPT:\n\n{script}"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "production_plan", "strict": True, "schema": schema},
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=900) as response:
            result = json.load(response)
    except (urllib.error.URLError, TimeoutError) as error:
        raise PlannerError(f"Could not contact the local llama-server at {url}: {error}") from error
    try:
        content = result["choices"][0]["message"]["content"]
        plan = ProductionPlan.model_validate_json(content)
        plan = _with_reproducibility_defaults(plan, config.seed)
        _assert_script_preserved(script, plan)
        return plan
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise PlannerError(f"Invalid response from local planner: {error}") from error


def _assert_script_preserved(script: str, plan: ProductionPlan) -> None:
    body = re.sub(r"\A\s*#\s+[^\r\n]+(?:\r?\n)+", "", script, count=1)
    source = re.sub(r"\s+", " ", body).strip()
    narration = re.sub(r"\s+", " ", " ".join(scene.narration for scene in plan.scenes)).strip()
    if source != narration:
        raise PlannerError(
            "The planner changed or omitted words from the script. The plan was rejected; "
            "repeat the planning or separate editorial instructions from the narrated text."
        )


def save_plan(plan: ProductionPlan, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
