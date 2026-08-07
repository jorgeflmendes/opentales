from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .ast import (
    ActorDeclaration,
    AssetDeclaration,
    DeliveryPreset,
    Instruction,
    NarratorDeclaration,
    Program,
    SceneDeclaration,
    Span,
)
from .visitor import ASTVisitor


class ScriptCompileError(ValueError):
    def __init__(self, message: str, span: Span | None = None):
        self.line = span.line if span else None
        self.column = span.column if span else None
        prefix = f"{self.line}:{self.column}: " if span else ""
        super().__init__(prefix + message)


def _number(value: Any, span: Span, label: str) -> float:
    try:
        return float(str(value))
    except ValueError as error:
        raise ScriptCompileError(f"invalid {label}: {value!r}", span) from error


def _integer(value: Any, span: Span, label: str) -> int:
    number = _number(value, span, label)
    if not number.is_integer():
        raise ScriptCompileError(f"{label} must be an integer", span)
    return int(number)


def _duration_value(value: Any, span: Span) -> int:
    text = str(value).strip().casefold()
    factor = 1
    if text.endswith("ms"):
        text = text[:-2]
    elif text.endswith("s"):
        text = text[:-1]
        factor = 1000
    else:
        raise ScriptCompileError("durations require an ms or s unit", span)
    return round(_number(text, span, "duration") * factor)


def _duration(value: Any, span: Span) -> int:
    milliseconds = _duration_value(value, span)
    if milliseconds < 0:
        raise ScriptCompileError("duration cannot be negative", span)
    return milliseconds


def _db(value: Any, span: Span) -> float:
    text = str(value).strip().casefold()
    if not text.endswith("db"):
        raise ScriptCompileError("gain values require the dB unit", span)
    return _number(text[:-2], span, "gain")


def _sha(value: Any, span: Span) -> str:
    result = str(value).casefold()
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ScriptCompileError("sha256 must be an explicit 64-character hexadecimal digest", span)
    return result


def _bool(value: Any, span: Span) -> bool:
    normalized = str(value).casefold()
    if normalized not in {"true", "false"}:
        raise ScriptCompileError("boolean must be true or false", span)
    return normalized == "true"


def _resolved_path(declaration: AssetDeclaration, source_dir: Path) -> Path | None:
    if declaration.path is None:
        return None
    return _confined_path(
        declaration.path, source_dir, declaration.span, f"{declaration.kind} asset"
    )


def _confined_path(path: Any, source_dir: Path, span: Span, owner: str) -> Path:
    root = source_dir.resolve()
    candidate = (root / str(path)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ScriptCompileError(
            f"{owner} path must remain inside the production directory", span
        ) from error
    return candidate


def _exact(properties: dict[str, Any], required: set[str], span: Span, owner: str) -> None:
    missing = sorted(required - properties.keys())
    unknown = sorted(properties.keys() - required)
    if missing:
        raise ScriptCompileError(f"{owner} is missing: {', '.join(missing)}", span)
    if unknown:
        raise ScriptCompileError(f"{owner} has unknown fields: {', '.join(unknown)}", span)


def _closed(
    properties: dict[str, Any],
    required: set[str],
    optional: set[str],
    span: Span,
    owner: str,
) -> None:
    missing = sorted(required - properties.keys())
    allowed = required | optional
    unknown = sorted(properties.keys() - allowed)
    if missing:
        raise ScriptCompileError(f"{owner} is missing: {', '.join(missing)}", span)
    if unknown:
        raise ScriptCompileError(f"{owner} has unknown fields: {', '.join(unknown)}", span)


SAY_FIELDS = {
    "emotion",
    "intensity",
    "pace",
    "style",
    "direction",
    "gain",
    "breath",
    "emphasis",
}
MUSIC_PLAY_FIELDS = {"gain", "fade_in", "duck", "duck_attack", "duck_release"}
MUSIC_STOP_FIELDS = {"fade_out"}
SFX_PLAY_FIELDS = {
    "gain",
    "pan",
    "role",
    "width",
    "perspective",
    "placement",
    "anchor",
    "occurrence",
    "offset",
}
SFX_PLAY_OPTIONAL_FIELDS = {
    "mode",
    "effect",
    "reverb",
    "automation_duration",
    "gain_to",
    "pan_to",
    "lfo_freq",
    "lfo_depth",
    "lfo_type",
}
AUDIO_PLAY_FIELDS = {"gain", "pre", "post", "mode", "anchor", "occurrence", "offset"}
AUDIO_PLAY_OPTIONAL_FIELDS = {"effect", "reverb"}
REGION_FIELDS = {
    "asset_kind",
    "from_marker",
    "to_marker",
    "fit",
    "gain",
    "fade_in",
    "fade_out",
    "curve",
    "pan",
    "width",
    "role",
    "duck",
}
REGION_OPTIONAL_FIELDS = {
    "from_offset",
    "to_offset",
    "duck_attack",
    "duck_release",
    "lfo_freq",
    "lfo_depth",
    "lfo_type",
    "effect",
    "reverb",
    "pan_to",
    "gain_to",
    "automation_duration",
}
TRANSITION_FIELDS = {"from_region", "to_region", "at", "duration", "curve"}
MUSIC_FIELDS = {"sha256", "prompt", "negative", "intensity", "bpm", "key", "brightness", "width"}
MUSIC_OPTIONAL_FIELDS = {"seed"}
SFX_FIELDS = {"sha256", "prompt", "negative", "duration"}
SFX_OPTIONAL_FIELDS = {"seed"}
AUDIO_FIELDS = {
    "sha256",
    "speaker",
    "kind",
    "source_url",
    "title",
    "license",
    "verification",
    "transcript",
}


def _validate_delivery_properties(properties: dict[str, Any], span: Span, owner: str) -> None:
    _closed(properties, set(), SAY_FIELDS, span, owner)
    if "emotion" in properties and str(properties["emotion"]) not in {
        "neutral",
        "intimate",
        "suspense",
        "fear",
        "urgency",
        "melancholy",
        "anger",
        "relief",
        "wonder",
    }:
        raise ScriptCompileError(f"{owner} has an invalid emotion", span)
    if "intensity" in properties:
        intensity = _number(properties["intensity"], span, "intensity")
        if not 0 <= intensity <= 1:
            raise ScriptCompileError("intensity must be between 0 and 1", span)
    if "pace" in properties:
        pace = _integer(properties["pace"], span, "pace")
        if not 70 <= pace <= 220:
            raise ScriptCompileError("pace must be between 70 and 220", span)
    if "style" in properties and not 2 <= len(str(properties["style"])) <= 120:
        raise ScriptCompileError("style must contain between 2 and 120 characters", span)
    if "direction" in properties and not 4 <= len(str(properties["direction"])) <= 500:
        raise ScriptCompileError("direction must contain between 4 and 500 characters", span)
    if "gain" in properties:
        gain = _db(properties["gain"], span)
        if not -9 <= gain <= 6:
            raise ScriptCompileError("voice gain must be between -9dB and 6dB", span)
    if "breath" in properties:
        _bool(properties["breath"], span)
    if "emphasis" in properties:
        emphasis = [part.strip() for part in str(properties["emphasis"]).split("|") if part.strip()]
        if len(emphasis) > 12:
            raise ScriptCompileError("emphasis accepts at most 12 phrases", span)


class SemanticChecker(ASTVisitor):
    """Validates a parsed :class:`Program` for semantic correctness.

    The visitor verifies references, file hashes, field contracts, and block nesting.
    It raises :class:`ScriptCompileError` on invalid state and produces no output.
    """

    def __init__(self) -> None:
        self._program: Program | None = None

    def _asset(self, kind: str, name: str, span: Span) -> AssetDeclaration:
        assert self._program is not None
        try:
            return self._program.assets[f"{kind}:{name}"]
        except KeyError as error:
            raise ScriptCompileError(f"unknown {kind} asset {name!r}", span) from error

    def visit_program(self, node: Program) -> None:
        self._program = node

        if len(node.narrators) != 1:
            raise ScriptCompileError("production must declare exactly one narrator")

        narrator = next(iter(node.narrators.values()))
        narrator.accept(self)

        for actor in node.actors.values():
            actor.accept(self)

        if not node.scenes:
            raise ScriptCompileError("timeline must contain at least one scene")

        for preset in node.presets.values():
            preset.accept(self)

        for asset in node.assets.values():
            asset.accept(self)

        for scene in node.scenes:
            scene.accept(self)

    def visit_narrator(self, node: NarratorDeclaration) -> None:
        _closed(
            node.properties,
            {"persona"},
            {
                "reference",
                "reference_sha256",
                "reference_text",
                "voice_pitch_hz",
                "voice_seed",
            },
            node.span,
            "narrator",
        )
        if "voice_seed" in node.properties:
            seed = _integer(node.properties["voice_seed"], node.span, "voice_seed")
            if not 0 <= seed <= 2**63 - 1:
                raise ScriptCompileError("voice_seed must be between 0 and 2^63 - 1", node.span)
        if "voice_pitch_hz" in node.properties:
            pitch = _number(node.properties["voice_pitch_hz"], node.span, "voice_pitch_hz")
            if not 70 <= pitch <= 300:
                raise ScriptCompileError("voice_pitch_hz must be between 70 and 300", node.span)
        reference_fields = {"reference", "reference_sha256", "reference_text"}
        present_reference_fields = reference_fields.intersection(node.properties)
        if present_reference_fields and present_reference_fields != reference_fields:
            raise ScriptCompileError(
                "narrator reference requires reference, reference_text, and reference_sha256",
                node.span,
            )
        if present_reference_fields:
            assert self._program is not None
            path = _confined_path(
                node.properties["reference"],
                self._program.source_path.parent,
                node.span,
                "narrator reference",
            )
            if not path.is_file():
                raise ScriptCompileError(f"narrator reference does not exist: {path}", node.span)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != _sha(node.properties["reference_sha256"], node.span):
                raise ScriptCompileError(f"sha256 mismatch for {path}", node.span)

    def visit_actor(self, node: ActorDeclaration) -> None:
        reference_fields = {"reference", "reference_sha256", "reference_text"}
        _closed(node.properties, {"persona"}, reference_fields, node.span, "actor")
        present_reference_fields = reference_fields.intersection(node.properties)
        if present_reference_fields and present_reference_fields != reference_fields:
            raise ScriptCompileError(
                "actor reference requires reference, reference_text, and reference_sha256",
                node.span,
            )
        if present_reference_fields:
            assert self._program is not None
            path = _confined_path(
                node.properties["reference"],
                self._program.source_path.parent,
                node.span,
                "actor reference",
            )
            if not path.is_file():
                raise ScriptCompileError(f"actor reference does not exist: {path}", node.span)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != _sha(node.properties["reference_sha256"], node.span):
                raise ScriptCompileError(f"sha256 mismatch for {path}", node.span)

    def visit_preset(self, node: DeliveryPreset) -> None:
        _validate_delivery_properties(node.properties, node.span, f"preset {node.name!r}")

    def visit_asset(self, node: AssetDeclaration) -> None:
        assert self._program is not None
        fields = {"music": MUSIC_FIELDS, "sfx": SFX_FIELDS, "audio": AUDIO_FIELDS}[node.kind]
        optional = {"music": MUSIC_OPTIONAL_FIELDS, "sfx": SFX_OPTIONAL_FIELDS, "audio": set()}[
            node.kind
        ]
        required = fields if node.mode == "file" else fields - {"sha256"}
        if node.kind == "audio" and node.mode != "file":
            raise ScriptCompileError("external audio must use file mode", node.span)
        _closed(node.properties, required, optional, node.span, node.kind)
        if "seed" in node.properties:
            if node.mode != "generate":
                raise ScriptCompileError("seed is only valid for generated assets", node.span)
            seed = _integer(node.properties["seed"], node.span, "seed")
            if not 0 <= seed <= 2**63 - 1:
                raise ScriptCompileError("asset seed must be between 0 and 2^63 - 1", node.span)
        if node.mode == "file":
            source_dir = self._program.source_path.parent.resolve()
            path = _resolved_path(node, source_dir)
            if path is None or not path.is_file():
                raise ScriptCompileError(f"asset file does not exist: {path}", node.span)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != _sha(node.properties["sha256"], node.span):
                raise ScriptCompileError(f"sha256 mismatch for {path}", node.span)

    def visit_scene(self, node: SceneDeclaration) -> None:
        # Scene-level semantic checks are delegated to the PlanEmitter
        # because they require accumulator state (spoken text, marker
        # ordering, etc.) that is tightly coupled to lowering.
        pass

    def visit_instruction(self, node: Instruction) -> None:
        # Instruction-level validation is also handled during lowering in the
        # PlanEmitter because it requires contextual state.
        pass
