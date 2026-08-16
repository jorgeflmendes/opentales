from __future__ import annotations

import csv
import re
import shlex
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import yaml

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


@dataclass(frozen=True)
class Token:
    """Source location attached to screenplay parse errors."""

    line: int
    column: int = 1


class ParseError(ValueError):
    def __init__(self, message: str, token: Token):
        self.message = message
        self.token = token
        self.line = token.line
        self.column = token.column
        super().__init__(f"{token.line}:{token.column}: {message}")


DELIVERY_DEFAULTS = {
    "emotion": "neutral",
    "intensity": "0.45",
    "pace": "108",
    "style": "natural narration",
    "direction": "Read clearly and naturally.",
    "gain": "0dB",
    "breath": "false",
    "emphasis": "",
}
MUSIC_DEFAULTS = {
    "negative": "",
    "intensity": "0.30",
    "bpm": "90",
    "key": "C major",
    "brightness": "0.50",
    "width": "1.00",
}
SFX_DEFAULTS = {"negative": "", "duration": "12s"}
MUSIC_PLAY_DEFAULTS = {
    "gain": "-22dB",
    "fade_in": "0ms",
    "duck": "-6dB",
    "duck_attack": "120ms",
    "duck_release": "700ms",
}
REGION_DEFAULTS = {
    "fit": "loop",
    "gain": "-30dB",
    "fade_in": "0ms",
    "fade_out": "0ms",
    "curve": "equal_power",
    "pan": "0",
    "width": "1",
    "role": "ambience",
    "duck": "-8dB",
    "duck_attack": "120ms",
    "duck_release": "700ms",
}
SFX_PLAY_DEFAULTS = {
    "gain": "-18dB",
    "pan": "0",
    "role": "accent",
    "width": "1",
    "perspective": "medium",
    "placement": "under",
    "occurrence": "1",
    "offset": "0ms",
}
AUDIO_PLAY_DEFAULTS = {
    "gain": "-12dB",
    "pre": "0ms",
    "post": "0ms",
    "mode": "overlay",
    "occurrence": "1",
    "offset": "0ms",
}
LEVELS = {
    "very low": "-38dB",
    "low": "-28dB",
    "under": "-22dB",
    "present": "-12dB",
    "foreground": "0dB",
}
PACE_LABELS = {"slow": "88", "measured": "100", "quick": "128"}
EMOTIONS = {
    "neutral",
    "intimate",
    "suspense",
    "fear",
    "urgency",
    "melancholy",
    "anger",
    "relief",
    "wonder",
}
HEADER_DELIMITER = "---"
HEADER_FIELDS = {
    "opentales",
    "title",
    "language",
    "synopsis",
    "seed",
    "narrator",
    "actors",
    "presets",
    "music",
    "sounds",
    "sources",
}
SCENE_RE = re.compile(r"^#\s+(?P<title>.+?)\s*$")
MACRO_RE = re.compile(r"^macro\s+(?P<name>[A-Za-z][\w-]*)\s*:\s*$")
SPEAKER_RE = re.compile(r"^(?P<speaker>[A-Z][A-Z0-9 _-]*)(?:\s*\((?P<delivery>[^)]*)\))?\s*$")


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys instead of overwriting them."""


def _construct_unique_mapping(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.YAMLError(f"duplicate front-matter key {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "scene"


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _properties(value: Any, line: int, label: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ParseError(f"{label} must be a mapping", _token(line))
    return {str(key).replace("-", "_"): _value(item) for key, item in value.items()}


def _token(line: int):
    return Token(line, 1)


class ScreenplayParser:
    """Parse the concise, screenplay-style OpenTales format into the existing AST."""

    def __init__(self, source: str, source_path: Path):
        self.source = source.replace("\r\n", "\n")
        self.source_path = source_path
        self.header, self.body, self.body_line = self._split_front_matter()
        self.assets: dict[str, AssetDeclaration] = {}
        self.narrators: dict[str, NarratorDeclaration] = {}
        self.actors: dict[str, ActorDeclaration] = {}
        self.presets: dict[str, DeliveryPreset] = {}
        self.macros: dict[str, list[Instruction]] = {}
        self._last_text = ""

    def _split_front_matter(self) -> tuple[dict[str, Any], list[str], int]:
        lines = self.source.split("\n")
        if not lines or lines[0].strip() != HEADER_DELIMITER:
            raise ParseError("screenplay scripts must start with '---'", _token(1))
        try:
            end = next(
                index
                for index, value in enumerate(lines[1:], 1)
                if value.strip() == HEADER_DELIMITER
            )
        except StopIteration as error:
            raise ParseError("front matter is missing its closing '---'", _token(1)) from error
        try:
            header = yaml.load("\n".join(lines[1:end]), Loader=_UniqueKeyLoader) or {}
        except yaml.YAMLError as error:
            raise ParseError(f"invalid screenplay front matter: {error}", _token(1)) from error
        if not isinstance(header, dict):
            raise ParseError("front matter must be a mapping", _token(1))
        return header, lines[end + 1 :], end + 2

    def _declare_voice(self, name: str, value: Any, narrator: bool, line: int) -> None:
        properties = (
            {"persona": _value(value)} if isinstance(value, str) else _properties(value, line, name)
        )
        properties.pop("role", None)
        if name in self.narrators or name in self.actors:
            raise ParseError(f"duplicate voice {name!r}", _token(line))
        if narrator:
            self.narrators[name] = NarratorDeclaration(name, properties, Span(line, 1))
        else:
            self.actors[name] = ActorDeclaration(name, properties, Span(line, 1))

    def _declare_asset(
        self, kind: Literal["music", "sfx", "audio"], name: str, value: Any, line: int
    ) -> None:
        key = f"{kind}:{name}"
        if key in self.assets:
            raise ParseError(f"duplicate asset {key!r}", _token(line))
        if isinstance(value, str):
            value = {"generate": {"prompt": value}}
        if not isinstance(value, Mapping):
            raise ParseError(f"asset {name!r} must be a string or mapping", _token(line))
        if "file" in value:
            mode: Literal["file", "generate"] = "file"
            path = _value(value["file"])
            properties = _properties(
                {key: item for key, item in value.items() if key != "file"}, line, name
            )
        else:
            mode = "generate"
            path = None
            generated = value.get("generate", value)
            properties = _properties(generated, line, name)
            if kind == "music":
                properties = {**MUSIC_DEFAULTS, **properties}
            elif kind == "sfx":
                properties = {**SFX_DEFAULTS, **properties}
        if kind == "audio" and mode != "file":
            raise ParseError("sources must declare a file", _token(line))
        self.assets[key] = AssetDeclaration(kind, name, mode, path, properties, Span(line, 1))

    def _declarations(self) -> tuple[str, str, str, int | None]:
        unknown_fields = sorted(str(key) for key in self.header.keys() - HEADER_FIELDS)
        if unknown_fields:
            raise ParseError(
                f"front matter has unknown field(s): {', '.join(unknown_fields)}", _token(1)
            )
        if "opentales" in self.header and self.header["opentales"] != 2:
            raise ParseError("opentales must be version 2", _token(1))
        for key in ("title", "language", "synopsis"):
            if key not in self.header:
                raise ParseError(f"front matter is missing {key!r}", _token(1))
        seed = self.header.get("seed")
        if seed is not None and not isinstance(seed, int):
            raise ParseError("seed must be an integer", _token(1))

        if "narrator" in self.header:
            self._declare_voice("narrator", self.header["narrator"], True, 1)
        for name, value in _mapping(self.header.get("actors"), 1, "actors").items():
            self._declare_voice(str(name), value, False, 1)
        for name, value in _mapping(self.header.get("presets"), 1, "presets").items():
            self.presets[str(name)] = DeliveryPreset(
                str(name), _properties(value, 1, f"preset {name}"), Span(1, 1)
            )
        asset_sections: tuple[tuple[str, Literal["music", "sfx", "audio"]], ...] = (
            ("music", "music"),
            ("sounds", "sfx"),
            ("sources", "audio"),
        )
        for key, kind in asset_sections:
            for name, value in _mapping(self.header.get(key), 1, key).items():
                self._declare_asset(
                    cast(Literal["music", "sfx", "audio"], kind), str(name), value, 1
                )
        return (
            _value(self.header["title"]),
            _value(self.header["language"]),
            _value(self.header["synopsis"]),
            seed,
        )

    def _delivery(self, text: str, line: int) -> tuple[dict[str, str], str | None]:
        properties: dict[str, str] = {}
        preset = None
        for part in _parts(text):
            normalized = part.casefold()
            if normalized.startswith("@"):
                preset = normalized[1:]
            elif normalized in EMOTIONS:
                properties["emotion"] = normalized
            elif normalized in PACE_LABELS:
                properties["pace"] = PACE_LABELS[normalized]
            elif "=" in part:
                key, value = part.split("=", 1)
                properties[key.strip().replace("-", "_")] = value.strip()
            elif normalized == "quiet":
                properties["gain"] = "-3dB"
            else:
                raise ParseError(f"unknown delivery modifier {part!r}", _token(line))
        if preset is None:
            properties = {**DELIVERY_DEFAULTS, **properties}
        return properties, preset

    def _cue_properties(self, text: str, defaults: dict[str, str], line: int) -> dict[str, str]:
        properties = dict(defaults)
        for part in _parts(text):
            normalized = part.casefold()
            if normalized in LEVELS:
                properties["gain"] = LEVELS[normalized]
            elif normalized == "loop":
                properties["fit"] = "loop"
            elif normalized == "duck narration":
                properties["duck"] = "-8dB"
            elif normalized == "duck off":
                properties["duck"] = "off"
                properties.pop("duck_attack", None)
                properties.pop("duck_release", None)
            elif normalized.startswith("fade in "):
                properties["fade_in"] = part[8:].strip()
            elif normalized.startswith("fade out "):
                properties["fade_out"] = part[9:].strip()
            elif normalized.startswith("from ") and " to " in normalized:
                before, after = re.split(r"\s+to\s+", part[5:], maxsplit=1, flags=re.IGNORECASE)
                properties["from_marker"] = before.strip()
                properties["to_marker"] = after.strip()
            elif normalized.startswith("as "):
                properties["as"] = part[3:].strip()
            elif "=" in part:
                key, value = part.split("=", 1)
                key = key.strip().replace("-", "_")
                properties[key] = value.strip()
                if key == "duck" and value.strip().casefold() == "off":
                    properties.pop("duck_attack", None)
                    properties.pop("duck_release", None)
            elif normalized:
                raise ParseError(f"unknown cue modifier {part!r}", _token(line))
        return properties

    @staticmethod
    def _scene_marker(scene_id: str, boundary: Literal["start", "end"]) -> str:
        return f"scene-{scene_id}-{boundary}"

    def _action(self, content: str, line: int, scene_id: str) -> list[Instruction]:
        head, separator, option_text = content.partition(":")
        words = shlex.split(head)
        if not words:
            raise ParseError("empty cue", _token(line))
        operation = words[0].casefold()
        options = option_text.strip() if separator else ""
        span = Span(line, 1)
        if operation in {"pause", "wait"}:
            if len(words) != 2 or options:
                raise ParseError(f"{operation} requires one duration", _token(line))
            return [Instruction(operation, None, None, None, {"duration": words[1]}, None, span)]
        if operation == "mark":
            if len(words) != 2:
                raise ParseError("mark requires one name", _token(line))
            return [
                Instruction(
                    "mark",
                    words[1],
                    None,
                    None,
                    self._cue_properties(options, {}, line),
                    None,
                    span,
                )
            ]
        if operation == "music":
            if len(words) != 2:
                raise ParseError("music requires an asset name", _token(line))
            return [
                Instruction(
                    "music_play",
                    words[1],
                    None,
                    None,
                    self._cue_properties(options, MUSIC_PLAY_DEFAULTS, line),
                    None,
                    span,
                )
            ]
        if operation == "stop":
            if len(words) != 3 or words[1].casefold() != "music":
                raise ParseError("use '[stop music <asset>]'", _token(line))
            properties = self._cue_properties(options, {"fade_out": "0ms"}, line)
            return [Instruction("music_stop", words[2], None, None, properties, None, span)]
        if operation == "region":
            if len(words) != 2:
                raise ParseError(f"{operation} requires an instance name", _token(line))
            properties = self._cue_properties(options, REGION_DEFAULTS, line)
            source = properties.pop("use", None)
            if source is None or ":" not in source:
                raise ParseError(f"{operation} requires use=<music|sfx>:<asset>", _token(line))
            kind, target = source.split(":", 1)
            if kind not in {"music", "sfx"} or not target:
                raise ParseError("region use must name a music or sfx asset", _token(line))
            properties["asset_kind"] = kind
            properties.setdefault("from_marker", self._scene_marker(scene_id, "start"))
            properties.setdefault("to_marker", self._scene_marker(scene_id, "end"))
            return [Instruction(operation, target, words[1], None, properties, None, span)]
        if operation == "sound":
            if len(words) != 2:
                raise ParseError("sound requires an asset name", _token(line))
            properties = self._cue_properties(options, SFX_PLAY_DEFAULTS, line)
            instance = properties.pop("as", f"{words[1]}-{line}")
            properties.setdefault("anchor", self._last_text)
            return [Instruction("sfx_play", words[1], instance, None, properties, None, span)]
        if operation == "audio":
            if len(words) != 2:
                raise ParseError("audio requires an asset name", _token(line))
            properties = self._cue_properties(options, AUDIO_PLAY_DEFAULTS, line)
            instance = properties.pop("as", f"{words[1]}-{line}")
            properties.setdefault("anchor", self._last_text)
            return [Instruction("audio_play", words[1], instance, None, properties, None, span)]
        if operation == "transition":
            if len(words) != 4 or words[2].casefold() != "to":
                raise ParseError(
                    "use '[transition <region> to <region>: at=<marker>, duration=<time>]'",
                    _token(line),
                )
            properties = self._cue_properties(options, {}, line)
            properties["from_region"] = words[1]
            properties["to_region"] = words[3]
            return [Instruction("transition", None, None, None, properties, None, span)]
        if operation == "use":
            if len(words) != 2 or options:
                raise ParseError("use requires one macro name", _token(line))
            try:
                return [
                    Instruction(
                        item.operation,
                        item.target,
                        item.instance,
                        item.preset,
                        dict(item.properties),
                        item.text,
                        span,
                    )
                    for item in self.macros[words[1]]
                ]
            except KeyError as error:
                raise ParseError(f"unknown macro {words[1]!r}", _token(line)) from error
        if operation == "repeat":
            if len(words) < 3:
                raise ParseError("use '[repeat <count> <cue>]'", _token(line))
            try:
                count = int(words[1])
            except ValueError as error:
                raise ParseError("repeat count must be an integer", _token(line)) from error
            if not 1 <= count <= 100:
                raise ParseError("repeat count must be between 1 and 100", _token(line))
            repeated = self._action(
                " ".join(words[2:]) + (f": {options}" if options else ""), line, scene_id
            )
            return [item for _ in range(count) for item in repeated]
        raise ParseError(f"unknown cue {operation!r}", _token(line))

    def _parse_macro(self, start: int, name: str) -> int:
        instructions: list[Instruction] = []
        index = start
        while index < len(self.body):
            raw = self.body[index]
            stripped = raw.strip()
            if not stripped:
                index += 1
                continue
            if not raw.startswith((" ", "\t")):
                break
            if not (stripped.startswith("[") and stripped.endswith("]")):
                raise ParseError("macro bodies contain only cues", _token(self.body_line + index))
            instructions.extend(self._action(stripped[1:-1], self.body_line + index, "macro"))
            index += 1
        self.macros[name] = instructions
        return index

    def _parse_scenes(self) -> list[SceneDeclaration]:
        scenes: list[SceneDeclaration] = []
        scene_ids: set[str] = set()
        current: SceneDeclaration | None = None
        speaker: tuple[str, dict[str, str], str | None] | None = None
        paragraph: list[str] = []

        def flush() -> None:
            nonlocal paragraph
            if not paragraph:
                return
            if current is None or speaker is None:
                raise ParseError(
                    "narration must follow a speaker heading", _token(self.body_line + index)
                )
            voice, properties, preset = speaker
            spoken = "\n".join(paragraph).strip()
            current.instructions.append(
                Instruction(
                    "say",
                    voice,
                    None,
                    preset,
                    dict(properties),
                    spoken,
                    Span(self.body_line + index, 1),
                )
            )
            self._last_text = spoken
            paragraph = []

        def close_scene() -> None:
            flush()
            if current is not None:
                current.instructions.append(
                    Instruction(
                        "mark",
                        self._scene_marker(current.scene_id, "end"),
                        None,
                        None,
                        {},
                        None,
                        current.span,
                    )
                )

        index = 0
        while index < len(self.body):
            raw = self.body[index]
            line = self.body_line + index
            stripped = raw.strip()
            if not stripped:
                flush()
                index += 1
                continue
            if stripped.startswith("//"):
                index += 1
                continue
            if match := MACRO_RE.match(stripped):
                flush()
                if current is not None:
                    raise ParseError("macros must be declared before scenes", _token(line))
                if match["name"] in self.macros:
                    raise ParseError(f"duplicate macro {match['name']!r}", _token(line))
                index = self._parse_macro(index + 1, match["name"])
                continue
            if match := SCENE_RE.match(stripped):
                close_scene()
                title = match["title"]
                scene_id = _slug(title)
                if scene_id in scene_ids:
                    raise ParseError(f"duplicate scene {scene_id!r}", _token(line))
                current = SceneDeclaration(scene_id, title, [], Span(line, 1))
                current.instructions.append(
                    Instruction(
                        "mark",
                        self._scene_marker(scene_id, "start"),
                        None,
                        None,
                        {},
                        None,
                        Span(line, 1),
                    )
                )
                scenes.append(current)
                scene_ids.add(scene_id)
                speaker = None
                index += 1
                continue
            if current is None:
                raise ParseError("expected a scene heading", _token(line))
            if stripped.startswith("[") and stripped.endswith("]"):
                flush()
                current.instructions.extend(self._action(stripped[1:-1], line, current.scene_id))
                index += 1
                continue
            if match := SPEAKER_RE.match(stripped):
                flush()
                name = _slug(match["speaker"])
                if name not in self.narrators and name not in self.actors:
                    raise ParseError(f"unknown speaker {match['speaker']!r}", _token(line))
                properties, preset = self._delivery(match["delivery"] or "", line)
                speaker = (name, properties, preset)
                index += 1
                continue
            if speaker is None:
                raise ParseError("text must follow a speaker heading", _token(line))
            paragraph.append(stripped)
            index += 1
        close_scene()
        return scenes

    def parse(self) -> Program:
        title, language, synopsis, seed = self._declarations()
        scenes = self._parse_scenes()
        return Program(
            title=title,
            language=language,
            synopsis=synopsis,
            generation_seed=seed,
            narrators=self.narrators,
            actors=self.actors,
            presets=self.presets,
            assets=self.assets,
            scenes=scenes,
            source_path=self.source_path,
        )


def _mapping(value: Any, line: int, label: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ParseError(f"{label} must be a mapping", _token(line))
    return {str(key): item for key, item in value.items()}


def _parts(value: str) -> Iterable[str]:
    if not value.strip():
        return ()
    return (
        part.strip()
        for part in csv.reader([value], skipinitialspace=True).__next__()
        if part.strip()
    )


def parse_program(source: str, source_path: Path) -> Program:
    return ScreenplayParser(source, source_path).parse()
