from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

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
from .lexer import Token, tokenize


class ParseError(ValueError):
    def __init__(self, message: str, token: Token):
        self.message = message
        self.token = token
        self.line = token.line
        self.column = token.column
        super().__init__(f"{token.line}:{token.column}: {message}")


class Parser:
    def __init__(self, source: str, source_path: Path):
        self.tokens = tokenize(source)
        self.position = 0
        self.source_path = source_path
        self.macros: dict[str, list[Instruction]] = {}

    @property
    def current(self) -> Token:
        return self.tokens[self.position]

    def take(self) -> Token:
        token = self.current
        self.position += 1
        return token

    def atom(self, expected: str | None = None) -> Token:
        token = self.current
        if token.kind != "ATOM":
            raise ParseError(f"expected {expected or 'identifier'}", token)
        if expected is not None and token.value != expected:
            raise ParseError(f"expected {expected!r}, found {token.value!r}", token)
        return self.take()

    def string(self) -> str:
        token = self.current
        if token.kind != "STRING":
            raise ParseError("expected quoted string", token)
        self.take()
        return token.value

    def expect(self, kind: str) -> Token:
        token = self.current
        if token.kind != kind:
            raise ParseError(f"expected {kind!r}", token)
        return self.take()

    def properties(self) -> dict[str, Any]:
        self.expect("{")
        values: dict[str, Any] = {}
        while self.current.kind != "}":
            key_token = self.atom()
            key = key_token.value.replace("-", "_")
            if key in values:
                raise ParseError(f"duplicate property {key!r}", key_token)
            token = self.current
            if token.kind not in {"ATOM", "STRING"}:
                raise ParseError(f"expected value for {key!r}", token)
            values[key] = self.take().value
        self.expect("}")
        return values

    def parse_asset(self, kind: str) -> AssetDeclaration:
        keyword = self.take()
        if kind not in {"music", "sfx", "audio"}:
            raise ParseError(f"unknown asset kind {kind!r}", keyword)
        name = self.atom().value
        mode = self.atom().value
        if mode not in {"file", "generate"}:
            raise ParseError("asset mode must be file or generate", self.tokens[self.position - 1])
        asset_kind = cast(Literal["music", "sfx", "audio"], kind)
        asset_mode = cast(Literal["file", "generate"], mode)
        path = self.string() if mode == "file" else None
        properties = self.properties()
        return AssetDeclaration(
            kind=asset_kind,
            name=name,
            mode=asset_mode,
            path=path,
            properties=properties,
            span=Span(keyword.line, keyword.column),
        )

    def parse_narrator(self) -> NarratorDeclaration:
        keyword = self.take()
        name = self.atom().value
        return NarratorDeclaration(
            name=name,
            properties=self.properties(),
            span=Span(keyword.line, keyword.column),
        )

    def parse_actor(self) -> ActorDeclaration:
        keyword = self.take()
        name = self.atom().value
        return ActorDeclaration(
            name=name,
            properties=self.properties(),
            span=Span(keyword.line, keyword.column),
        )

    def parse_preset(self) -> DeliveryPreset:
        keyword = self.take()
        name = self.atom().value
        return DeliveryPreset(
            name=name,
            properties=self.properties(),
            span=Span(keyword.line, keyword.column),
        )

    def parse_macro_block(self) -> None:
        self.take()  # consume 'macro'
        name_token = self.atom()
        name = name_token.value
        if name in self.macros:
            raise ParseError(f"duplicate macro {name!r}", name_token)
        self.expect("{")
        instructions: list[Instruction] = []
        while self.current.kind != "}":
            result = self.parse_instruction()
            if isinstance(result, list):
                instructions.extend(result)
            else:
                instructions.append(result)
        self.expect("}")
        self.macros[name] = instructions

    def parse_instruction(self) -> Instruction | list[Instruction]:
        token = self.atom()
        span = Span(token.line, token.column)
        if token.value == "say":
            target = self.atom().value
            preset = None
            if self.current.kind == "ATOM" and self.current.value == "using":
                self.take()
                preset = self.atom().value
            properties = self.properties() if self.current.kind == "{" else {}
            nested_text = properties.pop("text", None)
            if nested_text is not None:
                if self.current.kind == "STRING":
                    raise ParseError(
                        "say text must be inside the block or after it, not both",
                        self.current,
                    )
                text = str(nested_text)
            else:
                text = self.string()
            return Instruction("say", target, None, preset, properties, text, span)
        if token.value in {"pause", "wait"}:
            duration = self.take()
            if duration.kind not in {"ATOM", "STRING"}:
                raise ParseError(f"{token.value} requires a duration", duration)
            return Instruction(
                token.value, None, None, None, {"duration": duration.value}, None, span
            )
        if token.value == "mark":
            name = self.atom().value
            properties = self.properties() if self.current.kind == "{" else {}
            return Instruction("mark", name, None, None, properties, None, span)
        if token.value == "insert":
            macro_name = self.atom().value
            if macro_name not in self.macros:
                raise ParseError(f"unknown macro {macro_name!r}", token)
            return [
                Instruction(
                    i.operation, i.target, i.instance, i.preset, dict(i.properties), i.text, span
                )
                for i in self.macros[macro_name]
            ]
        if token.value == "region":
            instance = self.atom().value
            self.atom("use")
            kind_token = self.atom()
            kind = kind_token.value
            if kind not in {"music", "sfx"}:
                raise ParseError("region asset kind must be music or sfx", kind_token)
            target = self.atom().value
            self.atom("from")
            from_marker = self.atom().value
            self.atom("to")
            to_marker = self.atom().value
            properties = self.properties() if self.current.kind == "{" else {}
            properties.update(
                {
                    "asset_kind": kind,
                    "from_marker": from_marker,
                    "to_marker": to_marker,
                }
            )
            return Instruction("region", target, instance, None, properties, None, span)
        if token.value == "clip":
            kind_token = self.atom()
            kind = kind_token.value
            if kind not in {"music", "sfx"}:
                raise ParseError("clip asset kind must be music or sfx", kind_token)
            target = self.atom().value
            self.atom("as")
            instance = self.atom().value
            self.atom("from")
            from_marker = self.atom().value
            self.atom("to")
            to_marker = self.atom().value
            properties = self.properties() if self.current.kind == "{" else {}
            properties.update(
                {
                    "asset_kind": kind,
                    "from_marker": from_marker,
                    "to_marker": to_marker,
                }
            )
            return Instruction("clip", target, instance, None, properties, None, span)
        if token.value == "underscore":
            target = self.atom().value
            self.atom("from")
            from_marker = self.atom().value
            self.atom("to")
            to_marker = self.atom().value
            properties = self.properties() if self.current.kind == "{" else {}
            properties.update(
                {
                    "asset_kind": "music",
                    "from_marker": from_marker,
                    "to_marker": to_marker,
                }
            )
            return Instruction(
                "region", target, f"underscore-{target}-{from_marker}", None, properties, None, span
            )
        if token.value == "ambience":
            target = self.atom().value
            self.atom("from")
            from_marker = self.atom().value
            self.atom("to")
            to_marker = self.atom().value
            properties = self.properties() if self.current.kind == "{" else {}
            properties.update(
                {
                    "asset_kind": "sfx",
                    "from_marker": from_marker,
                    "to_marker": to_marker,
                }
            )
            return Instruction(
                "region", target, f"ambience-{target}-{from_marker}", None, properties, None, span
            )
        if token.value == "transition":
            from_region = self.atom().value
            self.atom("to")
            to_region = self.atom().value
            properties = self.properties()
            properties["from_region"] = from_region
            properties["to_region"] = to_region
            return Instruction("transition", None, None, None, properties, None, span)
        if token.value == "music":
            operation_token = self.atom()
            operation = operation_token.value
            if operation not in {"play", "stop"}:
                raise ParseError("music operation must be play or stop", operation_token)
            target = self.atom().value
            return Instruction(
                f"music_{operation}", target, None, None, self.properties(), None, span
            )
        if token.value == "sfx":
            self.atom("play")
            target = self.atom().value
            self.atom("as")
            instance = self.atom().value
            return Instruction("sfx_play", target, instance, None, self.properties(), None, span)
        if token.value == "audio":
            self.atom("play")
            target = self.atom().value
            instance = None
            if self.current.kind == "ATOM" and self.current.value == "as":
                self.take()
                instance = self.atom().value
            return Instruction("audio_play", target, instance, None, self.properties(), None, span)
        if token.value == "repeat":
            count_token = self.atom()
            try:
                count = int(count_token.value)
            except ValueError as error:
                raise ParseError("repeat count must be an integer", count_token) from error
            if not 1 <= count <= 100:
                raise ParseError("repeat count must be between 1 and 100", count_token)
            self.expect("{")
            instructions = []
            while self.current.kind != "}":
                result = self.parse_instruction()
                if isinstance(result, list):
                    instructions.extend(result)
                else:
                    instructions.append(result)
            self.expect("}")
            unrolled = []
            for _ in range(count):
                for i in instructions:
                    unrolled.append(
                        Instruction(
                            i.operation,
                            i.target,
                            i.instance,
                            i.preset,
                            dict(i.properties),
                            i.text,
                            i.span,
                        )
                    )
            return unrolled
        raise ParseError(f"unknown instruction {token.value!r}", token)

    def parse_scene(self) -> SceneDeclaration:
        keyword = self.atom("scene")
        scene_id = self.atom().value
        name = self.string()
        self.expect("{")
        instructions: list[Instruction] = []
        while self.current.kind != "}":
            result = self.parse_instruction()
            if isinstance(result, list):
                instructions.extend(result)
            else:
                instructions.append(result)
        self.expect("}")
        return SceneDeclaration(scene_id, name, instructions, Span(keyword.line, keyword.column))

    def parse(self) -> Program:
        root = self.atom()
        if root.value not in {"production", "podcast"}:
            raise ParseError(
                f"expected 'production' or legacy 'podcast', found {root.value!r}",
                root,
            )
        self.expect("{")
        title = language = synopsis = None
        generation_seed = None
        narrators: dict[str, NarratorDeclaration] = {}
        actors: dict[str, ActorDeclaration] = {}
        presets: dict[str, DeliveryPreset] = {}
        assets: dict[str, AssetDeclaration] = {}
        while self.current.kind != "}":
            token = self.current
            if token.kind != "ATOM":
                raise ParseError("expected declaration", token)
            if token.value in {"title", "language", "synopsis"}:
                key = self.take().value
                value = self.string()
                if key == "title":
                    title = value
                elif key == "language":
                    language = value
                else:
                    synopsis = value
            elif token.value == "seed":
                if generation_seed is not None:
                    raise ParseError("duplicate production seed", token)
                self.take()
                value = self.atom()
                try:
                    generation_seed = int(value.value)
                except ValueError as error:
                    raise ParseError("production seed must be an integer", value) from error
                if not 0 <= generation_seed <= 2**63 - 1:
                    raise ParseError("production seed must be between 0 and 2^63 - 1", value)
            elif token.value == "narrator":
                declaration = self.parse_narrator()
                if declaration.name in narrators:
                    raise ParseError(f"duplicate narrator {declaration.name!r}", token)
                narrators[declaration.name] = declaration
            elif token.value == "actor":
                declaration = self.parse_actor()
                if declaration.name in actors:
                    raise ParseError(f"duplicate actor {declaration.name!r}", token)
                actors[declaration.name] = declaration
            elif token.value == "preset":
                declaration = self.parse_preset()
                if declaration.name in presets:
                    raise ParseError(f"duplicate preset {declaration.name!r}", token)
                presets[declaration.name] = declaration
            elif token.value == "macro":
                self.parse_macro_block()
            elif token.value in {"music", "sfx", "audio"}:
                declaration = self.parse_asset(token.value)
                key = f"{declaration.kind}:{declaration.name}"
                if key in assets:
                    raise ParseError(f"duplicate asset {key!r}", token)
                assets[key] = declaration
            else:
                raise ParseError(f"unknown declaration {token.value!r}", token)
        self.expect("}")
        self.atom("timeline")
        self.expect("{")
        scenes: list[SceneDeclaration] = []
        scene_ids: set[str] = set()
        while self.current.kind != "}":
            scene = self.parse_scene()
            if scene.scene_id in scene_ids:
                token = self.tokens[self.position - 1]
                raise ParseError(f"duplicate scene {scene.scene_id!r}", token)
            scene_ids.add(scene.scene_id)
            scenes.append(scene)
        self.expect("}")
        if self.current.kind != "EOF":
            raise ParseError("unexpected content after timeline", self.current)
        missing = [
            name
            for name, value in (("title", title), ("language", language), ("synopsis", synopsis))
            if value is None
        ]
        if missing:
            raise ParseError(f"missing declaration(s): {', '.join(missing)}", self.current)
        return Program(
            title=title or "",
            language=language or "",
            synopsis=synopsis or "",
            generation_seed=generation_seed,
            narrators=narrators,
            actors=actors,
            presets=presets,
            assets=assets,
            scenes=scenes,
            source_path=self.source_path,
        )


def parse_program(source: str, source_path: Path) -> Program:
    return Parser(source, source_path).parse()
