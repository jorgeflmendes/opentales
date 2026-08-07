from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .visitor import ASTVisitor


@dataclass(frozen=True)
class Span:
    line: int
    column: int


@dataclass(frozen=True)
class AssetDeclaration:
    kind: Literal["music", "sfx", "audio"]
    name: str
    mode: Literal["file", "generate"]
    path: str | None
    properties: dict[str, Any]
    span: Span

    def accept(self, visitor: ASTVisitor) -> Any:
        return visitor.visit_asset(self)


@dataclass(frozen=True)
class NarratorDeclaration:
    name: str
    properties: dict[str, Any]
    span: Span

    def accept(self, visitor: ASTVisitor) -> Any:
        return visitor.visit_narrator(self)


@dataclass(frozen=True)
class ActorDeclaration:
    name: str
    properties: dict[str, Any]
    span: Span

    def accept(self, visitor: ASTVisitor) -> Any:
        return visitor.visit_actor(self)


@dataclass(frozen=True)
class Instruction:
    operation: str
    target: str | None
    instance: str | None
    preset: str | None
    properties: dict[str, Any]
    text: str | None
    span: Span

    def accept(self, visitor: ASTVisitor) -> Any:
        return visitor.visit_instruction(self)


@dataclass
class SceneDeclaration:
    scene_id: str
    name: str
    instructions: list[Instruction] = field(default_factory=list)
    span: Span = Span(1, 1)

    def accept(self, visitor: ASTVisitor) -> Any:
        return visitor.visit_scene(self)


@dataclass(frozen=True)
class DeliveryPreset:
    name: str
    properties: dict[str, Any]
    span: Span

    def accept(self, visitor: ASTVisitor) -> Any:
        return visitor.visit_preset(self)


@dataclass
class Program:
    title: str
    language: str
    synopsis: str
    generation_seed: int | None
    narrators: dict[str, NarratorDeclaration]
    actors: dict[str, ActorDeclaration]
    presets: dict[str, DeliveryPreset]
    assets: dict[str, AssetDeclaration]
    scenes: list[SceneDeclaration]
    source_path: Path

    def accept(self, visitor: ASTVisitor) -> Any:
        return visitor.visit_program(self)
