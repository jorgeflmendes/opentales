from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .ast import (
    ActorDeclaration,
    AssetDeclaration,
    DeliveryPreset,
    Instruction,
    NarratorDeclaration,
    Program,
    SceneDeclaration,
)


class ASTVisitor(ABC):
    """Base interface for AST visitors."""

    @abstractmethod
    def visit_program(self, node: Program) -> Any: ...

    @abstractmethod
    def visit_narrator(self, node: NarratorDeclaration) -> Any: ...

    @abstractmethod
    def visit_actor(self, node: ActorDeclaration) -> Any: ...

    @abstractmethod
    def visit_preset(self, node: DeliveryPreset) -> Any: ...

    @abstractmethod
    def visit_asset(self, node: AssetDeclaration) -> Any: ...

    @abstractmethod
    def visit_scene(self, node: SceneDeclaration) -> Any: ...

    @abstractmethod
    def visit_instruction(self, node: Instruction) -> Any: ...
