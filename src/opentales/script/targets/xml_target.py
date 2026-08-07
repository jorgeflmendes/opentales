from __future__ import annotations

import xml.etree.ElementTree as ET

from ..ast import (
    ActorDeclaration,
    AssetDeclaration,
    DeliveryPreset,
    Instruction,
    NarratorDeclaration,
    Program,
    SceneDeclaration,
)
from ..visitor import ASTVisitor


class XMLWriter(ASTVisitor):
    """Serialize the AST as XML for inspection."""

    def __init__(self) -> None:
        self.root: ET.Element | None = None
        self._current_parent: ET.Element | None = None

    def visit_program(self, node: Program) -> None:
        self.root = ET.Element("Program")
        self.root.set("title", node.title)
        self.root.set("language", node.language)
        self.root.set("synopsis", node.synopsis)

        self._current_parent = self.root

        for narrator in node.narrators.values():
            narrator.accept(self)

        for actor in node.actors.values():
            actor.accept(self)

        for preset in node.presets.values():
            preset.accept(self)

        for asset in node.assets.values():
            asset.accept(self)

        for scene in node.scenes:
            scene.accept(self)

    def visit_narrator(self, node: NarratorDeclaration) -> None:
        assert self._current_parent is not None
        elem = ET.SubElement(self._current_parent, "Narrator")
        elem.set("name", node.name)
        for k, v in node.properties.items():
            prop = ET.SubElement(elem, "Property")
            prop.set("key", k)
            prop.text = str(v)

    def visit_actor(self, node: ActorDeclaration) -> None:
        assert self._current_parent is not None
        elem = ET.SubElement(self._current_parent, "Actor")
        elem.set("name", node.name)
        for key, value in node.properties.items():
            prop = ET.SubElement(elem, "Property")
            prop.set("key", key)
            prop.text = str(value)

    def visit_preset(self, node: DeliveryPreset) -> None:
        assert self._current_parent is not None
        elem = ET.SubElement(self._current_parent, "Preset")
        elem.set("name", node.name)
        for k, v in node.properties.items():
            prop = ET.SubElement(elem, "Property")
            prop.set("key", k)
            prop.text = str(v)

    def visit_asset(self, node: AssetDeclaration) -> None:
        assert self._current_parent is not None
        elem = ET.SubElement(self._current_parent, "Asset")
        elem.set("kind", node.kind)
        elem.set("name", node.name)
        elem.set("mode", node.mode)
        if node.path:
            elem.set("path", node.path)
        for k, v in node.properties.items():
            prop = ET.SubElement(elem, "Property")
            prop.set("key", k)
            prop.text = str(v)

    def visit_scene(self, node: SceneDeclaration) -> None:
        assert self._current_parent is not None
        elem = ET.SubElement(self._current_parent, "Scene")
        elem.set("id", node.scene_id)
        elem.set("name", node.name)

        prev_parent = self._current_parent
        self._current_parent = elem
        for instr in node.instructions:
            instr.accept(self)
        self._current_parent = prev_parent

    def visit_instruction(self, node: Instruction) -> None:
        assert self._current_parent is not None
        elem = ET.SubElement(self._current_parent, "Instruction")
        elem.set("operation", node.operation)
        if node.target:
            elem.set("target", node.target)
        if node.instance:
            elem.set("instance", node.instance)
        if node.preset:
            elem.set("preset", node.preset)

        if node.text:
            text_elem = ET.SubElement(elem, "Text")
            text_elem.text = node.text

        for k, v in node.properties.items():
            prop = ET.SubElement(elem, "Property")
            prop.set("key", k)
            prop.text = str(v)

    def get_xml_string(self) -> str:
        if self.root is None:
            return ""
        return ET.tostring(self.root, encoding="unicode")
