from __future__ import annotations

import hashlib
from typing import Any

from pydantic import ValidationError

from ...models import (
    ArchivalClip,
    AudioRegion,
    BgmCue,
    Delivery,
    DramaticPause,
    Emotion,
    PerformanceBeat,
    ProductionPlan,
    RegionSource,
    RegionTransition,
    Scene,
    SfxCue,
    TextAnchor,
    TimelineMarker,
)
from ..ast import (
    ActorDeclaration,
    AssetDeclaration,
    DeliveryPreset,
    Instruction,
    NarratorDeclaration,
    Program,
    SceneDeclaration,
    Span,
)
from ..semantic import (
    AUDIO_PLAY_FIELDS,
    AUDIO_PLAY_OPTIONAL_FIELDS,
    MUSIC_PLAY_FIELDS,
    MUSIC_STOP_FIELDS,
    REGION_FIELDS,
    REGION_OPTIONAL_FIELDS,
    SAY_FIELDS,
    SFX_PLAY_FIELDS,
    TRANSITION_FIELDS,
    ScriptCompileError,
    _bool,
    _closed,
    _confined_path,
    _db,
    _duration,
    _duration_value,
    _exact,
    _integer,
    _number,
    _resolved_path,
    _sha,
)
from ..visitor import ASTVisitor


def _asset(program: Program, kind: str, name: str, span: Span) -> AssetDeclaration:
    try:
        return program.assets[f"{kind}:{name}"]
    except KeyError as error:
        raise ScriptCompileError(f"unknown {kind} asset {name!r}", span) from error


def _identity_index(instructions: list[Instruction], target: Instruction) -> int:
    return next(index for index, candidate in enumerate(instructions) if candidate is target)


def _delivery(instruction: Instruction, program: Program) -> Delivery:
    properties = dict(instruction.properties)
    if instruction.preset:
        if instruction.preset not in program.presets:
            raise ScriptCompileError(f"unknown preset {instruction.preset!r}", instruction.span)
        for key, value in program.presets[instruction.preset].properties.items():
            if key not in properties:
                properties[key] = value

    _exact(properties, SAY_FIELDS, instruction.span, "say")
    values = properties
    try:
        return Delivery(
            emotion=Emotion(str(values["emotion"])),
            intensity=_number(values["intensity"], instruction.span, "intensity"),
            pace_wpm=_integer(values["pace"], instruction.span, "pace"),
            style=str(values["style"]),
            direction=str(values["direction"]),
            gain_db=_db(values["gain"], instruction.span),
        )
    except (ValueError, ValidationError) as error:
        raise ScriptCompileError(
            f"invalid narration direction: {error}", instruction.span
        ) from error


class PlanEmitter(ASTVisitor):
    """Lower a validated AST into a production plan and compiler IR."""

    def __init__(self) -> None:
        self._program: Program | None = None
        self._scenes: list[Scene] = []
        self._cue_map: list[dict[str, Any]] = []
        self._source: str | None = None

        self._beats: list[PerformanceBeat] = []
        self._pauses: list[DramaticPause] = []
        self._sfx: list[SfxCue] = []
        self._archives: list[ArchivalClip] = []
        self._markers: list[TimelineMarker] = []
        self._regions: list[AudioRegion] = []
        self._transitions: list[RegionTransition] = []
        self._cue_ir: list[dict[str, Any]] = []

        self._pre_silence: int = 0
        self._lead_in: int = 0
        self._gap_after: int = 0
        self._pending_pause_before: int = 0
        self._elapsed_before_voice: int = 0
        self._spoken_text: str = ""
        self._music_asset: AssetDeclaration | None = None
        self._music_play: Instruction | None = None
        self._music_stop: Instruction | None = None
        self._music_active: bool = False
        self._voice_started: bool = False
        self._voice_finished: bool = False
        self._post_narration_music: int = 0

        self._scene_node: SceneDeclaration | None = None

    def set_source(self, source: str) -> None:
        self._source = source

    @property
    def result(self) -> tuple[ProductionPlan, dict[str, Any]]:
        assert self._program is not None
        narrator = next(iter(self._program.narrators.values()))
        try:
            plan = ProductionPlan(
                schema_version="1.9",
                title=self._program.title,
                language=self._program.language,
                synopsis=self._program.synopsis,
                narrator_persona=str(narrator.properties["persona"]),
                narrator_voice_seed=(
                    int(narrator.properties["voice_seed"])
                    if "voice_seed" in narrator.properties
                    else None
                ),
                narrator_voice_pitch_hz=(
                    float(narrator.properties["voice_pitch_hz"])
                    if "voice_pitch_hz" in narrator.properties
                    else None
                ),
                narrator_reference_audio=(
                    _confined_path(
                        narrator.properties["reference"],
                        self._program.source_path.parent,
                        narrator.span,
                        "narrator reference",
                    )
                    if "reference" in narrator.properties
                    else None
                ),
                narrator_reference_text=(
                    str(narrator.properties["reference_text"])
                    if "reference_text" in narrator.properties
                    else None
                ),
                narrator_reference_sha256=(
                    _sha(narrator.properties["reference_sha256"], narrator.span)
                    if "reference_sha256" in narrator.properties
                    else None
                ),
                generation_seed=self._program.generation_seed,
                scenes=self._scenes,
            )
        except ValidationError as error:
            raise ScriptCompileError(f"invalid production: {error}") from error

        digest = hashlib.sha256(self._source.encode("utf-8")).hexdigest() if self._source else ""
        ir = {
            "compiler": "opentales-script",
            "compiler_version": 2,
            "source": str(self._program.source_path.resolve()),
            "source_sha256": digest,
            "scene_map": [
                {"source_scene": scene.scene_id, "generated_scenes": [scene.scene_id]}
                for scene in self._program.scenes
            ],
            "cue_map": self._cue_map,
            "marker_map": [
                {
                    "scene": scene.id,
                    "id": marker.id,
                    "word_index": marker.word_index,
                    "offset_ms": marker.offset_ms,
                }
                for scene in plan.scenes
                for marker in scene.markers
            ],
            "region_map": [
                {
                    "scene": scene.id,
                    "id": region.id,
                    "kind": region.source.kind,
                    "from_marker": region.from_marker,
                    "to_marker": region.to_marker,
                    "from_offset_ms": region.from_offset_ms,
                    "to_offset_ms": region.to_offset_ms,
                    "fit": region.fit,
                }
                for scene in plan.scenes
                for region in scene.regions
            ],
            "plan": plan.model_dump(mode="json"),
        }
        return plan, ir

    def visit_program(self, node: Program) -> None:
        self._program = node
        for scene in node.scenes:
            scene.accept(self)

    def visit_narrator(self, node: NarratorDeclaration) -> None:
        pass

    def visit_actor(self, node: ActorDeclaration) -> None:
        pass

    def visit_preset(self, node: DeliveryPreset) -> None:
        pass

    def visit_asset(self, node: AssetDeclaration) -> None:
        pass

    def visit_instruction(self, node: Instruction) -> None:
        operation = node.operation
        if operation == "say":
            self._do_say(node)
        elif operation == "pause":
            self._do_pause(node)
        elif operation == "mark":
            self._do_mark(node)
        elif operation == "wait":
            self._do_wait(node)
        elif operation == "music_play":
            self._do_music_play(node)
        elif operation == "music_stop":
            self._do_music_stop(node)
        elif operation == "sfx_play":
            self._do_sfx_play(node)
        elif operation == "audio_play":
            self._do_audio_play(node)
        elif operation in {"region", "clip"}:
            self._do_region(node)
        elif operation == "transition":
            self._do_transition(node)
        else:
            raise ScriptCompileError(f"unsupported operation {operation!r}", node.span)

    def visit_scene(self, node: SceneDeclaration) -> None:
        assert self._program is not None
        self._scene_node = node

        self._beats = []
        self._pauses = []
        self._sfx = []
        self._archives = []
        self._markers = []
        self._regions = []
        self._transitions = []
        self._cue_ir = []

        self._pre_silence = 0
        self._lead_in = 0
        self._gap_after = 0
        self._pending_pause_before = 0
        self._elapsed_before_voice = 0
        self._spoken_text = ""
        self._music_asset = None
        self._music_play = None
        self._music_stop = None
        self._music_active = False
        self._voice_started = False
        self._voice_finished = False
        self._post_narration_music = 0

        try:
            narrator_name = next(iter(self._program.narrators))
            says = [item for item in node.instructions if item.operation == "say"]
            if not says:
                raise ScriptCompileError(
                    "scene must contain at least one say instruction", node.span
                )
            for item in says:
                if item.target != narrator_name and item.target not in self._program.actors:
                    raise ScriptCompileError(
                        f"unknown narrator or actor {item.target!r}", item.span
                    )

            narration = " ".join((item.text or "").strip() for item in says)
            if not narration:
                raise ScriptCompileError("say text cannot be empty", node.span)

            for instruction in node.instructions:
                instruction.accept(self)

            if self._pending_pause_before:
                raise ScriptCompileError("pause must be followed by narration", node.span)
            if self._music_play is not None and self._music_stop is None:
                raise ScriptCompileError(
                    "music play requires an explicit matching music stop", self._music_play.span
                )

            first_delivery = _delivery(says[0], self._program)
            if any(_delivery(item, self._program).style != first_delivery.style for item in says):
                raise ScriptCompileError(
                    "style is scene-wide in the current renderer; split the scene to change it",
                    node.span,
                )
            if any(
                _delivery(item, self._program).gain_db != first_delivery.gain_db for item in says
            ):
                raise ScriptCompileError(
                    "voice gain is scene-wide; split the scene to change it", node.span
                )

            bgm = None
            if self._music_asset and self._music_play and self._music_stop:
                properties = self._music_asset.properties
                path = _resolved_path(self._music_asset, self._program.source_path.parent.resolve())
                stop_before = _identity_index(
                    node.instructions, self._music_stop
                ) < _identity_index(node.instructions, says[0])
                bgm = BgmCue(
                    prompt=str(properties["prompt"]),
                    negative_prompt=str(properties["negative"]),
                    intensity=_number(properties["intensity"], self._music_asset.span, "intensity"),
                    gain_db=_db(self._music_play.properties["gain"], self._music_play.span),
                    continuity_group=self._music_asset.name,
                    bpm=_integer(properties["bpm"], self._music_asset.span, "bpm"),
                    key=str(properties["key"]),
                    brightness=_number(
                        properties["brightness"], self._music_asset.span, "brightness"
                    ),
                    width=_number(properties["width"], self._music_asset.span, "width"),
                    stop_before_narration=stop_before,
                    fade_in_ms=_duration(
                        self._music_play.properties["fade_in"], self._music_play.span
                    ),
                    fade_out_ms=_duration(
                        self._music_stop.properties["fade_out"], self._music_stop.span
                    ),
                    duck_reduction_db=_db(
                        self._music_play.properties["duck"], self._music_play.span
                    ),
                    duck_attack_ms=_duration(
                        self._music_play.properties["duck_attack"], self._music_play.span
                    ),
                    duck_release_ms=_duration(
                        self._music_play.properties["duck_release"], self._music_play.span
                    ),
                    post_narration_ms=self._post_narration_music,
                    source_file=path,
                    source_sha256=(
                        _sha(properties["sha256"], self._music_asset.span)
                        if self._music_asset.mode == "file"
                        else None
                    ),
                    generation_seed=(
                        _integer(properties["seed"], self._music_asset.span, "seed")
                        if "seed" in properties
                        else None
                    ),
                )

            scene = Scene(
                id=node.scene_id,
                narration=narration,
                delivery=first_delivery,
                performance_beats=self._beats,
                pauses=self._pauses,
                sfx=self._sfx,
                archival_clips=self._archives,
                markers=self._markers,
                regions=self._regions,
                transitions=self._transitions,
                bgm=bgm,
                pre_silence_ms=self._pre_silence,
                music_lead_in_ms=self._lead_in,
                gap_after_ms=self._gap_after,
            )
        except ValidationError as error:
            raise ScriptCompileError(f"invalid scene: {error}", node.span) from error

        self._scenes.append(scene)
        self._cue_map.extend({"scene": scene.id, **cue} for cue in self._cue_ir)

    def _do_say(self, instruction: Instruction) -> None:
        assert self._program is not None
        assert self._scene_node is not None
        self._voice_started = True
        delivery = _delivery(instruction, self._program)
        emphasis_prop = str(instruction.properties.get("emphasis", ""))
        if instruction.preset and "emphasis" not in instruction.properties:
            emphasis_prop = str(
                self._program.presets[instruction.preset].properties.get("emphasis", "")
            )
        emphasis = [part.strip() for part in emphasis_prop.split("|")]
        emphasis = [part for part in emphasis if part]
        breath_prop = instruction.properties.get("breath")
        if instruction.preset and breath_prop is None:
            breath_prop = self._program.presets[instruction.preset].properties.get("breath", False)

        speaker_name = instruction.target
        voice_persona = None
        speaker_reference_audio = None
        speaker_reference_text = None
        speaker_reference_sha256 = None

        if speaker_name in self._program.narrators:
            voice_persona = str(self._program.narrators[speaker_name].properties.get("persona", ""))
        elif speaker_name in self._program.actors:
            actor = self._program.actors[speaker_name]
            voice_persona = str(actor.properties.get("persona", ""))
            if "reference" in actor.properties:
                source_dir = self._program.source_path.parent.resolve()
                speaker_reference_audio = _confined_path(
                    actor.properties["reference"], source_dir, actor.span, "actor reference"
                )
                speaker_reference_text = str(actor.properties["reference_text"])
                speaker_reference_sha256 = _sha(actor.properties["reference_sha256"], actor.span)

        self._beats.append(
            PerformanceBeat(
                text=(instruction.text or "").strip(),
                emotion=delivery.emotion,
                intensity=delivery.intensity,
                pace_wpm=delivery.pace_wpm,
                style=delivery.style,
                direction=delivery.direction,
                pause_before_ms=self._pending_pause_before,
                breath_before=_bool(breath_prop, instruction.span),
                emphasis_words=emphasis,
                speaker=speaker_name,
                voice_persona=voice_persona or None,
                speaker_reference_audio=speaker_reference_audio,
                speaker_reference_text=speaker_reference_text,
                speaker_reference_sha256=speaker_reference_sha256,
            )
        )
        self._pending_pause_before = 0
        self._spoken_text = f"{self._spoken_text} {(instruction.text or '').strip()}".strip()
        index = _identity_index(self._scene_node.instructions, instruction)
        self._voice_finished = not any(
            item.operation == "say" for item in self._scene_node.instructions[index + 1 :]
        )

    def _do_pause(self, instruction: Instruction) -> None:
        duration = _duration(instruction.properties["duration"], instruction.span)
        if not self._beats:
            self._pending_pause_before += duration
        else:
            self._beats[-1].pause_after_ms += duration

    def _do_mark(self, instruction: Instruction) -> None:
        _exact(
            instruction.properties,
            {"offset"} if instruction.properties else set(),
            instruction.span,
            "mark",
        )
        marker_id = instruction.target or ""
        if any(marker.id == marker_id for marker in self._markers):
            raise ScriptCompileError(f"duplicate marker {marker_id!r}", instruction.span)
        self._markers.append(
            TimelineMarker(
                id=marker_id,
                word_index=len(self._spoken_text.split()),
                offset_ms=(
                    _duration_value(instruction.properties["offset"], instruction.span)
                    if instruction.properties
                    else 0
                ),
            )
        )

    def _do_wait(self, instruction: Instruction) -> None:
        duration = _duration(instruction.properties["duration"], instruction.span)
        if self._voice_started and not self._voice_finished:
            raise ScriptCompileError(
                "use pause, not wait, between narration lines", instruction.span
            )
        if not self._voice_started:
            self._elapsed_before_voice += duration
            if self._music_active:
                self._lead_in += duration
            else:
                self._pre_silence += duration
        else:
            self._gap_after += duration
            if self._music_active:
                self._post_narration_music += duration

    def _do_music_play(self, instruction: Instruction) -> None:
        assert self._program is not None
        if self._music_play is not None:
            raise ScriptCompileError(
                "a scene can play one music asset; create a new scene to change it",
                instruction.span,
            )
        if self._voice_started:
            raise ScriptCompileError(
                "music must start before narration in its explicit scene", instruction.span
            )
        _exact(instruction.properties, MUSIC_PLAY_FIELDS, instruction.span, "music play")
        self._music_asset = _asset(
            self._program, "music", instruction.target or "", instruction.span
        )
        self._music_play = instruction
        self._music_active = True

    def _do_music_stop(self, instruction: Instruction) -> None:
        if not self._music_active or self._music_play is None:
            raise ScriptCompileError("music stop has no matching music play", instruction.span)
        if instruction.target != self._music_play.target:
            raise ScriptCompileError(
                "music stop target does not match music play", instruction.span
            )
        _exact(instruction.properties, MUSIC_STOP_FIELDS, instruction.span, "music stop")
        self._music_stop = instruction
        self._music_active = False

    def _do_sfx_play(self, instruction: Instruction) -> None:
        assert self._program is not None
        declaration = _asset(self._program, "sfx", instruction.target or "", instruction.span)
        from ..semantic import SFX_PLAY_OPTIONAL_FIELDS

        _closed(
            instruction.properties,
            SFX_PLAY_FIELDS,
            SFX_PLAY_OPTIONAL_FIELDS,
            instruction.span,
            "sfx play",
        )
        if instruction.properties.get("mode", "overlay") != "overlay":
            raise ScriptCompileError(
                "SFX mode must be overlay; use an explicit pause to leave space", instruction.span
            )
        lfo_fields = {"lfo_freq", "lfo_depth"}.intersection(instruction.properties)
        if lfo_fields and lfo_fields != {"lfo_freq", "lfo_depth"}:
            raise ScriptCompileError(
                "SFX LFO requires lfo_freq and lfo_depth together", instruction.span
            )
        if "lfo_type" in instruction.properties and not lfo_fields:
            raise ScriptCompileError(
                "SFX lfo_type requires lfo_freq and lfo_depth", instruction.span
            )
        automated = {"pan_to", "gain_to"}.intersection(instruction.properties)
        if "automation_duration" in instruction.properties and not automated:
            raise ScriptCompileError(
                "SFX automation_duration requires pan_to or gain_to", instruction.span
            )
        requested_placement = str(instruction.properties["placement"])
        if requested_placement not in {"under", "after"}:
            raise ScriptCompileError("SFX placement must be under or after", instruction.span)
        instance = instruction.instance or ""
        if any(item.id == instance for item in self._sfx):
            raise ScriptCompileError(f"duplicate SFX instance {instance!r}", instruction.span)
        if requested_placement == "under":
            anchor = TextAnchor(
                text=str(instruction.properties["anchor"]),
                occurrence=_integer(
                    instruction.properties["occurrence"], instruction.span, "occurrence"
                ),
                offset_ms=_duration_value(instruction.properties["offset"], instruction.span),
            )
            placement = "under"
            scene_offset = self._elapsed_before_voice if not self._spoken_text else None
        elif requested_placement == "after":
            anchor = TextAnchor(
                text=str(instruction.properties["anchor"]),
                occurrence=_integer(
                    instruction.properties["occurrence"], instruction.span, "occurrence"
                ),
                offset_ms=_duration_value(instruction.properties["offset"], instruction.span),
            )
            placement = "after_anchor"
            scene_offset = None
        else:
            raise ScriptCompileError("SFX placement must be under or after", instruction.span)
        properties = declaration.properties
        path = _resolved_path(declaration, self._program.source_path.parent.resolve())
        cue = SfxCue(
            id=instance,
            prompt=str(properties["prompt"]),
            negative_prompt=str(properties["negative"]),
            anchor=anchor,
            duration_s=_duration(properties["duration"], declaration.span) / 1000,
            gain_db=_db(instruction.properties["gain"], instruction.span),
            pan=_number(instruction.properties["pan"], instruction.span, "pan"),
            pan_to=_number(instruction.properties["pan_to"], instruction.span, "pan_to")
            if "pan_to" in instruction.properties
            else None,
            lfo_freq=_number(instruction.properties["lfo_freq"], instruction.span, "lfo_freq")
            if "lfo_freq" in instruction.properties
            else None,
            lfo_depth=_number(instruction.properties["lfo_depth"], instruction.span, "lfo_depth")
            if "lfo_depth" in instruction.properties
            else None,
            lfo_type=str(instruction.properties.get("lfo_type", "sine")),
            effect=str(instruction.properties["effect"])
            if "effect" in instruction.properties
            else None,
            automation_duration_s=_duration(
                instruction.properties["automation_duration"], instruction.span
            )
            / 1000
            if "automation_duration" in instruction.properties
            else None,
            gain_to_db=_db(instruction.properties["gain_to"], instruction.span)
            if "gain_to" in instruction.properties
            else None,
            reverb=_number(instruction.properties["reverb"], instruction.span, "reverb")
            if "reverb" in instruction.properties
            else None,
            perspective=str(instruction.properties["perspective"]),
            role=str(instruction.properties["role"]),
            width=_number(instruction.properties["width"], instruction.span, "width"),
            placement=placement,
            source_file=path,
            source_sha256=(
                _sha(properties["sha256"], declaration.span) if declaration.mode == "file" else None
            ),
            generation_seed=(
                _integer(properties["seed"], declaration.span, "seed")
                if "seed" in properties
                else None
            ),
            scene_offset_ms=(
                scene_offset + _duration_value(instruction.properties["offset"], instruction.span)
                if scene_offset is not None
                else None
            ),
        )
        self._sfx.append(cue)
        self._cue_ir.append({"kind": "sfx", "id": instance, "line": instruction.span.line})

    def _do_audio_play(self, instruction: Instruction) -> None:
        assert self._program is not None
        declaration = _asset(self._program, "audio", instruction.target or "", instruction.span)
        _closed(
            instruction.properties,
            AUDIO_PLAY_FIELDS,
            AUDIO_PLAY_OPTIONAL_FIELDS,
            instruction.span,
            "audio play",
        )
        if not self._spoken_text:
            raise ScriptCompileError(
                "external audio must follow an explicit narration line", instruction.span
            )
        properties = declaration.properties
        local_file = _resolved_path(declaration, self._program.source_path.parent.resolve())
        if local_file is None:
            raise ScriptCompileError("external audio requires a file path", declaration.span)
        clip = ArchivalClip(
            id=instruction.instance or instruction.target or "",
            speaker=str(properties["speaker"]),
            source_kind=str(properties["kind"]),
            source_url=str(properties["source_url"]),
            source_title=str(properties["title"]),
            license_or_public_basis=str(properties["license"]),
            verification_notes=str(properties["verification"]),
            transcript=str(properties["transcript"]),
            local_file=local_file,
            sha256=_sha(properties["sha256"], declaration.span),
            anchor=TextAnchor(
                text=str(instruction.properties["anchor"]),
                occurrence=_integer(
                    instruction.properties["occurrence"], instruction.span, "occurrence"
                ),
                offset_ms=_duration_value(instruction.properties["offset"], instruction.span),
            ),
            pre_roll_ms=_duration(instruction.properties["pre"], instruction.span),
            post_roll_ms=_duration(instruction.properties["post"], instruction.span),
            gain_db=_db(instruction.properties["gain"], instruction.span),
            placement=str(instruction.properties["mode"]),
            effect=str(instruction.properties["effect"])
            if "effect" in instruction.properties
            else None,
            reverb=_number(instruction.properties["reverb"], instruction.span, "reverb")
            if "reverb" in instruction.properties
            else 0.0,
        )
        self._archives.append(clip)
        self._cue_ir.append({"kind": "audio", "id": clip.id, "line": instruction.span.line})

    def _do_region(self, instruction: Instruction) -> None:
        assert self._program is not None
        _closed(
            instruction.properties,
            REGION_FIELDS,
            REGION_OPTIONAL_FIELDS,
            instruction.span,
            instruction.operation,
        )
        declaration = _asset(
            self._program,
            str(instruction.properties["asset_kind"]),
            instruction.target or "",
            instruction.span,
        )
        asset_properties = declaration.properties
        region_source = RegionSource(
            kind=declaration.kind,
            mode=declaration.mode,
            prompt=str(asset_properties["prompt"]),
            negative_prompt=str(asset_properties["negative"]),
            source_file=_resolved_path(declaration, self._program.source_path.parent.resolve()),
            source_sha256=(
                _sha(asset_properties["sha256"], declaration.span)
                if declaration.mode == "file"
                else None
            ),
            generation_seed=(
                _integer(asset_properties["seed"], declaration.span, "seed")
                if "seed" in asset_properties
                else None
            ),
            generation_duration_s=(
                _duration(asset_properties["duration"], declaration.span) / 1000
                if declaration.kind == "sfx"
                else None
            ),
            intensity=(
                _number(asset_properties["intensity"], declaration.span, "intensity")
                if declaration.kind == "music"
                else None
            ),
            bpm=(
                _integer(asset_properties["bpm"], declaration.span, "bpm")
                if declaration.kind == "music"
                else None
            ),
            key=(str(asset_properties["key"]) if declaration.kind == "music" else None),
            brightness=(
                _number(asset_properties["brightness"], declaration.span, "brightness")
                if declaration.kind == "music"
                else 0.5
            ),
            perspective=(
                str(asset_properties.get("perspective", "medium"))
                if declaration.kind == "sfx"
                else "medium"
            ),
        )
        lfo_fields = {"lfo_freq", "lfo_depth"}.intersection(instruction.properties)
        if lfo_fields and lfo_fields != {"lfo_freq", "lfo_depth"}:
            raise ScriptCompileError(
                f"{instruction.operation} LFO requires lfo_freq and lfo_depth together",
                instruction.span,
            )
        if "lfo_type" in instruction.properties and not lfo_fields:
            raise ScriptCompileError(
                f"{instruction.operation} lfo_type requires lfo_freq and lfo_depth",
                instruction.span,
            )
        automated = {"pan_to", "gain_to"}.intersection(instruction.properties)
        if "automation_duration" in instruction.properties and not automated:
            raise ScriptCompileError(
                f"{instruction.operation} automation_duration requires pan_to or gain_to",
                instruction.span,
            )
        duck = str(instruction.properties["duck"])
        if duck == "off":
            if "duck_attack" in instruction.properties or "duck_release" in instruction.properties:
                raise ScriptCompileError(
                    f"{instruction.operation} with duck off cannot set duck_attack or duck_release",
                    instruction.span,
                )
            duck_reduction = duck_attack = duck_release = None
        else:
            if (
                "duck_attack" not in instruction.properties
                or "duck_release" not in instruction.properties
            ):
                raise ScriptCompileError(
                    f"{instruction.operation} with duck enabled requires duck_attack and duck_release",
                    instruction.span,
                )
            duck_reduction = _db(duck, instruction.span)
            duck_attack = _duration(instruction.properties["duck_attack"], instruction.span)
            duck_release = _duration(instruction.properties["duck_release"], instruction.span)
        self._regions.append(
            AudioRegion(
                id=instruction.instance or "",
                source=region_source,
                from_marker=str(instruction.properties["from_marker"]),
                to_marker=str(instruction.properties["to_marker"]),
                from_offset_ms=(
                    _duration_value(instruction.properties["from_offset"], instruction.span)
                    if "from_offset" in instruction.properties
                    else 0
                ),
                to_offset_ms=(
                    _duration_value(instruction.properties["to_offset"], instruction.span)
                    if "to_offset" in instruction.properties
                    else 0
                ),
                fit=str(instruction.properties["fit"]),
                gain_db=_db(instruction.properties["gain"], instruction.span),
                fade_in_ms=_duration(instruction.properties["fade_in"], instruction.span),
                fade_out_ms=_duration(instruction.properties["fade_out"], instruction.span),
                fade_curve=str(instruction.properties["curve"]),
                pan=_number(instruction.properties["pan"], instruction.span, "pan"),
                width=_number(instruction.properties["width"], instruction.span, "width"),
                role=str(instruction.properties["role"]),
                duck_reduction_db=duck_reduction,
                duck_attack_ms=duck_attack,
                duck_release_ms=duck_release,
                lfo_freq=(
                    _number(instruction.properties["lfo_freq"], instruction.span, "lfo_freq")
                    if "lfo_freq" in instruction.properties
                    else None
                ),
                lfo_depth=(
                    _number(instruction.properties["lfo_depth"], instruction.span, "lfo_depth")
                    if "lfo_depth" in instruction.properties
                    else None
                ),
                lfo_type=str(instruction.properties.get("lfo_type", "sine")),
                effect=(
                    str(instruction.properties["effect"])
                    if "effect" in instruction.properties
                    else None
                ),
                reverb=(
                    _number(instruction.properties["reverb"], instruction.span, "reverb")
                    if "reverb" in instruction.properties
                    else 0.0
                ),
                pan_to=(
                    _number(instruction.properties["pan_to"], instruction.span, "pan_to")
                    if "pan_to" in instruction.properties
                    else None
                ),
                gain_to_db=(
                    _db(instruction.properties["gain_to"], instruction.span)
                    if "gain_to" in instruction.properties
                    else None
                ),
                automation_duration_ms=(
                    _duration(instruction.properties["automation_duration"], instruction.span)
                    if "automation_duration" in instruction.properties
                    else None
                ),
            )
        )

    def _do_transition(self, instruction: Instruction) -> None:
        _exact(
            instruction.properties,
            TRANSITION_FIELDS,
            instruction.span,
            "transition",
        )
        self._transitions.append(
            RegionTransition(
                from_region=str(instruction.properties["from_region"]),
                to_region=str(instruction.properties["to_region"]),
                at_marker=str(instruction.properties["at"]),
                duration_ms=_duration(instruction.properties["duration"], instruction.span),
                curve=str(instruction.properties["curve"]),
            )
        )
