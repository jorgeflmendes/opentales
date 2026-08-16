from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from opentales.dsl import compile_script
from opentales.script.parser import ParseError, parse_program


def test_screenplay_syntax_compiles_with_scene_defaults(tmp_path: Path) -> None:
    source = """---
title: Orbital Perspective
language: en-US
synopsis: A clear explanation of an orbit.
narrator: A warm, precise science narrator.
music:
  orbital: Gentle ambient documentary music.
sounds:
  night-air: Quiet night air with a distant city bed.
---
// This comment is ignored by the screenplay parser.
# Opening
[region night-air: use=sfx:night-air, very low, fade in 1s]
[music orbital: low, fade in 1s, duck narration]
NARRATOR (wonder, measured)
A satellite is always falling toward Earth.

[pause 900ms]
It simply keeps missing the ground.

[stop music orbital: fade out 1s]
"""

    result = compile_script(source, source_path=tmp_path / "orbit.ot")

    scene = result.plan.scenes[0]
    assert scene.id == "opening"
    assert [marker.id for marker in scene.markers] == ["scene-opening-start", "scene-opening-end"]
    assert scene.regions[0].from_marker == "scene-opening-start"
    assert scene.regions[0].to_marker == "scene-opening-end"


def test_screenplay_parser_lowers_every_instruction_kind(tmp_path: Path) -> None:
    clip = tmp_path / "public-call.wav"
    clip.write_bytes(b"verified public record")
    digest = hashlib.sha256(clip.read_bytes()).hexdigest()
    source = f"""---
title: Complete Cue Surface
language: en-US
synopsis: Every screenplay cue lowers to the compiler AST.
narrator: A restrained documentary narrator.
actors:
  witness: A guarded witness.
presets:
  careful:
    emotion: neutral
    intensity: 0.4
    pace: 96
    style: restrained documentary
    direction: Deliver each fact precisely.
    gain: 0dB
    breath: false
    emphasis: ""
music:
  theme: A sparse investigative piano motif.
sounds:
  room: Quiet archival room tone.
sources:
  call:
    file: public-call.wav
    sha256: {digest}
    speaker: Public caller
    kind: emergency_call
    source_url: https://example.test/call
    title: Verified public call
    license: Public record for reporting.
    verification: Checked against the public transcript.
    transcript: A verified public call.
---
macro prelude:
  [wait 1s]
  [music theme: low]

# Opening
[use prelude]
[mark pivot: offset=0ms]
[region room: use=sfx:room, from scene-opening-start to pivot]
[region explicit-region: use=music:theme, from_marker=pivot, to_marker=scene-opening-end]
[region room-tone: use=sfx:room, from_marker=pivot, to_marker=scene-opening-end]
NARRATOR (@careful)
The documented account begins here.

[sound room: as impact]
[audio call: as excerpt]
[repeat 2 pause 100ms]
WITNESS (fear, slow)
I remember the silence.

[stop music theme]
[transition explicit-region to room-tone: at=pivot, duration=1s, curve=equal_power]
"""

    program = parse_program(source, tmp_path / "complete.ot")
    operations = [item.operation for item in program.scenes[0].instructions]

    assert operations == [
        "mark",
        "wait",
        "music_play",
        "mark",
        "region",
        "region",
        "region",
        "say",
        "sfx_play",
        "audio_play",
        "pause",
        "pause",
        "say",
        "music_stop",
        "transition",
        "mark",
    ]
    assert program.scenes[0].instructions[7].target == "narrator"
    assert program.scenes[0].instructions[12].target == "witness"


@pytest.mark.parametrize(
    "front_matter, message",
    [
        ("unexpected: value", "unknown field"),
        ("opentales: 1", "must be version 2"),
        ("title: First\ntitle: Second", "duplicate front-matter key"),
    ],
)
def test_screenplay_front_matter_is_closed_and_duplicate_safe(
    front_matter: str, message: str, tmp_path: Path
) -> None:
    source = f"""---
{front_matter}
title: A valid title
language: en-US
synopsis: A valid synopsis.
narrator: A valid narrator.
---
# Opening
NARRATOR
The first line.
"""

    with pytest.raises(ParseError, match=message):
        parse_program(source, tmp_path / "invalid.ot")


def test_brace_syntax_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="must start with '---'"):
        parse_program('production { title "Old syntax" }', tmp_path / "old.ot")
