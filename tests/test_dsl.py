import hashlib
from pathlib import Path

import pytest

from opentales.dsl import ScriptCompileError, compile_script
from opentales.models import SceneTiming, WordTiming
from opentales.region_timeline import resolve_region_layout
from opentales.script.parser import parse_program
from opentales.script.targets.xml_target import XMLWriter


def _source(asset: Path) -> str:
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    return f'''
podcast {{
  title "Test production"
  language "en-US"
  synopsis "Compiler test"
  narrator narrator {{
    persona "A restrained factual documentary narrator."
  }}
  music theme file "{asset.as_posix()}" {{
    sha256 "{digest}"
    prompt "Dry three-note investigative piano identity."
    negative "vocals, speech, distortion"
    intensity 0.2
    bpm 68
    key "D minor"
    brightness 0.3
    width 1.2
  }}
  sfx page file "{asset.as_posix()}" {{
    sha256 "{digest}"
    prompt "One paper page turns on a desk."
    negative "speech, music"
    duration 2s
  }}
  audio public-call file "{asset.as_posix()}" {{
    sha256 "{digest}"
    speaker "Public caller"
    kind emergency_call
    source_url "https://example.com/call"
    title "Public emergency call"
    license "Public record used for documentary reporting."
    verification "Matched against the authority transcript."
    transcript "This is a verified public call."
  }}
}}
timeline {{
  scene opening "Opening" {{
    music play theme {{
      gain -26dB
      fade_in 700ms
      duck -8dB
      duck_attack 180ms
      duck_release 650ms
    }}
    wait 30s
    music stop theme {{
      fade_out 1200ms
    }}
    say narrator {{
      emotion neutral
      intensity 0.1
      pace 108
      style documentary
      direction "Read calmly and precisely."
      gain 0dB
      breath false
      emphasis ""
    }} """
    The file was still open.
    """
    pause 900ms
    sfx play page as page-turn {{
      gain -20dB
      pan 0
      role hero
      width 1
      perspective close
      placement after
      anchor "file was still open."
      occurrence 1
      offset 0ms
    }}
    audio play public-call {{
      gain -23dB
      pre 250ms
      post 500ms
      mode blocking
      anchor "file was still open."
      occurrence 1
      offset 0ms
    }}
    wait 1s
  }}
}}
'''


def test_compiler_emits_explicit_timeline(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")

    result = compile_script(_source(asset), source_path=tmp_path / "show.ot")
    scene = result.plan.scenes[0]

    assert [item.id for item in result.plan.scenes] == ["opening"]
    assert scene.music_lead_in_ms == 30_000
    assert scene.bgm is not None
    assert scene.bgm.stop_before_narration is True
    assert scene.performance_beats[0].pause_after_ms == 900
    assert scene.sfx[0].id == "page-turn"
    assert scene.archival_clips[0].id == "public-call"
    assert scene.gap_after_ms == 1000
    assert len(result.ir["cue_map"]) == 2


def test_production_root_is_canonical_and_podcast_remains_compatible(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    legacy_source = _source(asset)
    production_source = legacy_source.replace("podcast {", "production {", 1)

    legacy = compile_script(legacy_source, source_path=tmp_path / "legacy.ot")
    production = compile_script(production_source, source_path=tmp_path / "production.ot")

    assert production.plan == legacy.plan


def test_say_text_can_be_nested_inside_the_instruction(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    legacy_source = _source(asset)
    nested_source = legacy_source.replace(
        '      emphasis ""\n    } """\n    The file was still open.\n    """',
        '      emphasis ""\n      text """\n      The file was still open.\n      """\n    }',
        1,
    )

    legacy = compile_script(legacy_source, source_path=tmp_path / "legacy.ot")
    nested = compile_script(nested_source, source_path=tmp_path / "nested.ot")

    assert nested.plan == legacy.plan


def test_say_rejects_text_inside_and_after_the_block(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    source = _source(asset).replace(
        '      emphasis ""\n    }',
        '      emphasis ""\n      text "Inside the block."\n    }',
        1,
    )

    with pytest.raises(ScriptCompileError, match="inside the block or after it, not both"):
        compile_script(source, source_path=tmp_path / "ambiguous.ot")


def test_compiler_emits_reproducible_narrator_voice_seed(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    source = _source(asset).replace(
        '    persona "A restrained factual documentary narrator."',
        '    persona "A restrained factual documentary narrator."\n'
        "    voice_seed 4815162342\n"
        "    voice_pitch_hz 105",
        1,
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")

    assert result.plan.narrator_voice_seed == 4815162342
    assert result.plan.narrator_voice_pitch_hz == 105


def test_compiler_emits_portable_production_seed(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    source = _source(asset).replace(
        '  synopsis "Compiler test"',
        '  synopsis "Compiler test"\n  seed 20260802',
        1,
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")

    assert result.plan.generation_seed == 20260802
    assert result.plan.schema_version == "1.9"


def test_compiler_verifies_narrator_reference(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    source = _source(asset).replace(
        '    persona "A restrained factual documentary narrator."',
        '    persona "A restrained factual documentary narrator."\n'
        f'    reference "{asset.as_posix()}"\n'
        '    reference_text "A verified reference sentence."\n'
        f'    reference_sha256 "{digest}"',
        1,
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")

    assert result.plan.narrator_reference_audio == asset.resolve()
    assert result.plan.narrator_reference_text == "A verified reference sentence."
    assert result.plan.narrator_reference_sha256 == digest


def test_compiler_rejects_negative_narrator_voice_seed(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    source = _source(asset).replace(
        '    persona "A restrained factual documentary narrator."',
        '    persona "A restrained factual documentary narrator."\n    voice_seed -1',
        1,
    )

    with pytest.raises(ScriptCompileError, match="voice_seed"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_compiler_rejects_out_of_range_voice_pitch(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    source = _source(asset).replace(
        '    persona "A restrained factual documentary narrator."',
        '    persona "A restrained factual documentary narrator."\n    voice_pitch_hz 40',
        1,
    )

    with pytest.raises(ScriptCompileError, match="voice_pitch_hz"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_compiler_rejects_omitted_instruction_field(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = _source(asset).replace("      placement after\n", "")

    with pytest.raises(ScriptCompileError, match=r"sfx play is missing: placement"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_audio_play_rejects_properties_the_renderer_does_not_use(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = _source(asset).replace(
        "      offset 0ms\n    }\n    wait 1s",
        "      offset 0ms\n      pan_to 1\n    }\n    wait 1s",
        1,
    )

    with pytest.raises(ScriptCompileError, match="audio play has unknown fields: pan_to"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_compiler_supports_presets(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = (
        _source(asset)
        .replace(
            '    persona "A restrained factual documentary narrator."\n  }',
            """    persona "A restrained factual documentary narrator."
  }
  preset cold-reading {
    emotion neutral
    intensity 0.1
    pace 108
    style documentary
    direction "Read calmly and precisely."
    gain 0dB
    breath false
    emphasis ""
  }""",
            1,
        )
        .replace(
            '    say narrator {\n      emotion neutral\n      intensity 0.1\n      pace 108\n      style documentary\n      direction "Read calmly and precisely."\n      gain 0dB\n      breath false\n      emphasis ""\n    }',
            "    say narrator using cold-reading",
            1,
        )
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")
    scene = result.plan.scenes[0]

    assert scene.delivery.emotion == "neutral"
    assert scene.delivery.pace_wpm == 108
    assert scene.delivery.style == "documentary"


def test_compiler_supports_actors(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = (
        _source(asset)
        .replace(
            '  narrator narrator {\n    persona "A restrained factual documentary narrator."\n  }',
            """  narrator narrator {
    persona "A restrained factual documentary narrator."
  }
  actor interview {
    persona "A scared young woman."
  }""",
            1,
        )
        .replace(
            '    say narrator {\n      emotion neutral\n      intensity 0.1\n      pace 108\n      style documentary\n      direction "Read calmly and precisely."\n      gain 0dB\n      breath false\n      emphasis ""\n    }',
            """    say interview {
      emotion fear
      intensity 0.8
      pace 120
      style dialogue
      direction "Speak quickly."
      gain 0dB
      breath false
      emphasis ""
    }""",
            1,
        )
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")
    scene = result.plan.scenes[0]

    assert scene.performance_beats[0].speaker == "interview"


def test_compiler_supports_repeat_loops(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = _source(asset).replace(
        "    pause 900ms",
        """    repeat 3 {
      pause 1s
    }""",
        1,
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")
    scene = result.plan.scenes[0]

    # The unrolled loops result in 3 sequential pauses
    # combined into the pause_after_ms of the preceding beat.
    assert scene.performance_beats[0].pause_after_ms == 3000


@pytest.mark.parametrize("count", ["0", "-1", "101", "many"])
def test_repeat_rejects_invalid_or_excessive_counts(tmp_path: Path, count: str):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = _source(asset).replace(
        "    pause 900ms",
        f"    repeat {count} {{\n      pause 1s\n    }}",
        1,
    )

    with pytest.raises(ScriptCompileError, match="repeat count"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_compiler_supports_macros(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = (
        _source(asset)
        .replace(
            "  sfx page file",
            """  macro scene_intro {
    sfx play page as intro-sfx {
      gain -26dB
      pan 0
      role hero
      width 1
      perspective close
      mode overlay
      placement under
      anchor "file was still open."
      occurrence 1
      offset 0ms
    }
    wait 3s
  }
  sfx page file""",
            1,
        )
        .replace(
            "    pause 900ms",
            "    insert scene_intro\n    pause 900ms",
            1,
        )
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")
    scene = result.plan.scenes[0]

    assert len(scene.sfx) == 2
    assert scene.sfx[0].id == "intro-sfx"
    assert scene.sfx[0].gain_db == -26.0


def test_parser_rejects_duplicate_macros(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    macro = "  macro beat {\n    pause 100ms\n  }\n"
    source = _source(asset).replace(
        "  narrator narrator {", macro + macro + "  narrator narrator {"
    )

    with pytest.raises(ScriptCompileError, match="duplicate macro 'beat'"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_compiler_supports_underscore_and_ambience_sugar(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = (
        _source(asset)
        .replace(
            "    say narrator {",
            "    mark evidence-start\n    say narrator {",
            1,
        )
        .replace(
            "    pause 900ms",
            """    mark evidence-end
    underscore theme from evidence-start to evidence-end {
      fit stretch
      gain -28dB
      fade_in 500ms
      fade_out 800ms
      curve equal_power
      pan 0
      width 1.2
      role ambience
      duck -8dB
      duck_attack 180ms
      duck_release 650ms
    }
    ambience page from evidence-start to evidence-end {
      fit loop
      gain -20dB
      fade_in 0ms
      fade_out 0ms
      curve linear
      pan 0
      width 1
      role ambience
      duck off
    }
    pause 900ms""",
            1,
        )
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")
    scene = result.plan.scenes[0]

    assert len(scene.regions) == 2
    assert scene.regions[0].id == "underscore-theme-evidence-start"
    assert scene.regions[0].source.kind == "music"
    assert scene.regions[0].from_marker == "evidence-start"

    assert scene.regions[1].id == "ambience-page-evidence-start"
    assert scene.regions[1].source.kind == "sfx"
    assert scene.regions[1].fit == "loop"


def test_compiler_emits_json_format_on_error(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = _source(asset).replace("      placement after\n", "")

    try:
        compile_script(source, source_path=tmp_path / "show.ot")
    except ScriptCompileError as error:
        assert error.line is not None
        assert error.column is not None
        assert "sfx play is missing: placement" in str(error)


def test_compiler_handles_lexer_errors(tmp_path: Path):
    source = 'podcast { title "unterminated '

    try:
        compile_script(source, source_path=tmp_path / "show.ot")
    except ScriptCompileError as error:
        assert "unterminated string" in str(error)
        assert error.line is not None
        assert error.column is not None


def test_compiler_rejects_implicit_hash(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = _source(asset).replace(hashlib.sha256(b"fixture").hexdigest(), "auto")

    with pytest.raises(ScriptCompileError, match="sha256 must be an explicit"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_markers_and_regions_are_compiled_from_narrative_boundaries(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = _source(asset)
    source = source.replace(
        "    say narrator {",
        "    mark evidence-start\n    say narrator {",
        1,
    )
    source = source.replace(
        "    pause 900ms",
        """    mark evidence-end
    region evidence-bed use music theme from evidence-start to evidence-end {
      fit loop
      gain -28dB
      fade_in 500ms
      fade_out 800ms
      curve equal_power
      pan 0
      width 1.2
      role ambience
      duck -8dB
      duck_attack 180ms
      duck_release 650ms
      lfo_freq 2.5
      lfo_depth 0.8
      lfo_type triangle
      effect muffled
      reverb 0.4
      pan_to 0.5
      gain_to -24dB
      automation_duration 1s
    }
    pause 900ms""",
        1,
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")
    scene = result.plan.scenes[0]

    assert [(item.id, item.word_index) for item in scene.markers] == [
        ("evidence-start", 0),
        ("evidence-end", 5),
    ]
    assert scene.regions[0].id == "evidence-bed"
    assert scene.regions[0].source.kind == "music"
    assert scene.regions[0].fade_curve == "equal_power"
    assert scene.regions[0].lfo_type == "triangle"
    assert scene.regions[0].effect == "muffled"
    assert scene.regions[0].reverb == 0.4
    assert scene.regions[0].pan_to == 0.5
    assert scene.regions[0].gain_to_db == -24
    assert scene.regions[0].automation_duration_ms == 1000

    timing = SceneTiming(
        scene_id="opening",
        start_s=10,
        end_s=12,
        voice_file=asset,
        words=[
            WordTiming(word=word, start_s=index * 0.5, end_s=index * 0.5 + 0.4)
            for index, word in enumerate("The file was still open".split())
        ],
    )
    layout = resolve_region_layout(result.plan, [timing])
    assert layout.windows[0].start_s == pytest.approx(10)
    assert layout.windows[0].end_s == pytest.approx(12.4)


def test_region_rejects_reversed_marker_range(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = (
        _source(asset)
        .replace(
            "    say narrator {",
            "    mark later\n    say narrator {",
            1,
        )
        .replace(
            "    pause 900ms",
            """    mark earlier
    region invalid use music theme from earlier to later {
      fit loop
      gain -28dB
      fade_in 0ms
      fade_out 0ms
      curve linear
      pan 0
      width 1
      role ambience
      duck off
    }
    pause 900ms""",
            1,
        )
    )

    with pytest.raises(ScriptCompileError, match="positive marker range"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_transition_requires_contiguous_regions(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = (
        _source(asset)
        .replace(
            "    say narrator {",
            "    mark start\n    say narrator {",
            1,
        )
        .replace(
            "    pause 900ms",
            """    mark pivot
    say narrator {
      emotion neutral
      intensity 0.1
      pace 108
      style documentary
      direction "Read calmly and precisely."
      gain 0dB
      breath false
      emphasis ""
    } \"\"\"
    The answer remained on the page.
    \"\"\"
    mark end
    region first-bed use music theme from start to pivot {
      fit loop
      gain -28dB
      fade_in 0ms
      fade_out 0ms
      curve linear
      pan 0
      width 1
      role ambience
      duck off
    }
    region second-bed use music theme from pivot to end {
      fit loop
      gain -28dB
      fade_in 0ms
      fade_out 0ms
      curve linear
      pan 0
      width 1
      role ambience
      duck off
    }
    transition first-bed to second-bed {
      at pivot
      duration 500ms
      curve equal_power
    }
    pause 900ms""",
            1,
        )
    )

    scene = compile_script(source, source_path=tmp_path / "show.ot").plan.scenes[0]

    assert scene.transitions[0].at_marker == "pivot"
    assert scene.transitions[0].curve == "equal_power"


def test_clip_syntax_supports_sfx_under_dialogue_with_offsets(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = (
        _source(asset)
        .replace(
            "    say narrator {",
            "    mark phrase-start\n    say narrator {",
            1,
        )
        .replace(
            "    pause 900ms",
            """    mark phrase-end
    clip sfx page as paper-under-dialogue from phrase-start to phrase-end {
      from_offset 200ms
      to_offset -300ms
      fit stretch
      gain -24dB
      fade_in 40ms
      fade_out 120ms
      curve s_curve
      pan -0.1
      width 1.1
      role support
      duck off
    }
    pause 900ms""",
            1,
        )
    )

    result = compile_script(source, source_path=tmp_path / "show.ot")
    region = result.plan.scenes[0].regions[0]

    assert region.id == "paper-under-dialogue"
    assert region.source.kind == "sfx"
    assert region.from_offset_ms == 200
    assert region.to_offset_ms == -300
    assert region.duck_reduction_db is None

    timing = SceneTiming(
        scene_id="opening",
        start_s=10,
        end_s=12,
        voice_file=asset,
        words=[
            WordTiming(word=word, start_s=index * 0.5, end_s=index * 0.5 + 0.4)
            for index, word in enumerate("The file was still open".split())
        ],
    )
    layout = resolve_region_layout(result.plan, [timing])

    assert layout.windows[0].start_s == pytest.approx(10.2)
    assert layout.windows[0].end_s == pytest.approx(12.1)


def test_region_duck_off_rejects_irrelevant_duck_timing(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"fixture")
    source = (
        _source(asset)
        .replace(
            "    say narrator {",
            "    mark phrase-start\n    say narrator {",
            1,
        )
        .replace(
            "    pause 900ms",
            """    mark phrase-end
    clip sfx page as paper-under-dialogue from phrase-start to phrase-end {
      fit stretch
      gain -24dB
      fade_in 40ms
      fade_out 120ms
      curve s_curve
      pan -0.1
      width 1.1
      role support
      duck off
      duck_attack 30ms
      duck_release 360ms
    }
    pause 900ms""",
            1,
        )
    )

    with pytest.raises(ScriptCompileError, match="duck off cannot set"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_actor_declaration_is_parsed():
    source = """
    podcast {
        title "Test"
        language "en"
        synopsis "Testing actors"
        narrator narr {
            persona "Narrator"
        }
        actor investigator {
            persona "Detective"
            reference "investigator.wav"
        }
    }
    timeline {
        scene main "Main" {
            say investigator { emotion "neutral" intensity 0.5 pace 100 style "normal" direction "normal" gain 0dB } "Hello."
        }
    }
    """
    program = parse_program(source, Path("test.ot"))
    assert "investigator" in program.actors
    assert program.actors["investigator"].properties["persona"] == "Detective"
    assert program.actors["investigator"].properties["reference"] == "investigator.wav"

    writer = XMLWriter()
    program.accept(writer)
    assert '<Actor name="investigator">' in writer.get_xml_string()


def test_parser_accepts_utf8_bom():
    source = """
    podcast {
        title "Test"
        language "en"
        synopsis "BOM input"
        narrator narr { persona "Narrator" }
    }
    timeline {
        scene main "Main" {
            say narr { emotion neutral intensity 0.5 pace 100 style normal direction normal gain 0dB } "Hello."
        }
    }
    """

    program = parse_program("\ufeff" + source, Path("test.ot"))

    assert program.title == "Test"


def test_repeat_block_is_unrolled():
    source = """
    podcast {
        title "Test"
        language "en"
        synopsis "Testing repeat"
        narrator narr { persona "Narrator" }
    }
    timeline {
        scene main "Main" {
            say narr { emotion "neutral" intensity 0.5 pace 100 style "normal" direction "normal" gain 0dB } "Start."
            repeat 3 {
                pause 1s
            }
        }
    }
    """
    program = parse_program(source, Path("test.ot"))
    assert len(program.scenes[0].instructions) == 4
    for i in range(1, 4):
        assert program.scenes[0].instructions[i].operation == "pause"


def test_compiler_supports_new_sfx_properties(tmp_path: Path):
    from opentales.dsl import compile_script

    source = '''
    podcast {
      title "A" language "en-US" synopsis "B" narrator narrator { persona "A restrained documentary narrator." }
      sfx impact generate { prompt "heavy hit" negative "" duration 2s }
    }
    timeline {
      scene test "T" {
        say narrator { emotion neutral intensity 0.5 pace 100 style "doc" direction "test direction" gain 0dB breath false emphasis "" } """Hello."""
        sfx play impact as cue1 {
          gain -5dB
          pan 0.5
          pan_to -0.5
          gain_to -12dB
          automation_duration 1s
          effect "telephone"
          reverb 0.5
          lfo_freq 4.0
          lfo_depth 0.8
          lfo_type "square"
          role "support"
          width 1.0
          perspective close
          mode overlay
          placement under
          anchor "Hello"
          occurrence 1
          offset 0ms
        }
      }
    }
    '''
    result = compile_script(source, source_path=tmp_path / "fake.ot")
    assert result.plan.scenes[0].sfx[0].lfo_freq == 4.0
    assert result.plan.scenes[0].sfx[0].effect == "telephone"
    assert result.plan.scenes[0].sfx[0].pan_to == -0.5
    assert result.plan.scenes[0].sfx[0].lfo_depth == 0.8
    assert result.plan.scenes[0].sfx[0].lfo_type == "square"
    assert result.plan.scenes[0].sfx[0].gain_to_db == -12
    assert result.plan.scenes[0].sfx[0].perspective == "close"


def test_compiler_rejects_unsupported_say_overlap(tmp_path: Path):
    from opentales.dsl import compile_script

    source = '''
    podcast {
      title "A" language "en-US" synopsis "B" narrator narrator { persona "A restrained documentary narrator." }
    }
    timeline {
      scene test "T" {
        say narrator {
          emotion neutral intensity 0.5 pace 100 style "doc" direction "test direction" gain 0dB breath false emphasis ""
          overlap true
        } """Hello."""
      }
    }
    '''
    with pytest.raises(ScriptCompileError, match="say has unknown fields: overlap"):
        compile_script(source, source_path=tmp_path / "fake.ot")


def test_compiler_validates_unused_presets(tmp_path: Path) -> None:
    source = """
    production {
      title "A"
      language "en-US"
      synopsis "B"
      narrator narrator { persona "A restrained documentary narrator." }
      preset broken { imaginary_field true }
    }
    timeline {
      scene test "T" {
        say narrator {
          emotion neutral intensity 0.5 pace 100 style "plain"
          direction "Read this clearly." gain 0dB breath false emphasis ""
          text "Hello."
        }
      }
    }
    """
    with pytest.raises(ScriptCompileError, match="preset 'broken' has unknown fields"):
        compile_script(source, source_path=tmp_path / "show.ot")


def test_repeat_tracks_identical_say_instructions_by_identity(tmp_path: Path) -> None:
    source = """
    production {
      title "A"
      language "en-US"
      synopsis "B"
      narrator narrator { persona "A restrained documentary narrator." }
    }
    timeline {
      scene test "T" {
        repeat 2 {
          say narrator {
            emotion neutral intensity 0.5 pace 100 style "plain"
            direction "Read this clearly." gain 0dB breath false emphasis ""
            text "Hello."
          }
        }
        wait 1s
      }
    }
    """
    result = compile_script(source, source_path=tmp_path / "show.ot")

    assert len(result.plan.scenes[0].performance_beats) == 2
    assert result.plan.scenes[0].gap_after_ms == 1000


def test_actor_reference_requires_verified_text_and_hash(tmp_path: Path) -> None:
    reference = tmp_path / "guest.wav"
    reference.write_bytes(b"verified actor voice")
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()
    source = f'''
    production {{
      title "A"
      language "en-US"
      synopsis "B"
      narrator narrator {{ persona "A restrained documentary narrator." }}
      actor guest {{
        persona "A precise guest speaker for this production."
        reference "guest.wav"
        reference_text "This is the exact reference transcript."
        reference_sha256 "{digest}"
      }}
    }}
    timeline {{
      scene test "T" {{
        say guest {{
          emotion neutral intensity 0.5 pace 100 style "plain"
          direction "Read this clearly." gain 0dB breath false emphasis ""
          text "Hello."
        }}
      }}
    }}
    '''
    beat = (
        compile_script(source, source_path=tmp_path / "show.ot").plan.scenes[0].performance_beats[0]
    )

    assert beat.speaker_reference_audio == reference
    assert beat.speaker_reference_text == "This is the exact reference transcript."
    assert beat.speaker_reference_sha256 == digest

    incomplete = source.replace(
        '        reference_text "This is the exact reference transcript."\n', "", 1
    )
    with pytest.raises(ScriptCompileError, match="actor reference requires"):
        compile_script(incomplete, source_path=tmp_path / "show.ot")


def test_compiler_confines_asset_paths_to_production_directory(tmp_path: Path) -> None:
    production_dir = tmp_path / "production"
    production_dir.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"outside asset")

    with pytest.raises(ScriptCompileError, match="path must remain inside"):
        compile_script(_source(outside), source_path=production_dir / "show.ot")


def test_audio_play_instances_allow_reusing_an_asset(tmp_path: Path) -> None:
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    source = _source(asset)
    block = """    audio play public-call {
      gain -23dB
      pre 250ms
      post 500ms
      mode blocking
      anchor "file was still open."
      occurrence 1
      offset 0ms
    }"""
    first = block.replace("audio play public-call", "audio play public-call as call-one", 1)
    second = block.replace("audio play public-call", "audio play public-call as call-two", 1)
    source = source.replace(block, f"{first}\n{second}", 1)

    result = compile_script(source, source_path=tmp_path / "show.ot")

    assert [clip.id for clip in result.plan.scenes[0].archival_clips] == [
        "call-one",
        "call-two",
    ]
