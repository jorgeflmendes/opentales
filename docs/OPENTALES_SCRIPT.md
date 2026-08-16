# OpenTales Script

OpenTales Script is a compact screenplay language for reproducible narrative audio. It can drive podcasts, audio fiction, narrated video, explainers, tutorials, and any production where voice, score, sound, and timing need to remain reviewable.

```powershell
OpenTales check show.ot
OpenTales compile show.ot -o build/show.plan.json --ir build/show.ir.json
OpenTales build show.ot -o runs/show -c configs/production.yaml
```

## Quick start

An `.ot` file starts with small YAML front matter for reusable declarations. The rest reads like a screenplay: scene headings, speaker headings, prose, and bracketed cues.

```opentales
---
opentales: 2
title: Why Satellites Do Not Fall
language: en-US
synopsis: A concise explanation of orbital motion.
narrator: A clear, curious science narrator.
music:
  orbit: Light electronic pulse with a sense of scale and forward motion.
sounds:
  night-air: Quiet high-altitude wind and a distant city bed.
---

# The falling orbit

[region night-air: use=sfx:night-air, very low, fade in 2s]
[music orbit: low, fade in 2s, duck narration]

NARRATOR (wonder, measured)
A satellite is always falling toward Earth. It simply keeps missing the ground.

[pause 900ms]

NARRATOR (intimate)
Gravity pulls it inward while its speed carries it forward. The curve of that motion is an orbit.

[stop music orbit: fade out 1200ms]
```

The complete, runnable version is [examples/orbital-explainer.ot](../examples/orbital-explainer.ot).

## Front matter

`title`, `language`, `synopsis`, and exactly one `narrator` are required. A string is the concise form of a voice or generated asset declaration. A mapping exposes the full audited contract when needed.

`opentales: 2` is optional but recommended. It identifies this screenplay grammar and lets a future incompatible grammar fail clearly instead of being guessed. Unknown front-matter fields and duplicate YAML keys are rejected.

```opentales
---
opentales: 2
title: Signal at Dawn
language: en-US
synopsis: A short audio-first documentary.
seed: 20260816
narrator:
  persona: A restrained and precise documentary narrator.
  voice_seed: 4815162342
actors:
  engineer:
    persona: An enthusiastic aerospace engineer speaking naturally.
presets:
  careful:
    emotion: neutral
    intensity: 0.25
    pace: 98
    style: restrained documentary
    direction: Deliver each fact precisely.
    gain: 0dB
    breath: false
    emphasis: ""
music:
  theme:
    prompt: Sparse piano and soft tape texture.
    negative: vocals, distortion, trailer music
    intensity: 0.25
    bpm: 68
    key: D minor
    brightness: 0.35
    width: 1.2
sounds:
  room:
    prompt: Quiet archival room tone.
    negative: speech, music
    duration: 12s
sources:
  public-call:
    file: assets/public-call.wav
    sha256: <64-character lowercase SHA-256>
    speaker: Public caller
    kind: emergency_call
    source_url: https://example.org/public-call
    title: Verified public call
    license: Public record used for reporting.
    verification: Matched against the official transcript.
    transcript: The verified words in the source recording.
---
```

`music` and `sounds` declare generated music and SFX. Their short string forms supply only `prompt`; OpenTales fills in conservative generation defaults. The detailed form accepts the same fields as above plus an optional `seed`. A local music or sound file uses `file` and must additionally specify its SHA-256 and every generation field. Source audio is always local, hashed, and accompanied by provenance, licence, verification, and transcript metadata.

The `seed` is the reproducible root for generated assets. An asset-specific `seed` overrides it. Voice references are supported by adding `reference`, `reference_text`, and `reference_sha256` together to the narrator or an actor; reference paths, like all asset paths, must remain inside the production directory.

The narrator additionally accepts `voice_seed` and `voice_pitch_hz`. Voice and actor mappings otherwise accept only `persona` and the complete three-field reference set; this prevents a misspelled voice setting from being ignored. Generated music accepts `prompt`, `negative`, `intensity`, `bpm`, `key`, `brightness`, `width`, and optional `seed`; generated SFX accepts `prompt`, `negative`, `duration`, and optional `seed`. File-backed music and SFX also require `sha256` and the same non-optional creative fields.

`actors` declares actor voices directly. `music`, `sounds`, and `sources` are the only asset declaration groups; their names make the asset type explicit at the top of every production.

## Scenes, voices, and direction

`# A scene title` starts a scene and creates its stable ID from the title (`# The falling orbit` becomes `the-falling-orbit`). Speaker headings are uppercase. The heading maps to the lower-case, hyphenated voice name, so `DR MORALES` uses an `actors: dr-morales:` declaration.

```opentales
# Launch window

NARRATOR (suspense, slow)
The room had been silent for eleven minutes.

ENGINEER (@careful)
The telemetry was still arriving.
```

Delivery labels are intentionally small:

| Modifier | Meaning |
| --- | --- |
| `neutral`, `intimate`, `suspense`, `fear`, `urgency`, `melancholy`, `anger`, `relief`, `wonder` | Emotion |
| `slow`, `measured`, `quick` | 88, 100, or 128 words per minute |
| `quiet` | Reduce the line by 3 dB |
| `@preset` | Use a front-matter delivery preset |
| `field=value` | Override a delivery field such as `pace=116` or `emphasis=gravity` |

Without a preset, the omitted delivery fields receive explicit safe defaults. A preset supplies the complete delivery contract, and the other modifiers override it.

The complete delivery contract is `emotion`, `intensity`, `pace`, `style`, `direction`, `gain`, `breath`, and `emphasis`. `field=value` uses these exact names (hyphens are accepted in place of underscores). `intensity` is 0 to 1, `pace` is 70 to 220 words per minute, `gain` uses dB, `breath` is `true` or `false`, and multiple emphasis phrases are separated with `|`.

## Cues

Every bracketed cue lowers to the compiler AST and is validated by the same semantic and timing checks as the rest of the pipeline.

| Cue | Purpose |
| --- | --- |
| `[pause 900ms]` | Silence attached to the surrounding spoken beat |
| `[wait 2s]` | Timeline time before or after narration |
| `[mark pivot]` | A word-aligned marker; `[mark pivot: offset=150ms]` adds an offset |
| `[music theme: low, fade in 1s, duck narration]` | Start the one scene-level music cue |
| `[stop music theme: fade out 1200ms]` | Stop that music cue |
| `[sound door: as opening-door, placement=after]` | Place generated SFX |
| `[audio public-call: as opening-call, pre=250ms, mode=blocking]` | Place a licensed source recording |
| `[region rain: use=sfx:rain, very low, loop]` | Span a music or SFX region across the whole scene |
| `[region score: use=music:theme, from_marker=begin, to_marker=end]` | An explicitly named music or SFX region |
| `[transition first-region to second-region: at=pivot, duration=2s, curve=equal_power]` | Crossfade contiguous regions |
| `[use prelude]` | Expand a declared macro |
| `[repeat 3 pause 250ms]` | Expand one cue between 1 and 100 times |

`region` always names both its stable region ID and its source through `use=music:<asset>` or `use=sfx:<asset>`. Without explicit boundaries, it spans the current scene using compiler-added private start and end markers. Use named `[mark ...]` cues with `from_marker` and `to_marker` when the range should begin or end inside a scene.

For music, `very low`, `low`, `under`, `present`, and `foreground` select gain levels. `fade in <duration>`, `fade out <duration>`, `loop`, `duck narration`, and `duck off` are available where they make sense. Any complete advanced property can be written as `field=value`:

```opentales
[region moving-score: use=music:theme, from_marker=launch-start, to_marker=launch-end, fit=loop, gain=-28dB, gain_to=-18dB, automation_duration=4s, pan=-1, pan_to=1, width=1.2, role=ambience, effect=muffled, reverb=0.4, lfo_type=sine, lfo_freq=2.5, lfo_depth=0.3]
```

The cue itself must remain on one line. A music cue accepts `gain`, `fade_in`, `duck`, `duck_attack`, and `duck_release`; a stop cue accepts `fade_out`. `region` accepts `use=music:<asset>` or `use=sfx:<asset>`. Region fields are `fit`, `gain`, `fade_in`, `fade_out`, `curve`, `pan`, `width`, `role`, `duck`, `from_marker`, `to_marker`, and optional `from_offset`, `to_offset`, `duck_attack`, `duck_release`, `automation_duration`, `pan_to`, `gain_to`, `effect`, `reverb`, `lfo_freq`, `lfo_depth`, and `lfo_type`. If ducking is enabled, `duck_attack` and `duck_release` are required; the concise defaults include them. With `duck=off`, omit both.

For `sound`, the advanced fields are `gain`, `pan`, `role`, `width`, `perspective`, `placement`, `anchor`, `occurrence`, `offset`, `mode`, `effect`, `reverb`, `automation_duration`, `pan_to`, `gain_to`, `lfo_freq`, `lfo_depth`, and `lfo_type`. For `audio`, they are `gain`, `pre`, `post`, `mode`, `anchor`, `occurrence`, `offset`, `effect`, and `reverb`. The short forms provide the required defaults; provide an explicit `anchor` when the automatic nearest narration text is not the intended location.

## Macros and comments

Macros appear before the first scene and contain indented cues. They expand at parse time, so unique marker, region, and cue IDs should not be reused through a repeated macro.

```opentales
macro title-card:
  [wait 1s]
  [music theme: low, fade in 1s]

# Opening
[use title-card]
NARRATOR
The file was still open.
```

Use `//` for a full-line comment in the screenplay body. YAML comments remain available in front matter.

## Guarantees

The compiler still requires one narrator, validated asset hashes, complete source provenance, unique markers and cue IDs, non-empty scenes, valid units, and meaningful region and transition topology. It resolves markers only after word-level voice alignment, so regions remain attached to real narration rather than guessed timestamps.

OpenTales accepts only the screenplay grammar documented here. This keeps every production readable, removes ambiguous aliases, and gives the compiler one auditable syntax surface.
