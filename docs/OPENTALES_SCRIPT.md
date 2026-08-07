# OpenTales Script

OpenTales is an imperative language for transforming a script into a reproducible audio timeline. It can describe a standalone podcast or audio story, as well as the voice, music, and effects track for video narration. There are no genre or directorial defaults: the compiler rejects missing fields, unhashed assets, and unknown commands.

```powershell
OpenTales check show.ot
OpenTales compile show.ot -o build/show.plan.json --ir build/show.ir.json
OpenTales build show.ot -o runs/show -c configs/production.yaml
```

## Structure

An `.ot` file has two top-level blocks. `production` declares metadata, voices, reusable assets, presets, and macros. `timeline` applies those declarations in ordered scenes. Keeping declarations separate from execution makes assets auditable and prevents their position in the file from changing render timing.

```opentales
production {
  title "Why Satellites Do Not Fall"
  language "en-US"
  synopsis "An accessible explanation of orbital motion."
  seed 20260802

  narrator narrator {
    persona "A clear, curious science narrator with a conversational delivery."
    voice_seed 4815162342
    voice_pitch_hz 105
  }

  actor guest {
    persona "An enthusiastic aerospace engineer speaking naturally."
  }

  music theme generate {
    prompt "Light electronic pulse with a sense of scale and forward motion."
    negative "vocals, distortion, reversed audio"
    intensity 0.25
    bpm 68
    key "D minor"
    brightness 0.35
    width 1.2
  }
}

timeline {
  scene opening "Opening" {
    say narrator {
      emotion wonder
      intensity 0.45
      pace 118
      style "accessible science explainer"
      direction "Make the apparent contradiction intuitive and inviting."
      gain 0dB
      breath false
      emphasis "always falling"
      text """
      A satellite is always falling toward Earth. It simply keeps missing the ground.
      """
    }
  }
}
```

`production` is the canonical root keyword. `podcast` remains accepted as a legacy alias and compiles to the same plan, so existing `.ot` productions do not need to migrate immediately.

## Creative Direction Boundary

Genre and editorial intent belong in the `.ot` production, not in engine configuration or worker defaults. This keeps the renderer reusable across formats and makes the creative contract reviewable:

- `narrator persona` and optional voice-reference fields define the recurring voice identity;
- delivery presets and `say` blocks define emotion, intensity, pace, style, direction, gain, breath, and emphasis;
- music and SFX declarations define positive and negative prompts, intensity, tempo, key, space, and perspective;
- the runtime configuration selects models, resource limits, DSP targets, and execution behavior without imposing a genre.

The checked-in true-crime productions therefore retain their restrained investigative direction inside their own `.ot` files. A comedy, horror story, technology show, or video voice-over should declare a different persona and delivery vocabulary without changing the engine configuration.

`voice_seed` anchors the narrator's vocal identity. In voice design backends, all lines reuse the same global seed variant; in VoxCPM2, the seed creates a canonical reference once, and that reference is cloned throughout the production. Changing the seed creates a new identity; keeping the seed makes the identity reproducible. `voice_pitch_hz` guides the choice of reference toward the desired register, without applying pitch shifting to the audio.

The `seed` at the `production` level is the reproducible root for all generation. Each `music ... generate` or `sfx ... generate` asset can also declare its own `seed`. Without an override, the renderer derives a stable seed from the asset type and ID; adding or reordering other scenes does not change the result. The seed alone does not guarantee quality: `reference`, `reference_text`, and `reference_sha256` lock a curated and verifiable vocal reference. All three fields must be declared together.

Seeds make decisions reproducible on the same model stack, revisions, and hardware; third-party CUDA operations may prevent strict binary equality between different machines.

TTS time-stretching is disabled by default. `pace` participates in the selection among takes, but the renderer does not compress or stretch the synthesized voice, avoiding metallic artifacts. Projects willing to accept that compromise can explicitly enable it in the configuration.

A `file` asset requires the real SHA-256 digest. Asset and voice-reference paths must resolve inside the directory containing the `.ot` file; parent traversal and external absolute paths are rejected. `generate` requires the same creative parameters but does not accept `sha256`. Thus, the decision between reusing and generating is never implicit.

## Actors and Multi-Voice

The `production` block requires exactly one `narrator` and supports any number of `actor` declarations for dialogue, interviews, reenactments, or character voices:

```opentales
production {
  ...
  narrator narrator {
    persona "Restrained investigative narrator."
  }
  
  actor suspect {
    persona "A nervous and evasive voice."
    reference "suspect-reference.wav"
    reference_text "I don't know what you're talking about."
    reference_sha256 "<64-character lowercase SHA-256>"
  }
}
```

An `actor` can define a `persona` for TTS prompting and an optional, verified voice-cloning reference. As with the narrator, `reference`, `reference_text`, and `reference_sha256` must be declared together. Target that actor with the `say` instruction:

```opentales
say suspect {
  emotion fear
  intensity 0.6
  pace 120
  style "interrogation tape"
  direction "Answer quickly, then hesitate before the final phrase."
  gain -2dB
  breath false
  emphasis "don't know"
  text """
  I don't know what you're talking about.
  """
}
```

`say` uses the same contract for narrators and actors. Backend capabilities differ: Voice Design consumes persona, emotion, intensity, pace, style, direction, breath, and emphasis; Custom Voice consumes persona, emotion, intensity, pace, style, and direction; Voice Clone and VoxCPM2 primarily preserve the reference identity and honor pace and pauses. Free-form performance direction remains in the production plan when a cloning backend cannot consume it directly.

## Commands

### Canonical Timeline Syntax

| Construct | Canonical form | Purpose |
| --- | --- | --- |
| Speech | `say <speaker> [using <preset>] { ... text "..." }` | Render narration or dialogue with explicit delivery direction |
| Performance pause | `pause <duration>` | Attach silence to the preceding or following spoken beat |
| Timeline wait | `wait <duration>` | Advance the scene before or after its spoken section |
| Marker | `mark <id>` | Record a word boundary for aligned regions and transitions |
| Music | `music play <asset> { ... }` / `music stop <asset> { ... }` | Start and stop scene-level music explicitly |
| Sound effect | `sfx play <asset> as <instance> { ... }` | Place a uniquely named effect against a text anchor |
| Source audio | `audio play <asset> as <instance> { ... }` | Place a reusable licensed recording against a text anchor |
| Region | `region <id> use <kind> <asset> from <marker> to <marker> { ... }` | Span music or ambience across aligned boundaries |
| Transition | `transition <region> to <region> { ... }` | Crossfade adjacent regions around their shared marker |
| Macro insertion | `insert <macro>` | Expand a macro declared inside `production` |

Blocks do not use commas or semicolons. `//` starts a line comment. Quoted strings suit short values; triple-quoted strings suit narration and other multiline text.

The canonical `say` form keeps `text` inside the instruction block. The earlier `say narrator { ... } "text"` form remains accepted for compatibility but should not be used in new productions.

`say` requires full vocal direction:

```opentales
say narrator {
  emotion suspense
  intensity 0.3
  pace 106
  style "restrained documentary"
  direction "Understate the fact; do not perform it."
  gain 0dB
  breath false
  emphasis "eleven thirty|handcuff"
  text """
  At eleven thirty, a handcuff hung from one wrist.
  """
}
```

### Delivery Presets

To avoid repeating large property blocks, you can declare a global `preset` and use it with `say narrator using <preset>`:

```opentales
production {
  ...
  preset factual-read {
    emotion neutral
    intensity 0.1
    pace 108
    style documentary
    direction "Read calmly and precisely."
    gain 0dB
    breath false
    emphasis ""
  }
}

timeline {
  scene opening "Opening" {
    say narrator using factual-read {
      text """
      The file was still open.
      """
    }
  }
}
```

Any property in the `say` command temporarily overrides what is in the preset.

`pause` belongs to the narrator's interpretation. `wait` advances the master timeline. This distinction prevents an SFX from cutting a sentence:

```opentales
pause 900ms
wait 2s
```

Music:

```opentales
music play theme {
  gain -26dB
  fade_in 700ms
  duck -8dB
  duck_attack 180ms
  duck_release 650ms
}
wait 12s
music stop theme {
  fade_out 1200ms
}
```

Each `music play` must have an explicit `music stop` in the same scene. To change music, you create a new scene with an explicit ID; the compiler never splits scenes.

SFX:

```opentales
sfx play door as opening-door {
  gain -20dB
  pan 0
  role hero
  width 1.1
  perspective "close interior"
  placement after
  anchor "apartment door opened."
  occurrence 1
  offset 0ms
}
```

`placement under` anchors to the beginning of the next read; `placement after` anchors to the end of the previous read. SFX are always overlays, so `mode overlay` is optional and retained only for compatibility. To leave space for them, write a `pause` or a `wait`.

External source audio:

```opentales
audio play public-call as opening-call {
  gain -23dB
  pre 250ms
  post 500ms
  mode blocking
  anchor "Listen to the answer."
  occurrence 1
  offset 0ms
}
```

The corresponding asset requires a file, hash, source, legal/license basis, verification, and transcript. `blocking` opens space in the voice; `overlay` does not alter narration duration. The `as` identifier makes each placement unique, allowing the same source asset to be used more than once. Omitting `as` remains compatible for a source used exactly once.

`audio play` also supports DSP effects like `effect` (e.g. `telephone`, `radio`, `muffled`) and `reverb` (0.0 to 1.0) directly in the block to match the acoustic character of a source recording.

### Dynamic Effects and Automation (Fades, Panning & LFO)

You can manipulate music and SFX regions over time. OpenTales supports linear interpolation (`pan_to` and `gain_to`), acoustic effects (`reverb` and `effect`), and Low-Frequency Oscillator (LFO) gain modulation for dynamic movement. External `audio play` instructions support `effect` and `reverb`.

```opentales
    region chase-bed use music action-theme from start to end {
      fit loop
      gain -28dB
      gain_to -12dB           // Automation: rise to -12dB
      automation_duration 4s  // Pan/gain sweep duration (default: region size)
      pan -1                  // Start on the left
      pan_to 1                // Move right over 4s
      width 1.2
      role ambience
      effect muffled          // Low-pass filter to sound muffled
      reverb 0.5              // Add heavy room echoes
      // LFO tremolo modulation
      lfo_type sine           // Options: sine, square, triangle, saw
      lfo_freq 2.5            // Speed in Hz
      lfo_depth 0.8           // Intensity of the modulation (0.0 to 1.0)
    }
```

The LFO properties (`lfo_freq`, `lfo_depth`, `lfo_type`) can also be applied directly to `sfx play` instructions to give static sound effects rhythmic movement.

### Macros

You can group repetitive instructions in a `macro` declaration inside `production` and insert them in a scene with `insert`. Macros are expanded during parsing and do not introduce runtime behavior.

```opentales
production {
  ...

  macro theme-in {
    music play theme {
      gain -26dB
      fade_in 700ms
      duck -8dB
      duck_attack 180ms
      duck_release 650ms
    }
  }

  macro theme-out {
    music stop theme {
      fade_out 1200ms
    }
  }
}

timeline {
  scene opening "Opening" {
    insert theme-in
    wait 2s
    say narrator using factual-read {
      text """
      The file was still open.
      """
    }
    insert theme-out
  }
}
```

Each `insert` clones the macro's instructions at that position. Do not put globally unique marker, region, or SFX instance IDs in a macro that will be inserted more than once.

## Guarantees

- A single narrator voice per production;
- Unique scene and SFX instance IDs;
- No automatic insertion of intros, pauses, music, SFX, or external audio;
- No silent correction of hashes, units, or unknown values;
- AST, IR, and plan are validated before any model runs.

## Markers and Regions

Markers are text boundaries, not timestamps. The compiler saves the word index and the renderer resolves the exact time after aligning the real voice. Minor ASR insertions, omissions, or substitutions are handled by sequence alignment.

```opentales
mark investigation-start

say narrator {
  emotion suspense
  intensity 0.3
  pace 106
  style "restrained documentary"
  direction "Maintain factual tension."
  gain 0dB
  breath false
  emphasis ""
  text """
  The officers entered the corridor.
  """
}

mark investigation-end

region corridor-score use music tension from investigation-start to investigation-end {
  fit loop
  gain -27dB
  fade_in 1200ms
  fade_out 1800ms
  curve equal_power
  pan 0
  width 1.2
  role ambience
  duck -8dB
  duck_attack 180ms
  duck_release 650ms
}
```

The same command works with `music` and `sfx`; there are no separate timeline implementations per type:

```opentales
region window-rain use sfx rain from investigation-start to investigation-end {
  fit loop
  gain -31dB
  fade_in 2s
  fade_out 2s
  curve s_curve
  pan 0.2
  width 1.4
  role ambience
  duck off
}
```

`region <id> use <kind> <asset> from <marker> to <marker>` is the canonical form. It gives every timeline object an explicit stable ID and uses the same grammar for music and SFX. `from_offset` and `to_offset` are optional and accept positive or negative values in `ms` or `s`.

Earlier scripts may use `clip`, `underscore`, or `ambience`. These remain parser-compatible aliases and lower to the same region primitive, but new productions should use `region` so IDs and asset kinds remain explicit.

Adaptation modes are explicit:

- `loop`: repeats the source with an internal crossfade;
- `trim`: cuts a sufficiently long source and fails if it is short;
- `stretch`: adjusts the duration without repeating.

`curve` accepts `linear`, `equal_power`, and `s_curve`. To skip sidechain compression, use `duck off`; in this case `duck_attack` and `duck_release` should not be declared. When `duck` has a dB value, both are required.

## Transitions

Two contiguous regions can gradually crossfade around a marker:

```opentales
transition corridor-score to evidence-score {
  at evidence-found
  duration 2500ms
  curve equal_power  // Options: linear, equal_power, s_curve
}
```

The transition extends half the duration to each side of the marker. The compiler requires that the marker ends the first region and starts the second, prevents more than one entry/exit per region, and the renderer rejects transitions longer than the adjacent clips.

## Failsafes

The build stops before mixing if it encounters:

- Nonexistent, duplicate, or out-of-narration markers;
- Empty or inverted ranges;
- Repeated region IDs, even in another scene;
- Fade longer than the resolved duration;
- `trim` with a short source;
- Ambiguous transition, disconnected from regions, or too long;
- Incorrect hash or missing asset;
- Unknown value, unit, property, or curve.

## Compatibility Constructs

`repeat`, `clip`, `underscore`, and `ambience` remain supported for existing scripts, but they are not canonical syntax. `repeat` performs literal compile-time expansion, accepts counts from 1 to 100, and does not interpolate IDs. Repeating markers, regions, or named cue instances would therefore create duplicates and fail validation. Prefer explicit timeline instructions and canonical `region` declarations in new productions.
