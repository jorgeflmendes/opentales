<h1 align="center">
  <img src="./docs/assets/opentales-logo.svg" alt="" width="42" height="42" valign="middle">
  OpenTales
</h1>

<p align="center"><strong>A local-first production engine for narrative audio and voice-led media.</strong></p>

<p align="center">
  Write, render, and review reproducible timelines for podcasts, video narration, audio fiction, and more.
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-20201D?logo=python&logoColor=white"></a>
  <a href="./LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-6D3CCB"></a>
  <img alt="Local first" src="https://img.shields.io/badge/Runtime-local--first-20201D">
  <img alt="FFmpeg audio pipeline" src="https://img.shields.io/badge/Audio-FFmpeg-20201D?logo=ffmpeg&logoColor=white">
</p>

<p align="center">
  <a href="#demos">Demos</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#local-development">Local development</a> ·
  <a href="#documentation">Documentation</a>
</p>

## Overview

OpenTales compiles a purpose-built timeline language into a production plan, generates missing voices, music, and sound effects with local models, and masters the result with deterministic digital signal processing and EBU R128 loudness normalization.

The engine is format- and genre-agnostic. The same `.ot` language can drive a true-crime series, a horror drama, a comedy show, a technology podcast, a narrated YouTube essay, or the voice and sound-design track for an explainer. It separates editorial intent from model execution, keeps generated assets traceable, and assembles the final mix from word-level timing rather than estimated speaking rates.

Model weights, private source material, generated renders, virtual environments, and vendor repositories stay outside version control. The two explicitly published demos are the only generated audio committed to this repository.

## One language, multiple formats

OpenTales produces a mastered audio timeline. That timeline can be the finished medium or the audio layer of a larger production:

| Format | Example uses | What OpenTales controls |
| --- | --- | --- |
| **Podcasts** | Journalism, true crime, horror, comedy, technology, education, and fiction | Voices, dialogue, music, effects, transitions, loudness, and deliverables |
| **Video narration** | YouTube essays, explainers, tutorials, documentaries, and product stories | Voice-over performance, word-level timing, score, effects, and a mix ready for the video edit |
| **Audio fiction** | Short stories, serialized drama, character dialogue, and immersive scenes | Multiple voices, performance direction, spatial cues, scene continuity, and mastering |
| **Spoken-word media** | Audio guides, learning material, branded stories, and accessible versions of written content | Repeatable rendering, provenance, timing, quality control, and revision-safe outputs |

OpenTales does not edit video or replace a non-linear video editor. It creates the precise, reviewable audio track that a video workflow can synchronize against.

## Demos

The current demos both use investigative documentary material. They demonstrate one genre supported by the engine, not a restriction of the language or rendering pipeline.

| Production | Runtime | Details | Download |
| --- | ---: | --- | --- |
| **The Oak Beach Call** | 5:48 | Lossless mono PCM at 24 kHz and 16-bit; measured at -19.04 LUFS and -1.16 dBTP. Includes a clearly introduced excerpt from the public 911 recording. [Script](./productions/gilgo-shannan/gilgo-shannan.ot) · [Sources](./productions/gilgo-shannan/sources.md) | [Lossless WAV](./demo/gilgo-shannan-demo.wav) |
| **The Nine-Year Silence** | 5:58 | Lossless mono PCM at 24 kHz and 16-bit; production master measured at -16.81 LUFS with 4.5% narration WER. Includes a clearly dated emergency-call excerpt used as a later prologue. [Script](./productions/dahmer-early/dahmer-early.ot) · [Sources](./productions/dahmer-early/sources.md) | [Lossless WAV](./demo/dahmer-early-demo.wav) |

### Listen in GitHub

The GitHub players start muted. Select the volume control once, then use the usual play and seek controls.

#### The Oak Beach Call

<video src="https://github.com/user-attachments/assets/f09d483e-fbc6-4b6b-b2fb-c3a0a634c9d1" controls></video>

#### The Nine-Year Silence

<video src="https://github.com/user-attachments/assets/aefd5d30-0e90-4460-855f-53be589e218c" controls></video>

The demo audio and documented archival excerpts retain their respective third-party terms and are not covered by this repository's MIT license.

## Capabilities

- **Declarative production language** — express narration, music, effects, timing, transitions, and mastering decisions in an auditable `.ot` script.
- **Marker-based editing** — generate speech first, align it with Faster-Whisper, and anchor the remaining timeline to observed word timestamps.
- **Offline model orchestration** — run isolated local workers for TTS, music, and sound-effect generation without uploading production material.
- **Acoustic asset selection** — rank candidate effects with CLAP scores and signal-quality penalties for clipping, dropout, DC offset, and unwanted musical content.
- **Source-media provenance** — require licensing, source, verification, and transcript metadata for externally sourced recordings.
- **Deterministic mixing** — apply sample-accurate placement, ducking, fades, EQ, compression, stereo-width control, two-pass loudness normalization, and true-peak limiting.
- **Quality ledger** — emit a machine-readable manifest and a human-readable quality report with clipping, silence, correlation, and narration-WER measurements.

## Timeline language

OpenTales Script keeps generation declarations separate from timeline orchestration:

```opentales
production {
  title "Why Satellites Do Not Fall"
  language "en-US"
  synopsis "A concise explanation of orbital motion."

  narrator narrator {
    persona "Clear, curious science narrator with a conversational delivery."
  }

  music orbit generate {
    prompt "Light electronic pulse with a sense of scale and forward motion."
    negative "vocals, heavy drums, trailer music"
    intensity 0.35
    bpm 92
    key "A minor"
    brightness 0.65
    width 1.15
  }
}

timeline {
  scene opening "The falling orbit" {
    music play orbit {
      gain -22dB
      fade_in 2000ms
      duck -6dB
      duck_attack 120ms
      duck_release 700ms
    }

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

    music stop orbit {
      fade_out 1200ms
    }
  }
}
```

See the [language reference](./docs/OPENTALES_SCRIPT.md) for the complete syntax and validation rules.
`production` is the canonical root keyword; the original `podcast` keyword remains a compatible alias for existing scripts.

## Architecture

```mermaid
flowchart LR
    A["OpenTales Script"] --> B["Parser and AST"]
    B --> C["IR and Production Plan"]
    C --> D["TTS Worker"]
    D --> E["Voice Assets"]
    E --> F["ASR Alignment"]
    C --> G["SFX Worker"]
    C --> H["Music Worker"]
    F --> I["Resolved Timeline"]
    G --> I
    H --> I
    I --> J["DSP and Ducking"]
    J --> K["Mix and Master"]
    K --> L["WAV and QC Ledger"]
```

The compiler validates the script and resolves it into a production plan before any model worker runs. Workers operate in isolated environments because their CUDA and dependency requirements conflict. The mixer consumes only validated plans and generated assets, then records its output and quality measurements in the render manifest.

For module boundaries, trust assumptions, and data flow, see the [architecture guide](./docs/ARCHITECTURE.md).

## Local development

### Requirements

- Python 3.10 and [`uv`](https://docs.astral.sh/uv/) for the engine
- Git, CMake, Ninja, and FFmpeg
- Linux or WSL2 with a compatible NVIDIA driver for model-backed renders
- At least 64 GB RAM, approximately 80 GB free disk space, and 16 GB GPU VRAM for the documented production configuration
- Python 3.11 or 3.12 for selected isolated model workers
- A Hugging Face account with access to any gated models you choose to install

### Install the engine

```bash
uv sync --locked --extra dev --python 3.10
uv run OpenTales doctor --config configs/production.yaml
```

Model weights are never bundled with the repository. Follow the [installation guide](./docs/INSTALL.md) for worker environments, pinned downloads, checksum verification, gated-model authentication, and offline smoke tests. Audited model identifiers and revisions live in [`configs/models.lock.yaml`](./configs/models.lock.yaml).

### Render a production

```bash
uv run OpenTales check productions/gilgo-shannan/gilgo-shannan.ot
uv run OpenTales audit productions/gilgo-shannan/gilgo-shannan.ot
uv run OpenTales build productions/gilgo-shannan/gilgo-shannan.ot \
  -o runs/gilgo-shannan-v1 \
  -c configs/production.yaml
uv run OpenTales inspect runs/gilgo-shannan-v1
```

## Quality

Run the same checks used by the publication workflow:

```bash
uv run ruff check src tests workers
uv run pyright
uv run pytest
uv build
```

## Repository layout

```text
.
├── configs/             Runtime settings and pinned model metadata
├── demo/                Explicitly published lossless audio samples
├── docs/                Architecture, installation, and language guides
├── productions/         Production scripts, plans, and source records
├── src/opentales/       Compiler, planner, pipeline, DSP, and CLI
├── tests/               Unit and integration tests
└── workers/             Isolated local model entry points
```

## Documentation

| Document | Purpose |
| --- | --- |
| [Installation](./docs/INSTALL.md) | Engine, worker, model, and offline setup |
| [Architecture](./docs/ARCHITECTURE.md) | Components, trust boundaries, and pipeline flow |
| [OpenTales Script](./docs/OPENTALES_SCRIPT.md) | Language syntax, semantics, and examples |
| [Contributing](./CONTRIBUTING.md) | Contribution workflow and publication boundaries |
| [Security](./SECURITY.md) | Supported scope and vulnerability reporting |

## Responsible use

Generated voices and externally sourced media can create meaningful consent, attribution, and misinformation risks. Do not imitate an identifiable person without authorization. Verify the license and usage terms of every model and source asset, preserve provenance, and clearly distinguish source recordings from generated material in the finished production.

## Current limitations

- A five-minute production can take more than 30 minutes to generate, depending on the selected models and GPU.
- Upstream model licenses vary and may restrict commercial use independently of this source-code license.
- Faster-Whisper can omit very fast or overlapping speech, so word alignment and the resolved timeline still require editorial review.
- Reproducing a published render requires separately acquired model weights and source assets in addition to the tracked script and configuration.

## License

OpenTales source code is available under the [MIT License](./LICENSE). Model weights, vendor repositories, demo audio, and archival recordings remain subject to their respective upstream or third-party terms.
