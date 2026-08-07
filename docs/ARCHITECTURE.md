# OpenTales Architecture

This document describes the compiler pipeline, the boundary between declarative intent and timeline resolution, and the VRAM lifecycle for local models.

## Publication Boundary

To maintain a secure and clean repository, the following components are explicitly excluded from the version control system:
- **Generated Audio Artifacts**: Any generated `.wav`, `.mp3`, or `.flac` files (including master timelines and intermediate outputs).
- **Machine Learning Weights**: Large model weights (`.bin`, `.pt`, `.safetensors`, `.gguf`) and HuggingFace cache directories.
- **Local Credentials/Paths**: All personal API keys, access tokens, and local system paths (`C:\Users\...`) have been scrubbed or `.gitignore`d.

These components are excluded to focus on the pipeline architecture, prevent excessive repository bloat, and protect personal environment configurations.

## Compilation Pipeline

```mermaid
flowchart LR
    SRC["OpenTales Script"] --> SCAN["src/opentales/script/lexer.py"]
    SCAN --> TOKENS["Tokens"]
    TOKENS --> PARSER["src/opentales/script/parser.py"]
    PARSER --> AST["OpenTales AST"]
    AST --> COMPILE["src/opentales/script/compiler.py"]
    COMPILE --> PLAN["ProductionPlan"]
```

The language implementation follows a classical compiler frontend:
- **Lexer**: tokenizes string literals, keywords, and blocks.
- **Parser**: builds a loosely-typed AST (declarations, assets, scenes, instructions).
- **Compiler**: performs semantic validation, applies defaults, and lowers the AST into a strict Pydantic `ProductionPlan`.

At the end of this phase, no audio exists and no absolute timestamps are computed.

The compiler and workers are genre-neutral. Creative direction is carried by the `.ot` production through voice personas, delivery instructions, and asset prompts; runtime configuration is limited to model selection, resource constraints, and technical audio targets. The canonical `production` root reflects this boundary, while the legacy `podcast` root remains syntax-compatible.

## Core Principle: Late Timeline Resolution

LLMs author editorial intent, but cannot predict exact acoustic duration. OpenTales separates intent (`ProductionPlan`) from timing (`Timeline`).

```mermaid
flowchart LR
    PLAN["ProductionPlan<br/>(text, direction, anchors)"] --> TTS["Voice Generation"]
    TTS --> ASR["Whisper Alignment"]
    ASR --> TIMING["SceneTiming<br/>(exact word boundaries)"]
    TIMING --> MARKERS["Marker Resolution"]
    TIMING --> REGIONS["Region Resolution"]
    MARKERS --> TIMELINE["Timeline"]
    REGIONS --> TIMELINE
```

Because SFX and BGM transitions anchor to explicit text boundaries (`anchor` or `from_marker`), they are only resolved into absolute timestamps *after* the TTS output is aligned. This eliminates compounding WPM-estimation errors.

## VRAM Lifecycle

OpenTales targets consumer GPUs (e.g. RTX 5080 16GB) by strictly isolating generative models:

1. **Compilation**: CPU only.
2. **Planner**: Evaluates LLM locally via `llama.cpp`. Exits to free VRAM.
3. **Voice**: `workers/voxcpm2_worker.py` generates TTS. Exits to free VRAM.
4. **Alignment**: `workers/faster_whisper_worker.py` aligns audio. Exits to free VRAM.
5. **SFX**: `workers/stable_audio3_worker.py` generates production-specific effects and ambience. Exits.
6. **Music**: a separate `workers/stable_audio3_worker.py` process generates BGM. Exits.
7. **Selector**: `workers/clap_audio_selector.py` evaluates outputs. Exits.
8. **DSP**: Mixing and mastering run entirely on CPU via NumPy/SciPy/FFmpeg.

Generative models are never resident simultaneously. Workers communicate via JSON job files.

## Mixing and Mastering

The DSP pipeline applies deterministic, broadcast-standard processing:
- **Voice EQ/Dynamics**: 70Hz HPF, 16.5kHz LPF, mud cut at 250Hz, presence lift at 3.2kHz, gentle 1.8:1 compression.
- **BGM/SFX**: Mid/Side width control, panning, fade curves, and loop/stretch/trim fitting.
- **Ducking**: Analyzes Voice RMS to compute an envelope applied to BGM/SFX.
- **Mastering**: EBU R128 two-pass loudnorm to -16.8 LUFS, -2 dBTP limiter.
