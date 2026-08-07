# Local Installation

This guide installs the active configuration in `configs/production.yaml`. The weights, virtual
environments, and third-party repositories are deliberately local and excluded from Git.
The audited revisions can be found in `configs/models.lock.yaml`.

## Requirements

- NVIDIA GPU with at least 16 GB of VRAM;
- NVIDIA driver compatible with the chosen CUDA version;
- Python 3.10 for the orchestrator, Python 3.11/3.12 for the workers;
- `uv`, Git, FFmpeg, and FFprobe;
- 32 GB of RAM and at least 80 GB of free space for environments, code, and weights;
- Hugging Face account with granted access to `stabilityai/stable-audio-3-medium`.

Linux or WSL2 is the recommended platform. Native Windows works, but available CUDA and
Flash Attention wheels depend on the Python/PyTorch/CUDA combination. The commands below
use environment paths that `uv` recognizes on both systems.

## Production Configuration Models

| Role | Repository | Local Directory | Approx. Size |
| --- | --- | --- | ---: |
| Voice | `openbmb/VoxCPM2` | `models/VoxCPM2` | 4.62 GiB |
| SFX and Music | `stabilityai/stable-audio-3-medium` | `models/Stable-Audio-3-Medium` | 9.73 GiB |
| Alignment | `Systran/faster-whisper-large-v3` | `models/large-v3` | 2.88 GiB |
| Selection | `laion/clap-htsat-unfused` | `models/clap-htsat-unfused` | 0.58 GiB |

The sizes do not include caches or Python environments. Always consult the licenses and
terms of the models before redistributing generated audio.

## 1. Orchestrator

```bash
uv sync --locked --extra dev --python 3.10
uv run OpenTales doctor --config configs/production.yaml
```

The `doctor` will report missing workers until the following sections are completed.

## 2. Worker Environments

### VoxCPM2

```bash
uv venv --python 3.11 .venvs/voxcpm2
uv pip install --python .venvs/voxcpm2 \
  --index-url https://download.pytorch.org/whl/cu128 torch torchaudio
uv pip install --python .venvs/voxcpm2 voxcpm==2.0.3
```

### Stable Audio 3 and CLAP

```bash
git clone https://github.com/Stability-AI/stable-audio-3.git vendor/stable-audio-3
git -C vendor/stable-audio-3 checkout 9ae61a0ae72fb22c80caf00378c61882fff25921
uv venv --python 3.11 .venvs/stable-audio-3
uv pip install --python .venvs/stable-audio-3 -e vendor/stable-audio-3
uv pip install --python .venvs/stable-audio-3 \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.7.1 torchaudio==2.7.1
```

On Linux, Flash Attention 2 can be installed after choosing a wheel that exactly matches
Python, PyTorch, and CUDA. The worker can use the fallback without Flash Attention,
though with lower performance. Do not install wheels of unknown provenance.

### Faster-Whisper

```bash
uv venv --python 3.11 .venvs/aligner
uv pip install --python .venvs/aligner \
  faster-whisper==1.2.1 huggingface-hub
```

On Windows, confirm that the executables in `configs/production.yaml` end in
`Scripts/python.exe`. On Linux/WSL, change them to `bin/python`.

## 3. Authentication and Weights

First, accept the terms for Stable Audio 3 Medium on the model page. Authenticate without
saving tokens in the repository:

```bash
uvx --from huggingface-hub hf auth login
```

Never pass the token in the shared command line, in a versioned `.env` file, or in a
script. Then download the pinned revisions:

```bash
uvx --from huggingface-hub hf download openbmb/VoxCPM2 \
  --revision bffb3df5a29440629464e5e839f4d214c8714c3d \
  --local-dir models/VoxCPM2

uvx --from huggingface-hub hf download stabilityai/stable-audio-3-medium \
  --revision 27b5a21b791b1b033d193a9e1e3ce78493f102f9 \
  --local-dir models/Stable-Audio-3-Medium

uvx --from huggingface-hub hf download Systran/faster-whisper-large-v3 \
  --revision edaa852ec7e145841d8ffdb056a99866b5f0a478 \
  --local-dir models/large-v3

uvx --from huggingface-hub hf download laion/clap-htsat-unfused \
  --revision 8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a \
  --local-dir models/clap-htsat-unfused
```

## 4. Verification

Verify the checksums and the presence of all remote files. Repeat the command for each
entry in `configs/models.lock.yaml`:

```bash
uvx --from huggingface-hub hf cache verify openbmb/VoxCPM2 \
  --revision bffb3df5a29440629464e5e839f4d214c8714c3d \
  --local-dir models/VoxCPM2 --fail-on-missing-files
```

Then run:

```bash
uv run OpenTales doctor --config configs/production.yaml
uv run pytest
uv run ruff check src tests workers
uv run pyright
```

VoxCPM2 can use a verified reference declared in the `.ot` or a private audio
in `models.tts_reference_audio`. Without a reference, the worker generates a canonical
deterministic reference from the `voice_seed`. Time-stretching is disabled by default to
preserve the naturalness of the voice.

## 5. Offline Execution

After validating the models, keep `models.offline: true` and execute:

```bash
uv run OpenTales check productions/gilgo-shannan/gilgo-shannan.ot
uv run OpenTales audit productions/gilgo-shannan/gilgo-shannan.ot
uv run OpenTales build productions/gilgo-shannan/gilgo-shannan.ot \
  -o runs/gilgo-shannan-v1 -c configs/production.yaml
```

The workers receive `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. For strong isolation,
also block egress for the processes in your firewall.

## Optional Backends

MOSS SoundEffect v2 remains available as an alternative backend for short Foley:

```bash
git clone https://github.com/OpenMOSS/MOSS-TTS.git vendor/MOSS-TTS
git -C vendor/MOSS-TTS checkout 58b20a0d5fcc6766658d50967a90a9d890009a46
uv venv --python 3.12 .venvs/moss-sfx-v2
uv pip install --python .venvs/moss-sfx-v2 \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -e "vendor/MOSS-TTS/moss_soundeffect_v2[torch-cu128]"
uvx --from huggingface-hub hf download OpenMOSS-Team/MOSS-SoundEffect-v2.0 \
  --revision e35df4d82fbe87fcd5d14e5d100e349c0c3c076d \
  --local-dir models/MOSS-SoundEffect-v2.0
```

Qwen3-TTS VoiceDesign remains available as an experimental backend. To install it:

```bash
uv venv --python 3.12 .venvs/qwen-tts
uv pip install --python .venvs/qwen-tts \
  --index-url https://download.pytorch.org/whl/cu128 torch torchaudio
uv pip install --python .venvs/qwen-tts qwen-tts==0.1.1 soundfile
uvx --from huggingface-hub hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
  --revision 5ecdb67327fd37bb2e042aab12ff7391903235d3 \
  --local-dir models/Qwen3-TTS-12Hz-1.7B-VoiceDesign
```

There are also experimental workers for ACE-Step 1.5, InspireMusic, and TangoFlux. They are not
part of the reproducible profiles pinned in this guide and have mutually incompatible environments.
Install them only when explicitly selecting their respective backend, and follow the instructions and licenses of the official projects.