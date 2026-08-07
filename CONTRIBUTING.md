# Contributing to OpenTales

Thank you for your interest in contributing to OpenTales. Suggestions, bug reports, and focused code improvements are welcome.

## Publication Boundaries

When contributing, please respect the following **strict publication boundaries**:

1. **No Generated Artifacts**: Do not commit large generated binaries (e.g., `.wav`, `.mp3`, `.flac`) or intermediate outputs, with the exception of the explicit `demo/` folder samples. Archival media requires documented provenance, a verified digest, and a repository-maintainer licensing review.
2. **No Model Weights**: Do not commit any model weights (`.bin`, `.pt`, `.safetensors`, `.gguf`, etc.) or HuggingFace cache files.
3. **No Secrets**: Ensure that no local system paths (e.g., `C:\Users\...`), API keys, or personal credentials are included in logs or source files.
4. **Environment Cleanliness**: Do not commit local virtual environments or editor, assistant, and workflow metadata.
5. **Third-Party Terms**: Do not assume that the repository's MIT license covers model weights, generated media, vendor repositories, or archival recordings.

## Development Process

1. Ensure your code conforms to the `.editorconfig` rules.
2. Run `uv run ruff check src tests workers`, `uv run pyright`, and `uv run pytest`.
3. Document non-obvious contracts and design constraints; avoid comments or docstrings that restate the code.
4. Please review your PR to ensure no banned files or unredacted secrets are included before submitting.

## Submitting Pull Requests

- Keep PRs focused on a single logical change.
- Provide a clear description of the problem solved and the approach taken.
- The project owner will merge approved PRs. Do not append "Co-authored-by" attributions unless explicitly agreed upon.
