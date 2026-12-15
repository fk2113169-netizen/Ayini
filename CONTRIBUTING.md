# Contributing to Ayini

Thank you for helping improve **Ayini** for the Pakistani civic-tech and legal-AI community!

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/fk2113169-netizen/Ayini.git
   cd Ayini
   ```
2. Create a virtual environment and install Ayini in editable mode with dev tools:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

## Quality Checks

Before opening a pull request, run the linter and offline test suite:

```bash
ruff check .
pytest
```

## Guidelines

- Keep `src/ayini/` modular and free of heavyweight top-level ML imports where lazy loading suffices so CLI and offline tests stay fast.
- Preserve existing compatibility wrappers in `scripts/build_rag_index.py` and `server/ayini_rag_server.py`.
- Never commit model weights (`*.gguf`, `*.safetensors`, `*.bin`), vector indices (`*.index`), credentials, or personal tokens.
- Clearly document any new statutory datasets, Article/Section regex edge cases, or prompt changes with unit tests in `tests/`.
