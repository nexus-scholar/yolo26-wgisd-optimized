# Repository Guidelines

## Project Structure & Module Organization
This repository is currently a minimal Python project:
- `main.py`: entry point with sample runtime logic.
- `pyproject.toml`: project metadata (name, version, Python requirement).
- `.venv/`: local virtual environment (do not commit).

As the project grows, keep feature code in dedicated modules (for example, `src/`), and place tests in a top-level `tests/` directory that mirrors module names.

## Build, Test, and Development Commands
Use Python 3.13+ (as required by `pyproject.toml`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python main.py
```

- `python -m venv .venv`: creates a local virtual environment.
- `.\.venv\Scripts\Activate.ps1`: activates the environment in PowerShell.
- `python main.py`: runs the current entry script.

If tests are added, run them with:

```powershell
python -m pytest
```

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indentation.
- Use `snake_case` for functions/variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants.
- Prefer small, single-purpose functions and explicit imports.
- Add type hints for new/changed public functions.

No formatter or linter is configured yet in this repo. If you introduce one, document the command here and keep it consistent across PRs.

## Testing Guidelines
- Use `pytest` for new tests.
- Place tests under `tests/` and name files `test_*.py`.
- Name test functions `test_<behavior>()`.
- Cover normal flow, edge cases, and error handling for any new logic.

## Commit & Pull Request Guidelines
Git history is not available in this workspace snapshot, so no existing commit convention can be inferred. Use clear, imperative commit messages (for example, `Add input validation for CLI args`).

For pull requests:
- Explain what changed and why.
- Link related issues/tasks.
- Include test evidence (command + result).
- Keep PR scope focused and small enough for quick review.
