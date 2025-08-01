# Research and Development Codebase

## Install (uv)
1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Create venv

``` sh
uv venv --seed
```

3. Select extra dependencies to sync, see `pyproject.toml` for available extra modules
``` sh
uv sync --extra <extra1> --extra <extra2>
```
or, just install everything

``` sh
uv sync --all-extras --all-groups
```

## Contributing
### Pre-commit hook
Please install pre-commit hook and fix the linter/format error before you commit. A gitlab CI will run for MR to main to enforce the check.
```
uv sync --dev ----inexact
pre-commit install
```
