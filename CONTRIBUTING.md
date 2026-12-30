# Contributing to RuneOCR

Thanks for helping. By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
Report security problems privately, as described in [SECURITY.md](SECURITY.md).

## Set up

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/samueljayasingh/runeocr.git
cd runeocr
uv sync
uv run python scripts/download_weights.py
```

## Before you open a pull request

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

- For anything large, open an issue first so we can agree on the approach.
- Keep each pull request to one change, and add or update tests for it.
- Write commit messages in the [Conventional Commits](https://www.conventionalcommits.org) style, such as
  `fix: handle empty pages`.
- Keep the credit and license notices on any code copied from another project.
- Never commit tokens, model weights or private documents.

`main` needs passing checks and a review from the maintainer before a pull request can be merged.

## License

Contributions are accepted under the [Apache License 2.0](LICENSE).
