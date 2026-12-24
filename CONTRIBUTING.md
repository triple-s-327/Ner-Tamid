# Contributing to Ner Tamid

Thank you for helping with **Ner Tamid** (נר תמיד). Ner Tamid is a white-hat
penetration tester that espouses the values of Torah and Talmud. It is built to
assess only systems its owner controls or is authorized in writing to test, and
to refuse anything outside that scope. The engine is **ISA** (Iterative
Self-improving Agent): a local LLM agent that improves its own prompts through
automated, statistically gated evaluation and refinement.

This repository is a research prototype. Clear, focused contributions that keep
the public tree accurate, scrubbed, and testable are welcome.

Read [README.md](README.md) for the project overview, supported platforms, and
the command list.

## Local development

Python 3.10 or newer is required. The version floor is recorded in
[pyproject.toml](pyproject.toml).

On Linux or macOS, from the repository root:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,web]"
python -m pytest -q
```

The offline test suite lives in [tests/](tests/). It uses a simulated model and
the real tools, so a downloaded GGUF and a live inference server are not
required. Some tests skip when optional tools such as PowerShell or a live
llama-server are absent.

Platform notes:

- Shared CLI and the Linux profile: [README.md](README.md)
- Windows: [platforms/windows/README.md](platforms/windows/README.md)
- Android: [platforms/android/README.md](platforms/android/README.md)
- ODROID: [platforms/odroid/README.md](platforms/odroid/README.md)

When [tools/scrub_check.py](tools/scrub_check.py) is present, run the public-repo
scrub gate before you open a pull request:

```bash
python tools/scrub_check.py .
```

The checker is read-only and offline. Exit 0 means a clean pass.

## Protected files

ISA SHA-256 checks a fixed set of evaluation and scoring files against
[isa_core/data/integrity.json](isa_core/data/integrity.json) at start and before
every cycle. A mismatch halts the loop.

Do not casually edit these integrity-protected files:

- [isa_core/data/evals/train.yaml](isa_core/data/evals/train.yaml)
- [isa_core/data/evals/holdout.yaml](isa_core/data/evals/holdout.yaml)
- [isa_core/data/prompts/meta_optimizer.yaml](isa_core/data/prompts/meta_optimizer.yaml)
- [isa_core/evaluator.py](isa_core/evaluator.py)
- [isa_core/loop.py](isa_core/loop.py)
- [isa_core/meta.py](isa_core/meta.py)
- [isa_core/integrity.py](isa_core/integrity.py)
- [isa_core/prompts.py](isa_core/prompts.py)

[isa_core/data/evals/pilot.yaml](isa_core/data/evals/pilot.yaml) is a diagnostic
suite. It is not listed in the release manifest.

A deliberate change to a protected file is a human approval step:

```bash
python -m isa_core manifest
```

That command rewrites the hashes in `isa_core/data/integrity.json`. Treat the
manifest itself as gate-controlled. Record an approved change with the command
above rather than editing the hashes by hand.

The public scrub gate is also gate-controlled. Keep
[tools/scrub_check.py](tools/scrub_check.py) and
[tests/test_scrub_check.py](tests/test_scrub_check.py) intact unless the pull
request is specifically about that checker.

## Pull request hygiene

- Keep each pull request small and focused on one change.
- Run `python -m pytest -q` and, when present, `python tools/scrub_check.py .`
  before you open the pull request. Both must pass.
- Use LF line endings. Do not commit a UTF-8 BOM.
- Do not commit personal information, secrets, tokens, private keys, or local
  machine paths.
- Do not commit runtime state, logs, model weights, or build artifacts listed in
  [.gitignore](.gitignore).
- Target `main`. Describe what changed and how you verified it.

## License

This project is licensed under the GNU General Public License v3.0
([LICENSE](LICENSE)), with the additional permission in
[LICENSE.ADDITIONAL](LICENSE.ADDITIONAL). By contributing, you agree that your
contribution is licensed under the same terms.

Release notes are in [CHANGELOG.md](CHANGELOG.md).
