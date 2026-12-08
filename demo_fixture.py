"""Sanitized offline demo fixture for Phase 1.

Based on verified public GitHub issue:
https://github.com/pallets/flask/issues/4989
Title: "Add a file mode parameter to flask.Config.from_file()"
Repository: pallets/flask

All data is strictly sanitized and contains no credentials or sensitive tokens.
"""

from __future__ import annotations

DEMO_ISSUE_URL = "https://github.com/pallets/flask/issues/4989"

DEMO_ISSUE_DATA = {
    "owner": "pallets",
    "repo": "flask",
    "number": 4989,
    "title": "Add a file mode parameter to flask.Config.from_file()",
    "body": (
        "When using flask.Config.from_file to load a TOML file with tomllib.load, "
        "it fails because tomllib expects a binary file, but Config.from_file opens "
        "the file in text mode ('r') by default.\n\n"
        "Adding a `mode` parameter (e.g. `mode='t'` default, allowing `mode='b'`) "
        "would allow loading binary config formats cleanly."
    ),
    "state": "closed",
    "html_url": "https://github.com/pallets/flask/issues/4989",
    "labels": ["enhancement"],
    "assignees": [],
}

DEMO_REPO_META = {
    "owner": "pallets",
    "repo": "flask",
    "description": "The Python micro framework for building web applications.",
    "language": "Python",
    "stars": 66000,
    "license": "BSD-3-Clause",
    "default_branch": "main",
    "pushed_at": "2026-11-01T12:00:00Z",
}

DEMO_README = """# Flask

Flask is a lightweight WSGI web application framework. It is designed to make
getting started quick and easy, with the ability to scale up to complex applications.

## Installation

Install using pip:
```bash
pip install flask
```

## Contributing & Testing

Run tests using pytest:
```bash
pytest
```
"""

DEMO_CONTRIBUTING = """# Contributing to Flask

Thank you for contributing to Flask!

## Pull Requests

1. Fork the repository and create a branch from `main`.
2. Install test dependencies: `pip install -e .[dev]`.
3. Add a unit test in `tests/` covering your change.
4. Run `pytest` to make sure all tests pass.
5. Create a pull request referencing the issue number.
"""

DEMO_REPO_FILES = [
    "pyproject.toml",
    "README.md",
    "CONTRIBUTING.md",
    "src/flask/__init__.py",
    "src/flask/app.py",
    "src/flask/config.py",
    "src/flask/blueprints.py",
    "src/flask/testing.py",
    "tests/conftest.py",
    "tests/test_app.py",
    "tests/test_config.py",
    "tests/test_basic.py",
]

DEMO_FILE_CONTENTS = {
    "src/flask/config.py": '''"""Flask configuration handling."""

from typing import Any, Callable

class Config(dict):
    """Works exactly like a dict but provides ways to fill it from files or objects."""

    def from_file(
        self,
        filename: str,
        load: Callable[[Any], dict],
        silent: bool = False,
    ) -> bool:
        """Update the values in the config from a file that is loaded
        using the ``load`` parameter.

        :param filename: The path to the data file.
        :param load: The loader function (e.g. json.load or tomllib.load).
        :param silent: Set to ``True`` to fail silently if the file does not exist.
        :return: ``True`` if the file could be loaded.
        """
        try:
            with open(filename) as f:
                obj = load(f)
        except OSError as e:
            if silent:
                return False
            e.strerror = f"Unable to load configuration file ({e.strerror})"
            raise
        return self.from_mapping(obj)
''',
    "tests/test_config.py": '''"""Tests for Flask configuration handling."""

from flask import Flask

def test_config_from_file_json(tmp_path):
    app = Flask(__name__)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"TEST_KEY": "text_val"}')
    import json
    app.config.from_file(str(cfg_file), load=json.load)
    assert app.config["TEST_KEY"] == "text_val"
''',
}

DEMO_EXISTING_PRS = {
    "total_open_prs": 1,
    "related_prs": [
        {
            "number": 4992,
            "title": "Add a file mode parameter to Config.from_file()",
            "url": "https://github.com/pallets/flask/pull/4992",
        }
    ],
    "issue_mentioned_in_pr": True,
}

DEMO_PROVENANCE = (
    "DEMO DATA (Offline Fixture): Sanitized snapshot based on public issue "
    "https://github.com/pallets/flask/issues/4989. Zero network or LLM calls were made; "
    "proposed diff and plan are representative fixture outputs and runtime tests are NOT RUN."
)

DEMO_PROPOSED_DIFF = """diff --git a/src/flask/config.py b/src/flask/config.py
--- a/src/flask/config.py
+++ b/src/flask/config.py
@@ -10,17 +10,19 @@ class Config(dict):
         filename: str,
         load: Callable[[Any], dict],
         silent: bool = False,
+        text: bool = True,
     ) -> bool:
         \"\"\"Update the values in the config from a file that is loaded
         using the ``load`` parameter.
 
         :param filename: The path to the data file.
         :param load: The loader function (e.g. json.load or tomllib.load).
         :param silent: Set to ``True`` to fail silently if the file does not exist.
+        :param text: Open the file in text or binary mode.
         :return: ``True`` if the file could be loaded.
         \"\"\"
         try:
-            with open(filename) as f:
+            with open(filename, "r" if text else "rb") as f:
                 obj = load(f)
         except OSError as e:
             if silent:
"""

DEMO_FINAL_REPORT = {
    "demo_mode": True,
    "provenance": DEMO_PROVENANCE,
    "summary": (
        "Flask's `Config.from_file()` opens configuration files in text mode (`'r'`) by default. "
        "Modern configuration formats such as TOML (via Python 3.11+ `tomllib.load`) require "
        "binary mode (`'rb'`). This enhancement adds a `text: bool = True` parameter "
        "allowing callers to load binary files without errors."
    ),
    "difficulty": "easy",
    "difficulty_reasons": [
        "Localized change inside a single configuration utility method in `src/flask/config.py`.",
        "Existing unit test patterns are available in `tests/test_config.py`.",
        "Well-scoped enhancement with minimal architectural surface area.",
    ],
    "uncertainty_note": (
        "Fixture estimate only; actual parameter naming (`text` vs `mode`) and edge cases "
        "such as encoding or typing annotations depend on maintainer review."
    ),
    "likely_files": [
        {
            "path": "src/flask/config.py",
            "reason": "Contains `Config.from_file()`, where the `open()` call mode is determined.",
            "evidence_level": "VERIFIED",
        },
        {
            "path": "tests/test_config.py",
            "reason": "Houses configuration tests where new tests for binary file loading should be added.",
            "evidence_level": "VERIFIED",
        },
    ],
    "steps": [
        "1. Fork `pallets/flask` and create a topic branch from `main` (e.g. `git checkout -b config-file-mode`).",
        "2. Inspect `src/flask/config.py` around `Config.from_file` to review current `open()` file handling.",
        "3. Add the `text: bool = True` parameter with backward-compatible default (`'r'` when True, `'rb'` when False).",
        "4. Update `tests/test_config.py` to add tests for text mode and binary mode config loading using `tmp_path`.",
        "5. Run the test suite with `pytest tests/test_config.py` locally to verify the fix passes.",
        "6. Commit changes with a conventional commit message and open a Pull Request referencing issue #4989.",
    ],
    "proposed_diff": DEMO_PROPOSED_DIFF,
    "pr_title": "feat(config): add text/binary mode parameter to Config.from_file()",
    "pr_description": (
        "## Summary\n"
        "Addresses #4989. Adds support for loading binary configuration files (e.g., TOML with tomllib) "
        "by introducing a `text: bool = True` parameter to `Config.from_file()`.\n\n"
        "## Changes\n"
        "- In `src/flask/config.py`: Add `text: bool = True` parameter to `Config.from_file`.\n"
        "- In `tests/test_config.py`: Add test cases for binary and text file loading.\n\n"
        "## Verification\n"
        "- Offline demo fixture: runtime tests NOT RUN."
    ),
    "evidence_labels": {
        "src/flask/config.py": "VERIFIED",
        "tests/test_config.py": "VERIFIED",
        "backward_compatibility": "AI HYPOTHESIS",
        "local_execution": "NOT VERIFIED",
    },
    "test_results": "NOT RUN",
    "warnings": [
        "This issue is closed (addressed via PR #4992).",
        "There are 1 open PRs that may address this issue (#4992).",
    ],
}
