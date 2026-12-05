"""Move-6 exit-gate tests for the CLI / GUI cutover.

Strategy v2 §6 acceptance:

    * Grep confirms GUI has no Docker client and no direct run-state
      DB writes.
    * The CLI's import graph stays light (the previous runner, which these
      tests also pinned, was removed in 0.3.0).

These tests do NOT spin up Docker — they exercise the import graph. The
end-to-end kernel path is tested in ``test_run_cutover.py``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. GUI has no Docker client
# ---------------------------------------------------------------------------


_GUI_FILES = sorted(
    p for p in (REPO_ROOT / "multiverse").glob("gui*.py") if p.is_file()
)
_FORBIDDEN_DOCKER = re.compile(r"^\s*(?:import|from)\s+docker\b", re.MULTILINE)
_FORBIDDEN_DOCKER_RUNNER = re.compile(
    r"^\s*(?:import|from)\s+multiverse\.runner\b", re.MULTILINE
)


def test_gui_has_no_docker_client() -> None:
    assert _GUI_FILES, "expected to find GUI source files under multiverse/"
    for source in _GUI_FILES:
        text = source.read_text(encoding="utf-8")
        m = _FORBIDDEN_DOCKER.search(text)
        assert m is None, (
            f"GUI file {source.name} must not import the docker SDK; "
            f"found {m.group(0)!r}"
        )


def test_gui_has_no_legacy_runner_imports() -> None:
    for source in _GUI_FILES:
        text = source.read_text(encoding="utf-8")
        m = _FORBIDDEN_DOCKER_RUNNER.search(text)
        assert m is None, (
            f"GUI file {source.name} must not import the removed runner; "
            f"found {m.group(0)!r}"
        )


# ---------------------------------------------------------------------------
# 2. GUI has no direct run-state DB writes
# ---------------------------------------------------------------------------


_DIRECT_RUN_WRITE = re.compile(
    r"(?i)(INSERT|UPDATE|DELETE)\s+(INTO\s+)?runs\b",
)


def test_gui_does_not_write_runs_table_directly() -> None:
    for source in _GUI_FILES:
        text = source.read_text(encoding="utf-8")
        m = _DIRECT_RUN_WRITE.search(text)
        assert m is None, (
            f"GUI file {source.name} must not write to the runs table "
            f"directly; found {m.group(0)!r}"
        )


# ---------------------------------------------------------------------------
# 3. CLI import graph: clean of MLflow / Optuna / Streamlit / Docker SDK
# ---------------------------------------------------------------------------


def test_cli_does_not_eagerly_load_mlflow_optuna_streamlit_docker() -> None:
    import subprocess

    script = (
        "import sys\n"
        "import multiverse.cli_entrypoints, multiverse.cli.commands  # noqa\n"
        "import multiverse.app.run_cmd, multiverse.registration_cli  # noqa\n"
        "for m in ('mlflow', 'optuna', 'streamlit', 'docker'):\n"
        "    if m in sys.modules:\n"
        "        print(m)\n"
        "        raise SystemExit(1)\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0, f"CLI leaked: {result.stdout.strip()!r}\n{result.stderr}"
