"""R0 characterization: the CLI flag surface users and scripts depend on.

Every command (and every flag of every command) recorded in
``cli_surface.json`` must stay reachable through the ``multiverse`` entry
point until APP-LAYER-REDESIGN R4 maps it onto the new command tree. A flag
may disappear only by editing the golden file in the same PR that ships its
replacement (or its documented deprecation alias).

Regenerate after an intentional change:

    uv run python -m tests.characterization.test_cli_surface --update
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

GOLDEN = Path(__file__).with_name("cli_surface.json")

COMMANDS = [
    "run", "register-dataset", "preprocess-dataset", "register-model",
    "init-db", "models", "models register", "models build",
    "migrate-asset-registry", "doctor", "rebuild-index", "gc", "mlflow-sync",
    "evaluate", "migrate-state-dir", "build-sif",
    "manifest", "manifest convert", "manifest plan", "manifest template", "migrate",
    "daemon start", "daemon status", "runs submit", "runs list", "runs show", "runs cancel", "runs hide",
    "run-local", "hpc submit", "hpc collect", "catalog list", "catalog verify", "catalog fingerprint",
    "data register", "data preprocess", "model register", "model build", "model build-sif",
    "maintain gc", "maintain rebuild-index", "maintain mlflow-sync", "eval", "init",
    "verify", "bundle export", "bundle import", "dev", "report", "model wrap",
]


def _flags(command: str) -> list[str]:
    from multiverse import cli_entrypoints

    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            cli_entrypoints.main([*command.split(), "--help"])
        except SystemExit:
            pass
    return sorted(set(re.findall(r"--[a-z0-9][a-z0-9-]*", out.getvalue())))


def surface() -> dict[str, list[str]]:
    return {c: _flags(c) for c in COMMANDS}


def test_cli_surface_matches_golden() -> None:
    golden = json.loads(GOLDEN.read_text())
    current = surface()
    missing = {
        cmd: sorted(set(flags) - set(current.get(cmd, [])))
        for cmd, flags in golden.items()
        if set(flags) - set(current.get(cmd, []))
    }
    assert not missing, f"CLI capability lost (see R0 parity rules): {missing}"
    assert current == golden, "CLI surface grew; regenerate the golden file with --update"


if __name__ == "__main__":
    if "--update" in sys.argv:
        GOLDEN.write_text(json.dumps(surface(), indent=2) + "\n")
        print(f"wrote {GOLDEN}")
