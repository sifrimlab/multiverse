"""Docs-as-tests (DEVELOPMENT-STRATEGY S4/M4): every `multiverse ...` command line
in README.md and docs/ names a real command and only real flags."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SURFACE = json.loads((Path(__file__).with_name("cli_surface.json")).read_text())
# ADRs are append-only historical records, not instructions.
DOCS = [REPO / "README.md", *sorted(p for p in (REPO / "docs").glob("**/*.md") if "adr" not in p.parts)]
LINE = re.compile(r"(?:uv run |^|\s)multiverse ([a-z][a-z0-9-]*)((?: [a-z][a-z0-9-]*)?)([^`|\n]*)")


def _code(doc: Path):
    """(line_no, code text): fenced-block lines and inline `code` spans only."""
    fenced = False
    for n, line in enumerate(doc.read_text().splitlines(), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            yield n, line
        else:
            for span in re.findall(r"`([^`]+)`", line):
                yield n, span


def _commands():
    for doc in DOCS:
        for n, code in _code(doc):
            for m in LINE.finditer(code):
                yield doc.relative_to(REPO), n, m.group(1), m.group(2).strip(), m.group(3)


def _resolve(cmd: str, sub: str):
    for key in (f"{cmd} {sub}".strip(), cmd):
        if key in SURFACE:
            return key
    if not sub and any(k.startswith(cmd + " ") for k in SURFACE):
        return cmd  # a command group named on its own, e.g. `multiverse hpc`
    return None


CASES = list(_commands())


def test_docs_mention_commands() -> None:
    assert len(CASES) > 20


@pytest.mark.parametrize("doc,line,cmd,sub,rest", CASES,
                         ids=[f"{d}:{n}" for d, n, *_ in CASES])
def test_documented_command_exists(doc, line, cmd, sub, rest) -> None:
    key = _resolve(cmd, sub)
    assert key is not None, f"{doc}:{line}: `multiverse {cmd} {sub}` is not a command"
    flags = set(re.findall(r"(?<![\w-])--[a-z0-9][a-z0-9-]*", rest))
    known = set(SURFACE.get(key, [])) or {f for k, v in SURFACE.items() if k.startswith(key + " ") for f in v}
    unknown = flags - known
    assert not unknown, f"{doc}:{line}: `multiverse {key}` has no {sorted(unknown)}"
