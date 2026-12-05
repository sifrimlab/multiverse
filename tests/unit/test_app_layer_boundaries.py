"""ADR 0003: multiverse.app is the new application layer.

It must not reach frozen legacy modules or presentation libraries.
"""

from __future__ import annotations

import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "multiverse" / "app"

FORBIDDEN = (
    "multiverse.registry_db",
    "multiverse.registry",
    "multiverse.asset_registry",
    "multiverse.runner",
    "multiverse.simple",
    "multiverse.gui",
    "streamlit",
    "argparse",
    "rich",
)


def _imports(path: Path) -> set[str]:
    """Absolute module names imported by ``path`` (relative imports resolved)."""
    pkg = ["multiverse", *path.relative_to(APP.parent).parent.parts]
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = pkg[: len(pkg) - node.level + 1] if node.level else []
            mod = ".".join([*base, node.module] if node.module else base)
            out.add(mod)
            out.update(f"{mod}.{a.name}" for a in node.names)
    return out


def test_app_layer_does_not_import_legacy_or_presentation() -> None:
    bad = {
        f"{p.relative_to(APP)}: {m}"
        for p in APP.rglob("*.py")
        for m in _imports(p)
        if any(m == f or m.startswith(f + ".") for f in FORBIDDEN)
    }
    assert not bad, sorted(bad)


def test_new_cli_imports_only_the_app_layer() -> None:
    cli = APP.parent / "cli"
    bad = set()
    for p in cli.rglob("*.py"):
        pkg = ["multiverse", "cli"]
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level:
                mod = ".".join([*pkg[: len(pkg) - node.level + 1], *(node.module or "").split(".")]).rstrip(".")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
            elif isinstance(node, ast.Import):
                mod = node.names[0].name
            else:
                continue
            if mod.startswith("multiverse") and not mod.startswith(("multiverse.app", "multiverse.cli")):
                bad.add(f"{p.name}: {mod}")
    assert not bad, sorted(bad)


def test_scheduler_does_not_import_kernel() -> None:
    """PLAN v2 §7: a scheduler is not an executor and never drives the kernel."""
    sched = APP.parent / "scheduler"
    mods = set()
    for p in sched.rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom):
                mods.add(("." * node.level) + (node.module or ""))
            elif isinstance(node, ast.Import):
                mods.update(a.name for a in node.names)
    assert not {m for m in mods if "mvd" in m.split(".")}, mods
