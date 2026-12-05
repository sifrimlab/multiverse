"""M0: one composition root, real platform provenance."""

from __future__ import annotations

import re
from importlib import metadata
from pathlib import Path

import pytest

from multiverse.app.compose import build_kernel
from multiverse.docker_supervisor.client import InMemoryContainerEngine
from multiverse.version import PLATFORM_VERSION, git_commit

PKG = Path(__file__).resolve().parents[2] / "multiverse"


def test_platform_version_is_package_metadata() -> None:
    assert PLATFORM_VERSION == metadata.version("multiverse")
    assert "mvd" not in PLATFORM_VERSION


def test_git_commit_env_override(monkeypatch) -> None:
    git_commit.cache_clear()
    monkeypatch.setenv("MULTIVERSE_GIT_COMMIT", "abc123")
    try:
        assert git_commit() == "abc123"
    finally:
        git_commit.cache_clear()


@pytest.mark.parametrize("backend", ["docker", "apptainer"])
def test_build_kernel_stamps_platform_provenance(tmp_path, backend) -> None:
    engine = InMemoryContainerEngine()
    kernel = build_kernel(
        backend=backend, state_root=tmp_path, accept_degraded=True, engine=engine
    )
    executor = kernel._executor
    assert executor.mvd_version == PLATFORM_VERSION
    assert executor.git_commit == git_commit()
    assert executor.journal is kernel._journal


def test_build_kernel_rejects_unknown_backend(tmp_path) -> None:
    with pytest.raises(ValueError):
        build_kernel(backend="k8s", state_root=tmp_path, accept_degraded=True)
    with pytest.raises(ValueError):  # Slurm runs are frozen jobs (`hpc submit`) since 0.3.0
        build_kernel(backend="slurm", state_root=tmp_path, accept_degraded=True)


def test_executors_are_constructed_only_in_the_composition_root() -> None:
    pattern = re.compile(r"\b(MvdContainerExecutor|MvdDockerExecutor)\(")
    offenders = [
        str(p.relative_to(PKG))
        for p in PKG.rglob("*.py")
        if p != PKG / "app" / "compose.py" and pattern.search(p.read_text())
    ]
    assert offenders == []


def test_no_hardcoded_platform_version() -> None:
    offenders = [
        str(p.relative_to(PKG))
        for p in PKG.rglob("*.py")
        if re.search(r"0\.1\.0-(mvd|simple)", p.read_text())
    ]
    assert offenders == []
