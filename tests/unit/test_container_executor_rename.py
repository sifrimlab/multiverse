"""PLAN v2 Phase 0 — the executor rename is a no-behaviour-change alias.

``MvdDockerExecutor`` became ``MvdContainerExecutor`` once it was recognised
as engine-agnostic (it drives Docker or Apptainer through the same
``ContainerEngine`` seam). The old name must keep resolving to the exact same
class so existing wiring and call sites are untouched.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.control_plane


def test_new_name_is_exported_from_package() -> None:
    from multiverse.mvd import MvdContainerExecutor

    assert MvdContainerExecutor.__name__ == "MvdContainerExecutor"


def test_old_name_is_the_same_class_from_package() -> None:
    from multiverse.mvd import MvdContainerExecutor, MvdDockerExecutor

    assert MvdDockerExecutor is MvdContainerExecutor


def test_old_name_is_the_same_class_from_module() -> None:
    from multiverse.mvd.docker_executor import (MvdContainerExecutor,
                                                MvdDockerExecutor)

    assert MvdDockerExecutor is MvdContainerExecutor


def test_executor_name_attribute_unchanged() -> None:
    """The reported executor identity (Kernel.health) must not change."""
    from multiverse.mvd import MvdContainerExecutor

    # Dataclass field default — the identity surfaced by the kernel health verb.
    assert MvdContainerExecutor.name == "mvd-docker"
