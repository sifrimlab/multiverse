"""Tests for H3: multiverse build-sif command."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml


def _write_manifest(path, with_docker=True, with_apptainer=False, with_def_file=False):
    """Write a minimal model.yaml to path."""
    data = {
        "name": "PCA",
        "version": "1.0.0",
        "supported_omics": ["rna"],
        "contract_version": "1.0.0",
    }
    if with_docker:
        data["runtime"] = {"image": "pca:1.0.0"}
        data["build"] = {"context": ".", "dockerfile": "Dockerfile"}
    if with_apptainer or with_def_file:
        data["apptainer"] = {
            "sif_path": None,
            "gpu_required": False,
        }
        if with_def_file:
            data["apptainer"]["def_file"] = "Singularity.def"
            data["apptainer"]["build_from"] = "def_file"
    Path(path).write_text(yaml.dump(data), encoding="utf-8")


def _model_dir(tmp_path):
    d = tmp_path / "pca"
    d.mkdir()
    return d


def test_preflight_no_apptainer(tmp_path):
    manifest = tmp_path / "model.yaml"
    _write_manifest(manifest)
    with patch("shutil.which", return_value=None):
        from multiverse.cli_entrypoints import build_sif_main

        rc = build_sif_main(["--slug", "pca", "--manifest", str(manifest)])
    assert rc != 0


def test_preflight_docker_image_missing(tmp_path):
    manifest = tmp_path / "model.yaml"
    _write_manifest(manifest, with_docker=True)
    with (
        patch("shutil.which", return_value="/usr/bin/apptainer"),
        patch("subprocess.run", return_value=MagicMock(returncode=1)),
        patch("subprocess.Popen"),
    ):
        from multiverse.cli_entrypoints import build_sif_main

        rc = build_sif_main(
            ["--slug", "pca", "--manifest", str(manifest), "--method", "docker-daemon"]
        )
    assert rc != 0


def test_output_dir_respected(tmp_path):
    tmp_path = _model_dir(tmp_path)  # slug = directory name, as registration derives it
    manifest = tmp_path / "model.yaml"
    _write_manifest(manifest, with_docker=True)
    custom_out = tmp_path / "my_sifs"

    mock_proc = MagicMock()
    mock_proc.stdout = iter(["Build output line\n"])
    mock_proc.returncode = 0
    mock_proc.wait = MagicMock()

    with (
        patch("shutil.which", return_value="/usr/bin/apptainer"),
        patch("subprocess.run", return_value=MagicMock(returncode=0)),
        patch("subprocess.Popen", return_value=mock_proc),
    ):
        from multiverse.cli_entrypoints import build_sif_main

        rc = build_sif_main(
            [
                "--slug",
                "pca",
                "--manifest",
                str(manifest),
                "--output-dir",
                str(custom_out),
                "--method",
                "docker-daemon",
                "--state-root",
                str(tmp_path.parent / "state"),
            ]
        )
    assert rc == 0
    # Registered from the manifest on the way, then the SIF bound in the catalog
    # (degraded: a docker-daemon build has no built_from, ADR 0002).
    from multiverse.catalog import CatalogLog

    [model] = CatalogLog(tmp_path.parent / "state").models()
    assert model.slug == "pca" and "my_sifs" in model.sif_path and model.sif_degraded


def test_model_yaml_unchanged_after_build(tmp_path):
    tmp_path = _model_dir(tmp_path)  # slug = directory name, as registration derives it
    manifest = tmp_path / "model.yaml"
    _write_manifest(manifest, with_docker=True)
    original_content = manifest.read_text()

    mock_proc = MagicMock()
    mock_proc.stdout = iter([])
    mock_proc.returncode = 0
    mock_proc.wait = MagicMock()

    with (
        patch("shutil.which", return_value="/usr/bin/apptainer"),
        patch("subprocess.run", return_value=MagicMock(returncode=0)),
        patch("subprocess.Popen", return_value=mock_proc),
    ):
        from multiverse.cli_entrypoints import build_sif_main

        build_sif_main(
            [
                "--slug",
                "pca",
                "--manifest",
                str(manifest),
                "--method",
                "docker-daemon",
                "--state-root",
                str(tmp_path.parent / "state"),
            ]
        )

    assert manifest.read_text() == original_content


def test_def_file_method_uses_def_path(tmp_path, capsys):
    tmp_path = _model_dir(tmp_path)  # slug = directory name, as registration derives it
    manifest = tmp_path / "model.yaml"
    _write_manifest(manifest, with_docker=False, with_def_file=True)
    # Create the def file
    def_file = tmp_path / "Singularity.def"
    def_file.write_text(
        "Bootstrap: docker\nFrom: ubuntu:22.04\n%runscript\nexec bash\n"
    )

    mock_proc = MagicMock()
    mock_proc.stdout = iter([])
    mock_proc.returncode = 0
    mock_proc.wait = MagicMock()

    captured_cmd = []

    def capture_popen(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return mock_proc

    with (
        patch("shutil.which", return_value="/usr/bin/apptainer"),
        patch("subprocess.Popen", side_effect=capture_popen),
    ):
        from multiverse.cli_entrypoints import build_sif_main

        rc = build_sif_main(
            [
                "--slug",
                "pca",
                "--manifest",
                str(manifest),
                "--method",
                "def-file",
                "--state-root",
                str(tmp_path.parent / "state"),
            ]
        )
    assert rc == 0
    assert str(def_file) in captured_cmd
    # ADR 0002: a floating-base .def build has no derivation evidence.
    assert "no derivation evidence" in capsys.readouterr().err


def test_default_method_honors_apptainer_build_from(tmp_path):
    tmp_path = _model_dir(tmp_path)  # slug = directory name, as registration derives it
    manifest = tmp_path / "model.yaml"
    _write_manifest(manifest, with_docker=True, with_def_file=True)
    def_file = tmp_path / "Singularity.def"
    def_file.write_text("Bootstrap: docker\nFrom: ubuntu:22.04\n")

    mock_proc = MagicMock()
    mock_proc.stdout = iter([])
    mock_proc.returncode = 0
    captured_cmd = []

    def capture_popen(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return mock_proc

    with (
        patch("shutil.which", return_value="/usr/bin/apptainer"),
        patch("subprocess.run") as docker_probe,
        patch("subprocess.Popen", side_effect=capture_popen),
    ):
        from multiverse.cli_entrypoints import build_sif_main

        rc = build_sif_main(
            [
                "--slug",
                "pca",
                "--manifest",
                str(manifest),
                "--output-dir",
                str(tmp_path / "out"),
                "--state-root",
                str(tmp_path.parent / "state"),
            ]
        )

    assert rc == 0
    assert str(def_file.resolve()) in captured_cmd
    docker_probe.assert_not_called()


def test_def_builds_run_from_the_checkout_with_a_cache_off_home(tmp_path, monkeypatch):
    """`%files` paths are checkout-relative (`store/models/...`), and the
    default image cache ($HOME/.apptainer) overflows HPC home quotas: the
    build runs from the def file's checkout and caches under the state root
    unless the user chose a cache."""
    from multiverse.cli_entrypoints import _sif_build_env

    repo = tmp_path / "repo"
    (repo / "store" / "models" / "m" / "container").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("")
    d = repo / "store" / "models" / "m" / "container" / "Singularity.def"
    d.write_text("Bootstrap: docker\n")
    monkeypatch.delenv("APPTAINER_CACHEDIR", raising=False)
    monkeypatch.delenv("SINGULARITY_CACHEDIR", raising=False)
    monkeypatch.chdir(tmp_path)
    env, cwd = _sif_build_env(tmp_path / "state", ["apptainer", "build", "o.sif", str(d)])
    assert cwd == str(repo.resolve())
    assert env["APPTAINER_CACHEDIR"] == str(tmp_path / "state" / "cache" / "apptainer")
    monkeypatch.setenv("APPTAINER_CACHEDIR", "/mine")
    env, cwd = _sif_build_env(tmp_path / "state", ["apptainer", "build", "o.sif",
                                                   "docker-daemon://x:1"])
    assert env["APPTAINER_CACHEDIR"] == "/mine" and cwd is None


def test_relative_state_root_and_output_dir_are_made_absolute(tmp_path, monkeypatch):
    """The build runs from the def file's checkout, so relative paths given
    by the caller must not be resolved against it (review finding)."""
    tmp_path = _model_dir(tmp_path)
    manifest = tmp_path / "model.yaml"
    _write_manifest(manifest, with_docker=False, with_def_file=True)
    (tmp_path / "Singularity.def").write_text("Bootstrap: docker\nFrom: ubuntu:22.04\n")
    (tmp_path / "pyproject.toml").write_text("")  # the def's "checkout"
    caller = tmp_path.parent / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.delenv("APPTAINER_CACHEDIR", raising=False)
    monkeypatch.delenv("SINGULARITY_CACHEDIR", raising=False)
    seen = {}
    proc = MagicMock(stdout=iter([]), returncode=0)

    def popen(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return proc

    with (patch("shutil.which", return_value="/usr/bin/apptainer"),
          patch("subprocess.Popen", side_effect=popen)):
        from multiverse.cli_entrypoints import build_sif_main

        assert build_sif_main(["--slug", tmp_path.name, "--manifest", str(manifest),
                               "--method", "def-file", "--state-root", "st",
                               "--output-dir", "out"]) == 0
    assert seen["cwd"] == str(tmp_path.resolve())
    out = Path(seen["cmd"][-2])
    assert out.parent == caller / "out" and out.name.startswith(f"{tmp_path.name}-")
    assert seen["env"]["APPTAINER_CACHEDIR"] == str(caller / "st" / "cache" / "apptainer")


def test_sif_dir_env_moves_the_default_output(tmp_path, monkeypatch):
    """SIFs are GBs each; MULTIVERSE_SIF_DIR keeps them off a small quota."""
    tmp_path = _model_dir(tmp_path)
    manifest = tmp_path / "model.yaml"
    _write_manifest(manifest, with_docker=True)
    monkeypatch.setenv("MULTIVERSE_SIF_DIR", str(tmp_path / "scratch-sifs"))

    mock_proc = MagicMock()
    mock_proc.stdout = iter(["Build output line\n"])
    mock_proc.returncode = 0
    mock_proc.wait = MagicMock()
    with (
        patch("shutil.which", return_value="/usr/bin/apptainer"),
        patch("subprocess.run", return_value=MagicMock(returncode=0)),
        patch("subprocess.Popen", return_value=mock_proc),
    ):
        from multiverse.cli_entrypoints import build_sif_main

        rc = build_sif_main(["--slug", "pca", "--manifest", str(manifest), "--method",
                             "docker-daemon", "--state-root", str(tmp_path.parent / "state")])
    assert rc == 0
    from multiverse.catalog import CatalogLog

    [model] = CatalogLog(tmp_path.parent / "state").models()
    assert model.sif_path.startswith(str((tmp_path / "scratch-sifs").resolve()))
    assert not (tmp_path.parent / "state" / "sif").exists()
