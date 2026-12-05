"""APP-LAYER-REDESIGN §4.1 command names + one-release deprecation aliases."""

from __future__ import annotations

from multiverse import cli_entrypoints


def test_new_names_resolve_to_implementations() -> None:
    r = cli_entrypoints._resolve_new_tree
    assert r(["data", "register", "--slug", "x"]) == ["register-dataset", "--slug", "x"]
    assert r(["model", "build", "--slug", "pca"]) == ["models", "build", "--slug", "pca"]
    assert r(["maintain", "gc", "--dry-run"]) == ["gc", "--dry-run"]
    assert r(["eval", "--cohort", "c"]) == ["evaluate", "--cohort", "c"]
    assert r(["init"]) == ["init-db"]
    assert r(["run", "--manifest", "m"]) is None


def test_new_name_runs_without_notice_old_name_warns(tmp_path, capsys) -> None:
    store = ["--store-root", str(tmp_path)]
    assert cli_entrypoints.main(["maintain", "gc", *store]) == 0
    assert "deprecated" not in capsys.readouterr().err
    assert cli_entrypoints.main(["gc", *store]) == 0
    assert "use `multiverse maintain gc`" in capsys.readouterr().err
