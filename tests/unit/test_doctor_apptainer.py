"""doctor: Apptainer readiness section (static facts + optional SIF probe)."""

from __future__ import annotations

from multiverse.apptainer.probe import Enforceability
from multiverse.doctor.apptainer_probe import apptainer_facts, apptainer_section_rows


def test_missing_binary_blocks_only_when_required(tmp_path) -> None:
    facts = apptainer_facts(tmp_path, which=lambda name: None)
    assert apptainer_section_rows(facts, required=True)[0] == "blocked"
    assert apptainer_section_rows(facts, required=False)[0] == "warning"


def test_probe_results_become_honest_warnings(tmp_path) -> None:
    fake = tmp_path / "apptainer"
    fake.write_text("#!/bin/sh\necho 'apptainer version 1.3.4'\n")
    fake.chmod(0o755)
    caps = Enforceability("1.3.4", False, network_isolation=False, mem_limit=False, gpu=False)
    facts = apptainer_facts(tmp_path / "state", sif=tmp_path / "x.sif",
                            which=lambda n: str(fake) if n in ("apptainer", "squashfuse") else None,
                            prober=lambda *a, **k: caps)
    assert facts["version"] == "apptainer version 1.3.4"
    assert facts["cache_writable"] and facts["sif_mount"] in ("loop", "squashfuse")
    status, rows, summary = apptainer_section_rows(facts, required=True)
    assert status == "warning"
    assert "strict runs are refused" in summary and "never claimed" in summary


def test_doctor_cli_backend_apptainer(tmp_path, monkeypatch, capsys) -> None:
    import json

    from multiverse import cli_entrypoints

    monkeypatch.setenv("PATH", str(tmp_path))  # no apptainer anywhere
    rc = cli_entrypoints.main(["doctor", "--backend", "apptainer", "--json",
                               "--state-root", str(tmp_path / "s"), "--root", str(tmp_path / "store")])
    payload = json.loads(capsys.readouterr().out)
    section = next(s for s in payload["sections"] if s["name"] == "apptainer")
    assert section["status"] == "blocked" and rc == 2
