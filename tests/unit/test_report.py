"""M4.5 comparison report: replicates grouped, n=1 stamped, comparability split."""

from __future__ import annotations

import json

import pytest
from pathlib import Path

from multiverse import cli_entrypoints
from multiverse.app import report
from multiverse.artifact import ProducedAt
from tests.unit.test_payload_digest import _manifest, _result_artifacts, _write

AT = ProducedAt(wall="2020-01-01T00:00:00Z", monotonic_ns=1, tz="UTC", mvd_boot_id="b")


def _bundle(tmp_path, name, model, *, digest="sha256:" + "a" * 64, rep=0, params=None):
    m = _manifest(physical_attempt_id=name, produced_at=AT, owner_token=name,
                  artifacts=_result_artifacts())
    m.dataset_fingerprint = {"slug": "pbmc", "n_obs": 4, "content_digest": digest}
    b = _write(tmp_path, name, m)
    (b / "job_spec.json").write_text(json.dumps({
        "model_name": model, "replicate_index": rep,
        "hyperparameters": {model: params or {"k": 1}}}))
    return b


def test_groups_replicates_and_stamps_single_runs(tmp_path) -> None:
    members = [
        (_bundle(tmp_path, "a0", "mofa", rep=0), {"bio": {"ari": 0.5}}),
        (_bundle(tmp_path, "a1", "mofa", rep=1), {"bio": {"ari": 0.7}}),
        (_bundle(tmp_path, "b0", "pca"), {"bio": {"ari": 0.4}, "flag": True}),
        (_bundle(tmp_path, "c0", "pca", digest="sha256:" + "f" * 64), {"bio": {"ari": 0.9}}),
    ]
    tables = report.build(members)
    assert len(tables) == 2  # different dataset bytes never share a table
    main = next(cells for title, cells in tables.items() if "aaaa" in title)
    by = {c.model: c for c in main}
    mean, sd, n = by["mofa"].stat("bio.ari")
    assert (round(mean, 6), round(sd, 6), n) == (0.6, 0.141421, 2)
    assert by["pca"].stat("bio.ari") == (0.4, None, 1)
    text = report.render_text(tables)
    assert "0.6000 ± 0.1414  [n=2]" in text and report.N1 in text
    csv_text = report.to_csv(tables)
    assert "pca" in csv_text and report.N1 in csv_text and "flag" not in csv_text
    tex = report.to_latex(tables)
    assert r"\toprule" in tex and r"$^\dagger$" in tex and r"bio.ari" in tex
    assert r"$\pm$" in tex and "single run: no uncertainty estimate" in tex


def test_cli_reads_latest_launch(tmp_path, capsys) -> None:
    from multiverse.evaluation.cohort import write_latest_launch
    from multiverse.evaluation.result import MemberResult, write_member_result

    out = tmp_path / "out"
    b = _bundle(tmp_path, "a0", "mofa")
    write_latest_launch(output_dir=out, launch_id="L1", created_at="now")
    write_member_result(output_dir=out, launch_id="L1", result=MemberResult(
        member_id="m1", status="done", artifact_dir=str(b), metrics={"ari": 0.5}))
    write_member_result(output_dir=out, launch_id="L1", result=MemberResult(
        member_id="m2", status="evaluation_failed"))
    csv_file, tex_file = tmp_path / "r.csv", tmp_path / "r.tex"
    assert cli_entrypoints.main(["report", "--output", str(out), "--csv", str(csv_file),
                                 "--latex", str(tex_file)]) == 0
    assert "mofa" in capsys.readouterr().out
    assert csv_file.read_text().count("\n") == 2 and r"\begin{table}" in tex_file.read_text()
    assert cli_entrypoints.main(["report", "--output", str(tmp_path / "none")]) == 2


def test_permutation_and_holm_are_exact_and_conservative() -> None:
    # Fully separated groups of 3: the most extreme of C(6,3)=20 relabelings,
    # two-sided -> 2/20.
    assert report.permutation_p([1.0, 1.1, 1.2], [5.0, 5.1, 5.2]) == pytest.approx(0.1)
    assert report.permutation_p([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0
    assert report.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_compare_labels_noise_and_untestable(tmp_path) -> None:
    def cells(model, scores, rep_prefix):
        return [(_bundle(tmp_path, f"{rep_prefix}{i}", model, rep=i), {"ari": s})
                for i, s in enumerate(scores)]

    members = (cells("a", [0.10, 0.11, 0.12, 0.13, 0.14], "a")
               + cells("b", [0.90, 0.91, 0.92, 0.93, 0.94], "b")
               + cells("c", [0.5], "c"))
    tables = report.build(members)
    [cells_] = tables.values()
    comps = {(c.a, c.b): c for c in report.compare(cells_)}
    ab = comps[("a", "b")]
    assert ab.delta == pytest.approx(0.8) and ab.p_holm < 0.05 and ab.note.startswith("difference")
    assert comps[("a", "c")].p is None and "not testable" in comps[("a", "c")].note
    text = report.render_comparisons(tables)
    assert "b − a = +0.8000" in text and "unpaired permutation, Holm" in text
