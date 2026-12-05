"""SPEC-01 conformance: independent vectors, negative cases, frozen fixtures.

Fixture corpus: ``spec/fixtures/spec01.json``. Regenerate only with a spec
version bump:

    uv run python -m tests.unit.test_canonical_spec01 --update
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from multiverse import canonical as c

FIXTURES = Path(__file__).resolve().parents[2] / "spec" / "fixtures" / "spec01.json"

D = lambda ch: "sha256:" + ch * 64  # noqa: E731
CPU = c.hardware_class(isa_level="x86-64-v3")
GPU = c.hardware_class(
    isa_level="x86-64-v3",
    gpu={"model": "NVIDIA A100-SXM4-80GB", "driver": "550.54.15", "cuda_rt": "12.4"},
    gpu_count=2,
)


# ---------------------------------------------------------------- independent


def test_hkdf_rfc5869_test_case_1() -> None:
    ikm = bytes.fromhex("0b" * 22)
    salt = bytes.fromhex("000102030405060708090a0b0c")
    info = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
    prk = c.hkdf_extract(salt, ikm)
    assert prk.hex() == "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
    assert c.hkdf_expand(prk, info, 42).hex() == (
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
    )


def test_jcs_bytes_hand_checked() -> None:
    doc = {"b": [1, "x\né"], "a": None, "A": True, "_": {"z": -3, "y": "0.1"}}
    assert c.jcs(doc) == '{"A":true,"_":{"y":"0.1","z":-3},"a":null,"b":[1,"x\\né"]}'.encode()
    assert c.jcs("\x01") == b'"\\u0001"'


@pytest.mark.parametrize(
    "lexeme,canonical",
    [
        ("0.10", "0.1"), ("0.1", "0.1"), ("1e-1", "0.1"), ("1E-8", "0.00000001"),
        ("1.0", "1"), ("1", "1"), ("-0.0", "0"), ("+2.50", "2.5"), (".5", "0.5"),
        ("007.5000", "7.5"), ("1.5e3", "1500"), ("-12.34e-1", "-1.234"), ("0", "0"),
    ],
)
def test_canonical_decimal(lexeme: str, canonical: str) -> None:
    assert c.canonical_decimal(lexeme) == canonical
    assert c.is_canonical_decimal(canonical)


def test_integer_and_decimal_one_stay_distinct() -> None:
    assert c.json_digest({"x": 1}) != c.json_digest({"x": "1"})


def test_learning_rate_changes_job_id_not_stratum_key() -> None:
    base = dict(task_type=D("a"), dataset=D("b"), split=D("c"), model=D("d"), replicate_index=0)
    j1 = c.job_id(hyperparameters={"batch_size": 32, "learning_rate": "0.001"}, **base)
    j2 = c.job_id(hyperparameters={"batch_size": 32, "learning_rate": "0.01"}, **base)
    assert j1 != j2
    s = lambda: c.stratum_key(image=D("d"), task_type=D("a"), hardware=CPU,  # noqa: E731
                              det_relevant_hparams={"batch_size": 32})
    assert s() == s()


def test_replicates_get_distinct_seeds() -> None:
    base = dict(task_type=D("a"), dataset=D("b"), split=D("c"), model=D("d"), hyperparameters={})
    seeds = [c.derive_seeds(7, c.job_id(replicate_index=i, **base)) for i in range(3)]
    assert len({s["numpy"] for s in seeds}) == 3
    assert all(s["pythonhashseed"] < 2**32 and s["torch"] < 2**63 for s in seeds)


def test_assets_order_independent() -> None:
    base = dict(task_type=D("a"), dataset=D("b"), split=D("c"), model=D("d"),
                hyperparameters={}, replicate_index=0)
    a = [{"name": "w", "digest": D("e")}, {"name": "tok", "digest": D("f")}]
    assert c.job_id(assets=a, **base) == c.job_id(assets=a[::-1], **base)


def test_tree_digest_ignores_mode_and_order(tmp_path) -> None:
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "y.txt").write_bytes(b"y")
    (tmp_path / "a.txt").write_bytes(b"a")
    first = c.tree_digest(tmp_path)
    os.chmod(tmp_path / "a.txt", 0o600)
    assert c.tree_digest(tmp_path) == first


# ---------------------------------------------------------------- negative (§10.4)


def _base_job(**over):
    kw = dict(task_type=D("a"), dataset=D("b"), split=D("c"), model=D("d"),
              hyperparameters={}, replicate_index=0)
    kw.update(over)
    return kw


@pytest.mark.parametrize(
    "fn",
    [
        lambda: c.jcs({"clé": 1}),                                   # non-ASCII key
        lambda: c.jcs({"lr": 0.001}),                                # float-typed as number
        lambda: c.jcs({"x": 1.0}),                                   # non-integer JSON number
        lambda: c.jcs({"x": 2**53}),                                 # out of safe range
        lambda: c.jcs({"x": float("nan")}),
        lambda: c.canonical_decimal("1e"),
        lambda: c.canonical_decimal(0.1),                            # authored as float
        lambda: c.job_id(**_base_job(replicate_index=None)),         # missing replicate index
        lambda: c.job_id(**_base_job(assets=[{"name": "w", "digest": D("e")},
                                             {"name": "w", "digest": D("f")}])),
        lambda: c.job_id(**_base_job(model="sha256:ABC")),
        lambda: c.hardware_class(isa_level="x86-64-v3", gpu=None, gpu_count=1),
        lambda: c.eval_input_key(evaluator=D("1"), prediction=D("2"), task_type=D("3"),
                                 hardware=CPU, reference="null"),
        lambda: c.eval_input_key(evaluator=D("1"), prediction=D("2"), task_type=D("3"),
                                 hardware=CPU),                      # omitted reference
        lambda: c.eval_input_key(evaluator=D("1"), prediction=D("2"), task_type=D("3"),
                                 hardware=CPU, reference=None, metric="auc"),
        lambda: c.derive_seeds(-1, D("a")),
    ],
)
def test_negative_cases_rejected(fn) -> None:
    with pytest.raises(c.SpecError):
        fn()


def test_canonical_decimal_never_emits_exponent() -> None:
    assert "e" not in c.canonical_decimal("1e-20").lower()


def test_tree_rejects_symlink_and_casefold_collision(tmp_path) -> None:
    t1 = tmp_path / "t1"
    t1.mkdir()
    (t1 / "a").write_bytes(b"")
    (t1 / "link").symlink_to(t1 / "a")
    with pytest.raises(c.SpecError):
        c.tree_digest(t1)
    t2 = tmp_path / "t2"
    t2.mkdir()
    (t2 / "Data.csv").write_bytes(b"1")
    if (t2 / "data.csv").exists():  # case-insensitive FS: cannot build the case
        pytest.skip("case-insensitive filesystem")
    (t2 / "data.csv").write_bytes(b"2")
    with pytest.raises(c.SpecError):
        c.tree_digest(t2)


def test_tree_rejects_empty_directory(tmp_path) -> None:
    (tmp_path / "f").write_bytes(b"x")
    (tmp_path / "empty").mkdir()
    with pytest.raises(c.SpecError):
        c.tree_digest(tmp_path)


# ---------------------------------------------------------------- frozen corpus


def corpus() -> dict:
    """Positive fixtures: inputs and every derived value (§10.1–10.3)."""
    hp = {"batch_size": 32, "learning_rate": c.canonical_decimal("1e-3")}
    job = dict(task_type=D("a"), dataset=D("b"), split=D("c"), model=D("d"),
               assets=[{"name": "weights", "digest": D("e")}],
               hyperparameters=hp, replicate_index=0)
    jid = c.job_id(**job)
    job_spec = c.json_digest({"v": 1, "job_id": jid, "seeds": c.seed_table_doc(c.derive_seeds(7, jid)),
                              "threads": {"omp": 4}})
    return {
        "spec": "SPEC-01 draft 0.2",
        "jcs": {"input": {"b": [1, "x"], "a": None, "A": True}, "bytes":
                c.jcs({"b": [1, "x"], "a": None, "A": True}).decode()},
        "decimals": {s: c.canonical_decimal(s) for s in ["0.10", "1e-1", "1.0", "-0.0", "1E-8"]},
        "blob_digest": {"input_utf8": "multiverse", "digest": c.blob_digest(b"multiverse")},
        "seed_table_negative": NEGATIVE_SEED_TABLES,
        "appendix_a": {
            "job": job, "global_seed": 7, "job_id": jid,
            "seeds": c.derive_seeds(7, jid),
            "hardware_class": {"cpu_only": CPU, "gpu": GPU},
            "model_input_key": {
                "cpu_only": c.model_input_key(job_id=jid, job_spec=job_spec, hardware=CPU),
                "gpu": c.model_input_key(job_id=jid, job_spec=job_spec, hardware=GPU),
                "job_spec_digest": job_spec,
            },
            "eval_input_key_null_reference": c.eval_input_key(
                evaluator=D("1"), prediction=D("2"), task_type=D("a"), hardware=CPU,
                reference=None),
            "stratum_key": c.stratum_key(image=D("d"), task_type=D("a"), hardware=CPU,
                                         det_relevant_hparams={"batch_size": 32}),
        },
    }


def test_raw_seed_table_is_not_identity_bearing() -> None:
    seeds = c.derive_seeds(7, D("a"))
    with pytest.raises(c.SpecError):  # 64-bit seeds overflow the safe range
        c.jcs({"seeds": seeds})
    assert all(c.is_canonical_decimal(v) for v in c.seed_table_doc(seeds).values())


NEGATIVE_SEED_TABLES = {
    "json_number": {"pythonhashseed": 1, "python_random": "2", "numpy": "3", "torch": "4", "generic": "5"},
    "leading_zero": {"pythonhashseed": "01", "python_random": "2", "numpy": "3", "torch": "4", "generic": "5"},
    "exponent": {"pythonhashseed": "1e3", "python_random": "2", "numpy": "3", "torch": "4", "generic": "5"},
    "too_wide": {"pythonhashseed": str(2**32), "python_random": "2", "numpy": "3", "torch": "4", "generic": "5"},
    "torch_mask": {"pythonhashseed": "1", "python_random": "2", "numpy": "3", "torch": str(2**63), "generic": "5"},
    "missing_consumer": {"pythonhashseed": "1", "python_random": "2", "numpy": "3", "torch": "4"},
}


def test_seed_table_round_trips_exactly() -> None:
    seeds = c.derive_seeds(7, D("a"))
    assert c.parse_seed_table(c.seed_table_doc(seeds)) == seeds


@pytest.mark.parametrize("name", sorted(NEGATIVE_SEED_TABLES))
def test_seed_table_negative_fixtures(name) -> None:
    with pytest.raises(c.SpecError):
        c.parse_seed_table(NEGATIVE_SEED_TABLES[name])
    assert json.loads(FIXTURES.read_text())["seed_table_negative"][name] == NEGATIVE_SEED_TABLES[name]


def test_frozen_fixture_corpus() -> None:
    assert json.loads(FIXTURES.read_text()) == corpus()


if __name__ == "__main__":
    if "--update" in sys.argv:
        FIXTURES.parent.mkdir(parents=True, exist_ok=True)
        FIXTURES.write_text(json.dumps(corpus(), indent=2, sort_keys=True) + "\n")
        print(f"wrote {FIXTURES}")
