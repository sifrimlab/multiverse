"""M4.2 environment-capture wrapper: the generated model passes `dev --run`."""

from __future__ import annotations

import pytest

from multiverse import cli_entrypoints
from multiverse.app.devkit import check

SCRIPT = '''
import h5py, numpy as np

def embed(input_path, params, seed):
    with h5py.File(input_path, "r") as f:
        n = f["obs/_index"].shape[0]
    return np.random.default_rng(seed).random((n, int(params.get("k", 3))))
'''


def test_wrapped_script_is_conformant(tmp_path, capsys) -> None:
    script = tmp_path / "my_method.py"
    script.write_text(SCRIPT)
    req = tmp_path / "requirements.txt"
    req.write_text("numpy\nh5py\n")
    out = tmp_path / "models" / "my-method"
    assert cli_entrypoints.main(["model", "wrap", "--script", str(script), "--env", str(req),
                                 "--name", "MyMethod", "-o", str(out)]) == 0
    assert "multiverse dev" in capsys.readouterr().out
    r = check(out, run=True, timeout=120)
    assert r.ok, r.render()
    assert (out / "Dockerfile").read_text().startswith("# Generated")
    assert "contract_version: 2.0.0" in (out / "model.yaml").read_text()
    # Refuses to overwrite and to wrap a script without embed().
    assert cli_entrypoints.main(["model", "wrap", "--script", str(script), "--env", str(req),
                                 "--name", "MyMethod", "-o", str(out)]) == 2
    bad = tmp_path / "bad.py"
    bad.write_text("def train(): pass\n")
    assert cli_entrypoints.main(["model", "wrap", "--script", str(bad), "--env", str(req),
                                 "--name", "X", "-o", str(tmp_path / "x")]) == 2


def test_conda_environment_selects_micromamba(tmp_path) -> None:
    from multiverse.app.wrap import wrap

    script = tmp_path / "m.py"
    script.write_text(SCRIPT)
    env = tmp_path / "environment.yml"
    env.write_text("dependencies: [numpy]\n")
    out = wrap(script=script, env_file=env, out_dir=tmp_path / "m", name="M")
    assert "micromamba" in (out / "Dockerfile").read_text() and (out / "environment.yml").exists()
    with pytest.raises(ValueError):
        wrap(script=script, env_file=tmp_path / "deps.cfg", out_dir=tmp_path / "n", name="N")
