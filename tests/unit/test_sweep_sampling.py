"""multiverse.sweep: parameter sampling and metric extraction (ported from the
retired runner.tuner tests)."""


import pytest


def test_missing_dotted_key_prunes_trial():
    from multiverse.sweep import _extract_metric

    optuna = pytest.importorskip("optuna")
    with pytest.raises(optuna.TrialPruned):
        _extract_metric({"outer": {}}, "outer.missing")


def test_nested_numeric_metric_resolves():
    from multiverse.sweep import _extract_metric

    pytest.importorskip("optuna")
    assert _extract_metric({"outer": {"score": 0.4}}, "outer.score") == 0.4




class _RecordingTrial:
    """Minimal Optuna-trial stand-in that records suggest_* call kwargs.

    ``_sample_param`` only delegates to the trial's suggest_* methods, so we can
    exercise its distribution routing without a real Optuna study.
    """

    def __init__(self):
        self.calls = []

    def suggest_int(self, name, low, high, **kwargs):
        self.calls.append(("int", name, low, high, kwargs))
        return low

    def suggest_float(self, name, low, high, **kwargs):
        self.calls.append(("float", name, low, high, kwargs))
        return low

    def suggest_categorical(self, name, choices):
        self.calls.append(("categorical", name, choices))
        return choices[0]


def test_sample_param_float_routes_to_suggest_float_with_log():
    # GUI float sweep widget emits {"type": "float", ..., "log": bool}; the
    # tuner must accept it (Bug 2 compatibility), not raise.
    from multiverse.sweep import _sample_param

    trial = _RecordingTrial()
    _sample_param(trial, "lr", {"type": "float", "low": 1e-4, "high": 1e-1, "log": True})

    assert trial.calls == [("float", "lr", 1e-4, 1e-1, {"log": True})]


def test_sample_param_float_linear_passes_log_false():
    from multiverse.sweep import _sample_param

    trial = _RecordingTrial()
    _sample_param(trial, "dropout", {"type": "float", "low": 0.0, "high": 0.5})

    assert trial.calls == [("float", "dropout", 0.0, 0.5, {"log": False})]


def test_sample_param_int_log_omits_step():
    # Optuna forbids a custom step together with log=True, so the log path must
    # pass log=True and omit step entirely.
    from multiverse.sweep import _sample_param

    trial = _RecordingTrial()
    _sample_param(trial, "n", {"type": "int", "low": 2, "high": 64, "log": True})

    assert trial.calls == [("int", "n", 2, 64, {"log": True})]


def test_sample_param_int_linear_uses_step():
    from multiverse.sweep import _sample_param

    trial = _RecordingTrial()
    _sample_param(trial, "k", {"type": "int", "low": 2, "high": 8})

    assert trial.calls == [("int", "k", 2, 8, {"step": 1})]


def test_sample_param_rejects_unknown_type():
    from multiverse.sweep import _sample_param

    with pytest.raises(ValueError):
        _sample_param(_RecordingTrial(), "x", {"type": "mystery"})

