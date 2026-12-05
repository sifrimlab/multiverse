"""Worker UMAP: scanpy 1.10/1.11 cannot read the csr_array newer pynndescent
returns (`.getnnz`); seen in a real pca run on pbmc10k (9631 cells)."""

from __future__ import annotations

import pytest

from multiverse.worker.io import neighbors_with_fallback


class _Pp:
    def __init__(self, fail_with):
        self.calls, self.fail_with = [], fail_with

    def neighbors(self, adata, **kw):
        self.calls.append(kw)
        if self.fail_with and "transformer" not in kw:
            raise self.fail_with


class _Sc:
    def __init__(self, fail_with=None):
        self.pp = _Pp(fail_with)


def test_falls_back_to_exact_knn_only_for_the_sparse_array_bug() -> None:
    sc = _Sc(AttributeError("'csr_array' object has no attribute 'getnnz'"))
    neighbors_with_fallback(sc, object(), use_rep="X", random_state=0)
    assert sc.pp.calls == [{"use_rep": "X", "random_state": 0},
                           {"use_rep": "X", "random_state": 0, "transformer": "sklearn"}]
    ok = _Sc()
    neighbors_with_fallback(ok, object(), use_rep="X")
    assert ok.pp.calls == [{"use_rep": "X"}]  # the default path is kept when it works
    with pytest.raises(AttributeError, match="other"):
        neighbors_with_fallback(_Sc(AttributeError("other")), object())
