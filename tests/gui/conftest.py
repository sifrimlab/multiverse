"""Keep the Streamlit AppTests hermetic.

The catalog's "import your legacy registries" note looks for a pre-M1
``multiverse_state.db`` in the checkout (``state_paths.legacy_db_search_locations``).
A developer's real checkout may hold one, which would make these tests depend
on the machine they run on; here the search sees no legacy location.
"""

import pytest


@pytest.fixture(autouse=True)
def _no_host_legacy_db(monkeypatch):
    from multiverse import state_paths

    monkeypatch.setattr(state_paths, "legacy_db_search_locations", lambda: [])


@pytest.fixture(autouse=True)
def _docker_host(gui_host_docker):
    """No host probing for the runtime switch (see ``tests/conftest.py``)."""
