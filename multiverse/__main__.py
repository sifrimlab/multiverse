"""``python -m multiverse`` — same as the ``multiverse`` command."""

from .cli_entrypoints import main

raise SystemExit(main())
