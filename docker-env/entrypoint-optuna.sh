#!/bin/sh
set -e

# Docker (compose): /data/optuna.db on 0.0.0.0:8080. Apptainer: the GUI
# passes DB_PATH (the study storage on the host), HOST and PORT.
DATA_DIR="${DATA_DIR:-/data}"
DB_PATH="${DB_PATH:-$DATA_DIR/optuna.db}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"

# Bootstrap the DB with Optuna's own schema so the dashboard can open it
# with skip_table_creation=True even before any study has been created.
DB_PATH="$DB_PATH" python3 - <<'PYEOF'
import os
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
optuna.storages.RDBStorage(f"sqlite:///{os.environ['DB_PATH']}")
PYEOF

exec optuna-dashboard "sqlite:///$DB_PATH" --host "$HOST" --port "$PORT"
