#!/bin/sh
set -e

# Docker (compose): the store is /data/mlflow.db, served on 0.0.0.0:5000.
# Apptainer shares the host network, so the GUI passes HOST/PORT (127.0.0.1
# and a free port) and DB_PATH/ARTIFACT_ROOT where the store lives on the host.
DATA_DIR="${DATA_DIR:-/data}"
DB_PATH="${DB_PATH:-$DATA_DIR/mlflow.db}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$DATA_DIR/artifacts}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5000}"
mkdir -p "$ARTIFACT_ROOT"

# WAL mode is a persistent DB property: set it once here so all subsequent
# connections (MLflow's SQLAlchemy pool included) inherit it. Not on network
# filesystems (Lustre, NFS): WAL needs shared memory that they do not give.
if [ "${SQLITE_WAL:-1}" = "1" ]; then
DB_PATH="$DB_PATH" python3 - <<'PYEOF'
import os, sqlite3
conn = sqlite3.connect(os.environ["DB_PATH"])
conn.execute("PRAGMA journal_mode=WAL")
conn.execute("PRAGMA synchronous=NORMAL")
conn.commit()
conn.close()
PYEOF
fi

exec mlflow server \
    --backend-store-uri "sqlite:///$DB_PATH" \
    --serve-artifacts \
    --artifacts-destination "$ARTIFACT_ROOT" \
    --host "$HOST" \
    --port "$PORT"
