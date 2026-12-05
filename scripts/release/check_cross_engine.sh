#!/usr/bin/env bash
# ADR 0002 / ADR 0004 Q6 — one model, two engines, same science.
#
# Runs the same contract-v2 job on Docker and on Apptainer (SIF built from the
# same local Docker image) and requires equal payload digests: the bundles'
# scientific outputs are byte-identical across engines. Run from the repo root:
#
#   scripts/release/check_cross_engine.sh DATASET.h5mu MODEL_DIR
#
# Nightly CI: tiny.h5mu + tests/fixtures/store/models/toy (image built first).
set -euo pipefail
DATA=$(realpath "${1:?usage: $0 DATASET.h5mu MODEL_DIR}")
MODEL_DIR=${2:?usage: $0 DATASET.h5mu MODEL_DIR}
MODEL=$(basename "$MODEL_DIR")
WORK=$(mktemp -d "${TMPDIR:-/tmp}/mvr-xengine-XXXXXX")
trap 'echo "work dir kept for inspection: $WORK"' EXIT

IMAGE=$(uv run python -c "import yaml;print(yaml.safe_load(open('$MODEL_DIR/model.yaml'))['runtime']['image'])")
docker image inspect "$IMAGE" >/dev/null
apptainer build -F "$WORK/$MODEL.sif" "docker-daemon://$IMAGE"
N_OBS=$(uv run python -c "from multiverse.catalog.fingerprint import obs_count; print(obs_count('$DATA'))")
DATA_DIGEST=$(uv run python -c "from multiverse.canonical import blob_digest; print(blob_digest(open('$DATA','rb').read()))")

digest() {  # $1 = backend
  cat > "$WORK/$1.yaml" <<YAML
schema_version: 2
experiment: xengine
global_seed: 7
backend: $1
jobs:
  - dataset: {slug: xe, path: $DATA, n_obs: $N_OBS, content_digest: "$DATA_DIGEST"}
    model: {slug: $MODEL, image: "$IMAGE", sif_path: "$WORK/$MODEL.sif",
            contract_version: 2.0.0, contract_status: v2-provisional}
YAML
  uv run multiverse run --manifest "$WORK/$1.yaml" --output "$WORK/$1" --backend "$1" \
    --accept-degraded --no-build >&2
  BUNDLE=$(find "$WORK/$1" -path '*attempt-*' -name artifact_manifest.json -printf '%h\n' | head -1)
  uv run multiverse verify "$BUNDLE" | sed -n 's/^payload digest: //p'
}
D1=$(digest docker)
D2=$(digest apptainer)
echo "docker    payload $D1"
echo "apptainer payload $D2"
[ -n "$D1" ] && [ "$D1" = "$D2" ] || { echo "CROSS-ENGINE MISMATCH"; exit 1; }
echo "CROSS-ENGINE OK: identical payload on Docker and Apptainer"
