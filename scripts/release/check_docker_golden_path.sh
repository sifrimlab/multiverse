#!/usr/bin/env bash
# ADR 0004 Q6 — release-blocking check for v0.3.0 on a real Docker workstation.
#
# Proves the cutover on real Docker: a built-in model image runs under the
# contract-v2 layout (/run/job_spec.json, /input/eval/data.h5mu) WITHOUT being
# rebuilt, promotes, and verifies. Run from the repository root:
#
#   scripts/release/check_docker_golden_path.sh /path/to/processed.h5mu [model-slug | model-dir]
#
# Nightly CI runs it on the committed fixture store:
#   ... tests/fixtures/store/datasets/tiny/tiny.h5mu tests/fixtures/store/models/toy
#
# Use an image built before the cutover if you have one (that is the claim
# under test); otherwise `make build-<slug>` first.
set -euo pipefail
DATA=$(realpath "${1:?usage: $0 DATASET.h5mu [model-slug]}")
MODEL=${2:-pca}
if [ -d "$MODEL" ]; then MODEL_YAML="$MODEL/model.yaml"; MODEL=$(basename "$MODEL")
else MODEL_YAML="store/models/$MODEL/model.yaml"; fi
WORK=$(mktemp -d "${TMPDIR:-/tmp}/mvr-golden-XXXXXX")
trap 'echo "work dir kept for inspection: $WORK"' EXIT

docker info >/dev/null
IMAGE=$(uv run python -c "import yaml;print(yaml.safe_load(open('$MODEL_YAML'))['runtime']['image'])")
docker image inspect "$IMAGE" >/dev/null || { echo "image $IMAGE missing: make build-$MODEL"; exit 2; }
N_OBS=$(uv run python -c "from multiverse.catalog.fingerprint import obs_count; print(obs_count('$DATA'))")
DATA_DIGEST=$(uv run python -c "from multiverse.canonical import blob_digest; print(blob_digest(open('$DATA','rb').read()))")

cat > "$WORK/manifest.yaml" <<YAML
schema_version: 2
experiment: golden-path
global_seed: 7
jobs:
  - dataset: {slug: golden, path: $DATA, n_obs: $N_OBS, content_digest: "$DATA_DIGEST"}
    model: {slug: $MODEL, image: "$IMAGE", contract_version: 2.0.0, contract_status: v2-provisional}
YAML

uv run multiverse run --manifest "$WORK/manifest.yaml" --output "$WORK/out" --no-build
BUNDLE=$(find "$WORK/out" -path '*attempt-*' -name artifact_manifest.json -printf '%h\n' | head -1)
uv run multiverse verify "$BUNDLE"
uv run python - "$BUNDLE" <<'PY'
import json, sys
from pathlib import Path
from multiverse.artifact import read_manifest
b = Path(sys.argv[1])
env = read_manifest(b).runtime_environment
assert env["contract"]["layout"] == "v2", env["contract"]
assert json.loads((b / "job_spec.json").read_text())["contract_version"].startswith("2")
print("GOLDEN PATH OK: contract v2 layout, promoted, verified")
PY
