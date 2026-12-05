#!/usr/bin/env bash
# ADR 0004 Q6 — scripted manual check, once per release, by whoever holds the
# cluster allocation (e.g. VSC Genius/wICE). It is the M3 exit and the trigger
# for deleting the previous runner (Q7).
#
#   scripts/release/check_slurm_equivalence.sh MANIFEST.v2.yaml /shared/workdir \
#       --partition batch --account lp_xxx --time-minutes 60 --mem-gb 16 [--accept-degraded]
#
# Runs the SAME manifest via the local reference adapter (on this login node,
# inside your interactive allocation if the site requires one) and via Slurm,
# then asserts every job's payload digest is identical.
set -euo pipefail
MANIFEST=${1:?manifest}; WORK=${2:?shared workdir}; shift 2
# Run-semantics flags must reach BOTH halves (a degraded image is refused by
# strict mode, so a local half without --accept-degraded fails while Slurm
# runs); scheduler resources (--partition, --account, ...) go to Slurm only.
BOTH=(); SLURM=()
for arg in "$@"; do
  case "$arg" in
    --accept-degraded) BOTH+=("$arg") ;;
    *) SLURM+=("$arg") ;;
  esac
done
uv run multiverse hpc submit "$MANIFEST" --workdir "$WORK/local" --scheduler local-batch \
  ${BOTH[@]+"${BOTH[@]}"}
uv run multiverse hpc submit "$MANIFEST" --workdir "$WORK/slurm" --scheduler slurm --experimental \
  ${BOTH[@]+"${BOTH[@]}"} ${SLURM[@]+"${SLURM[@]}"}
uv run python - "$WORK" <<'PY'
import sys, time
from pathlib import Path
from multiverse.app import hpc
from multiverse.artifact.payload import payload_digest
work = Path(sys.argv[1])
print("waiting for Slurm jobs...")
while any("pending" in r for r in hpc.collect_all(work / "slurm")):
    time.sleep(60)
def digests(sub):
    out = {}
    for r in hpc.collect_all(work / sub):
        assert r.get("succeeded"), r
        assert r.get("disagreement") is None, r
        name = Path(r["handle"]["workspace"]).name
        out[name] = payload_digest(Path(r["snapshot"]["artifact_dir"]))
    return out
local, slurm = digests("local"), digests("slurm")
assert local == slurm, {"local": local, "slurm": slurm}
print(f"EQUIVALENT: {len(local)} job(s), identical payload digests local vs Slurm")
PY
