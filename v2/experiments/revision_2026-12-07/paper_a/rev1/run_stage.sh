#!/usr/bin/env bash
# Launch one stage of REV1 in the registered environment. Usage: run_stage.sh <dev-val|dev-test> [workers] [fm-workers]
# The stage name becomes REV1_STAGE; PYTHONPATH is emptied because ROS paths on this machine break imports.
set -u
cd "$(dirname "$0")"
stage="$1"; w="${2:-3}"; fw="${3:-3}"
export REV1_STAGE="$stage" PYTHONPATH=
echo "=== $(date -Is) start $stage workers=$w fm-workers=$fw commit=$(git rev-parse --short HEAD) ==="
# Memory cap enforced by the kernel for this run and all its workers: if the run exceeds it, only its own processes are
# killed (the runner retries the job) and the machine stays up. Added after the out-of-memory crash of 8 December.
systemd-run --user --scope -q -p MemoryMax="${REV1_MEM_MAX:-30G}" -p MemorySwapMax=1G \
  ../../../../.tsfm-venv/bin/python stage_dev.py --workers "$w" --fm-workers "$fw"
rc=$?
echo "=== $(date -Is) end $stage exit=$rc ==="
exit $rc
