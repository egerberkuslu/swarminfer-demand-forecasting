#!/usr/bin/env bash
# Launch a step of the held-out round R (DEVIATIONS_REV1.md A2) in the registered environment, as run_c.sh does for C1.
# Usage: run_r.sh <valb|test|smoke|plan> [workers] [fm-workers]
#   valb   REV1_STAGE=valb   stage_r.py  (val-B of the pool; refuses if out/r/test holds any file or if the pool file,
#                                         DEVIATIONS_REV1.md and the round's code are not committed and in origin/main)
#   test   REV1_STAGE=test   stage_r.py  (commit gate; refuses unless valb completed and the K4 check of 5.6 passed)
#   smoke  REV1_STAGE=smoke  stage_r.py --smoke  (two pool series, train and val-A only, into out/r_smoke)
#   plan   stage_r.py --plan (window grid and job counts from the time stamps; reads no value)
# Exit code 3 of valb or test: forecast jobs failed twice (D15); run the same step again (finished jobs are skipped).
# PYTHONPATH is emptied because ROS paths on this machine break imports. Start, end and exit code are logged.
set -u
cd "$(dirname "$0")"
step="${1:?usage: run_r.sh <valb|test|smoke|plan> [workers] [fm-workers]}"
w="${2:-3}"; fw="${3:-3}"
PY=../../../../.tsfm-venv/bin/python
case "$step" in
  valb)  stage=valb;  cmd=("$PY" stage_r.py --workers "$w" --fm-workers "$fw") ;;
  test)  stage=test;  cmd=("$PY" stage_r.py --workers "$w" --fm-workers "$fw") ;;
  smoke) stage=smoke; cmd=("$PY" stage_r.py --smoke --workers "$w" --fm-workers "$fw") ;;
  plan)  stage=-;     cmd=("$PY" stage_r.py --plan) ;;
  *) echo "unknown step $step" >&2; exit 2 ;;
esac
export REV1_STAGE="$stage" PYTHONPATH=
echo "=== $(date -Is) start round R $step (REV1_STAGE=$stage) workers=$w fm-workers=$fw commit=$(git rev-parse --short HEAD) ==="
# Kernel-enforced memory cap for the run and its workers (see run_stage.sh).
systemd-run --user --scope -q -p MemoryMax="${REV1_MEM_MAX:-30G}" -p MemorySwapMax=1G "${cmd[@]}"
rc=$?
echo "=== $(date -Is) end round R $step exit=$rc ==="
exit $rc
