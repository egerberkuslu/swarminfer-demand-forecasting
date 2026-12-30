#!/usr/bin/env bash
# Launch a step of stage C1 or C2 of REV1 in the registered environment (as run_stage.sh does for stage D).
# Usage: run_c.sh <valb|test|analyze-c1|c2|analyze-c2> [workers] [fm-workers]
#   valb        REV1_STAGE=valb     stage_c1.py   (val-B of the pool; refuses if out/c1/test holds any file)
#   test        REV1_STAGE=test     stage_c1.py   (commit gate; refuses unless valb passed the K3 check of 5.6)
#   analyze-c1  REV1_STAGE=test     analyze_c1.py (refuses before the test step has finished)
#   c2          REV1_STAGE=dev-test stage_c2.py   (rev1_lib has no stage name for C2; dev-test is its descriptive gate)
#   analyze-c2  REV1_STAGE=dev-test stage_c2.py --analyze
# PYTHONPATH is emptied because ROS paths on this machine break imports. Start, end and exit code are logged.
set -u
cd "$(dirname "$0")"
step="${1:?usage: run_c.sh <valb|test|analyze-c1|c2|analyze-c2> [workers] [fm-workers]}"
w="${2:-3}"; fw="${3:-3}"
PY=../../../../.tsfm-venv/bin/python
case "$step" in
  valb)       stage=valb;     cmd=("$PY" stage_c1.py --workers "$w" --fm-workers "$fw") ;;
  test)       stage=test;     cmd=("$PY" stage_c1.py --workers "$w" --fm-workers "$fw") ;;
  analyze-c1) stage=test;     cmd=("$PY" analyze_c1.py) ;;
  c2)         stage=dev-test; cmd=("$PY" stage_c2.py --workers "$w" --fm-workers "$fw") ;;
  analyze-c2) stage=dev-test; cmd=("$PY" stage_c2.py --analyze) ;;
  *) echo "unknown step $step" >&2; exit 2 ;;
esac
export REV1_STAGE="$stage" PYTHONPATH=
echo "=== $(date -Is) start $step (REV1_STAGE=$stage) workers=$w fm-workers=$fw commit=$(git rev-parse --short HEAD) ==="
# Kernel-enforced memory cap for the run and its workers (see run_stage.sh).
systemd-run --user --scope -q -p MemoryMax="${REV1_MEM_MAX:-30G}" -p MemorySwapMax=1G "${cmd[@]}"
rc=$?
echo "=== $(date -Is) end $step exit=$rc ==="
exit $rc
