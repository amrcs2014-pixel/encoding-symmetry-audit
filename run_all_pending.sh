#!/bin/bash
# Runs or resumes every unfinished step of stages 5 and 6, one after another. Run: bash run_all_pending.sh
# Every step saves as it goes; a step that dies before writing its final file is restarted (at most 15 times).
cd "$(dirname "$0")"
export LOKY_MAX_CPU_COUNT=11         # n_jobs=-2 then gives 10 workers
step() {                             # step <final file> <log> <command...>
  out=$1; log=$2; shift 2; n=0
  while [ ! -f "$out" ] && [ $n -lt 15 ]; do
    n=$((n+1)); echo "== attempt $n $(date)" >> "$log"
    "$@" >> "$log" 2>&1; echo "== exit $? $(date)" >> "$log"; [ -f "$out" ] || sleep 20
  done
  [ -f "$out" ] && echo "OK $out" || { echo "FAILED $out"; exit 1; }
}
step data/uci/info.csv                data/uci/prepare.log       python prepare_uci.py
step results/stage6_uci_across.csv    results/stage6_uci.log     bash -c "python run_stage6_uci.py && python analyse_stage6.py"
step results/stage5_ids_dt_gaps.csv   results/stage5_ids_dt.log  python run_stage5_tasks_ids.py clf2
