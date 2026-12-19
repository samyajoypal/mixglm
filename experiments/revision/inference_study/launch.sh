#!/bin/bash
# Run from the staged repository root; the default action only freezes the plan.
set -euo pipefail
umask 077
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
group="${1:?focus, extension or selection}"
action="${2:-prepare}"
case "$group" in
    focus|extension|selection) ;;
    *) exit 2 ;;
esac
mkdir -p logs
runner=(venv/bin/python -B -m experiments.revision.inference_study.run)
worker=experiments/revision/inference_study/worker.sbatch
case "$action" in
    pilot)
        "${runner[@]}" freeze records "$group" --pilot
        sbatch --job-name="mg-$group-pilot" "$worker" "$group" --pilot ;;
    prepare) "${runner[@]}" freeze records "$group" ;;
    submit)
        "${runner[@]}" freeze records "$group"
        count=$(venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["shards"])' "records/$group/manifest.json")
        sbatch --job-name="mg-$group" --array="0-$((count-1))%30" "$worker" "$group" ;;
    *) exit 2 ;;
esac
