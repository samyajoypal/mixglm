#!/bin/bash
# Run in an isolated study root. The default action does not submit.
set -euo pipefail
umask 077
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
action="${1:-prepare}"
case "$action" in prepare|submit) ;; *) exit 2 ;; esac
mkdir -p logs
dir=records/selection
script=experiments/revision/inference_study/selection_study.sbatch
venv/bin/python -B -m experiments.revision.inference_study.selection_study freeze records
if [[ "$action" == submit ]]; then
    if compgen -G "$dir/part-*" >/dev/null || ! mkdir "$dir/submission"; then
        echo "Existing submission or records: inspect Slurm before any retry." >&2
        exit 1
    fi
    count=$(venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["shards"])' "$dir/manifest.json")
    job=$(sbatch --parsable --job-name=mg-support --array="0-$((count-1))%64" "$script" run)
    printf 'Array %s\n' "$job" | tee "$dir/submission/array"
    report=$(sbatch --parsable --job-name=mg-support-report --time=01:00:00 \
        --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes "$script" report)
    printf 'Report %s\n' "$report" | tee "$dir/submission/report"
fi
