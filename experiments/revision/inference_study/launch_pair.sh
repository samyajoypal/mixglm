#!/bin/bash
# From the dedicated Phase 2 root. No scheduler action unless explicitly requested.
set -euo pipefail
umask 077
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pair="${1:?gamma_lognormal or poisson_nb2}"
case "$pair" in
    gamma_lognormal) name=mg-gamma-boot ;;
    poisson_nb2) name=mg-nb2-boot ;;
    *) exit 2 ;;
esac
action="${2:-prepare}"
case "$action" in prepare|submit) ;; *) exit 2 ;; esac
mkdir -p logs
script=experiments/revision/inference_study/pair_study.sbatch
venv/bin/python -B -m experiments.revision.inference_study.pair_study freeze records "$pair"
if [[ "$action" == submit ]]; then
    dir="records/$pair"
    if compgen -G "$dir/part-*" >/dev/null || ! mkdir "$dir/submission"; then
        echo "Existing submission or records: inspect Slurm and retry only incomplete shards." >&2
        exit 1
    fi
    count=$(venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["shards"])' "$dir/manifest.json")
    job=$(sbatch --parsable --job-name="$name" --array="0-$((count-1))%30" "$script" run "$pair")
    echo "Array $job"
    sbatch --job-name="$name-report" --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes \
        --time=01:00:00 "$script" report "$pair"
fi
