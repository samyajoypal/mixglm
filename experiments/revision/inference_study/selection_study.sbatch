#!/bin/bash
#SBATCH --account=RPTU-SCALE-HET
#SBATCH --partition=skylake-96
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A-%a.log
#SBATCH --error=logs/%x-%A-%a.err
set -euo pipefail
umask 077
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
runner=(venv/bin/python -B -m experiments.revision.inference_study.selection_study)
case "${1:?run or report}" in
    run) exec "${runner[@]}" run records --index "${SLURM_ARRAY_TASK_ID:?}" ;;
    report) exec "${runner[@]}" report records ;;
    *) exit 2 ;;
esac
