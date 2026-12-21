#!/bin/bash
#SBATCH --account=RPTU-SCALE-HET
#SBATCH --partition=epyc-768
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/setup-%A-%a.log
#SBATCH --error=logs/setup-%A-%a.err
set -euo pipefail
umask 077
export HOME=$PWD/home
export TMPDIR=${SLURM_TMPDIR:-/tmp}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load R/4.6-ecology
mkdir -p Rlib/"$SLURM_ARRAY_TASK_ID"
export R_LIBS="$PWD/Rlib/$SLURM_ARRAY_TASK_ID"
if [[ $SLURM_ARRAY_TASK_ID == 0 ]]; then
    venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
else
    Rscript --vanilla reproduction/paired_cpu/setup.R "$SLURM_ARRAY_TASK_ID"
fi
