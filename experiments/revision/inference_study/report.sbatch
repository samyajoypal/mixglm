#!/bin/bash
#SBATCH --account=RPTU-SCALE-HET
#SBATCH --partition=skylake-96
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/report-%j.log
#SBATCH --error=logs/report-%j.err
set -euo pipefail
umask 077
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec venv/bin/python -B -m experiments.revision.inference_study.report records "$1" "records/$1-summary.json"
