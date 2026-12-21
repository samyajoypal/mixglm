#!/bin/bash
#SBATCH --account=RPTU-SCALE-HET
#SBATCH --partition=epyc-768
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=6G
#SBATCH --time=18:00:00
#SBATCH --output=logs/paired-%j.log
#SBATCH --error=logs/paired-%j.err
set -euo pipefail
umask 077
export HOME=$PWD/home
module load R/4.6-ecology
export R_LIBS="$PWD/Rlib/1:$PWD/Rlib/2"
export PYTHONPATH=.:src:reproduction/rand
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RCPP_PARALLEL_NUM_THREADS=1 STAN_NUM_THREADS=1
srun --cpu-bind=threads venv/bin/python -Bu -m reproduction.paired_cpu.run "cpu-$SLURM_JOB_ID" "$@"
if [[ ${INCLUDE_RAND:-0} == 1 ]]; then
    srun --cpu-bind=threads venv/bin/python -Bu -m reproduction.paired_cpu.rand "rand-$SLURM_JOB_ID"
fi
