#!/bin/bash
#SBATCH --account=RPTU-SCALE-HET
#SBATCH --partition=epyc-768
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=12G
#SBATCH --time=18:00:00
#SBATCH --output=logs/pred-%j.log
#SBATCH --error=logs/pred-%j.err
set -euo pipefail
umask 077
export HOME=$PWD/home
module load R/4.6-ecology
export PYTHONPATH=.:src:reproduction/rand
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RCPP_PARALLEL_NUM_THREADS=1 STAN_NUM_THREADS=1
if [[ $1 == brms ]]; then
    export R_LIBS=$PWD/Rlib/3
elif [[ $1 == mixdistreg ]]; then
    export R_LIBS=$PWD/Rlib/4 RETICULATE_PYTHON=$PWD/tfshared/bin/python
    export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 CUDA_VISIBLE_DEVICES=""
else
    exit 2
fi
root="pred-$SLURM_JOB_ID"
srun --cpu-bind=threads venv/bin/python -B -m reproduction.paired_cpu.predict "$root"
if [[ $1 == mixdistreg && ${2:-10} != 1 ]]; then
    srun --cpu-bind=threads Rscript --vanilla reproduction/paired_cpu/mixdistreg.R "$root" 1
fi
srun --cpu-bind=threads Rscript --vanilla "reproduction/paired_cpu/$1.R" "$root" "${2:-10}"
