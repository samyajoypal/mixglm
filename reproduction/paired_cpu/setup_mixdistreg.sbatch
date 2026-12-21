#!/bin/bash
#SBATCH --account=RPTU-SCALE-HET
#SBATCH --partition=epyc-768
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/md-%j.log
#SBATCH --error=logs/md-%j.err
set -euo pipefail
umask 077
export HOME=$PWD/home
module load R/4.6-ecology
mkdir -p Rlib/4 downloads/4
export R_LIBS=$PWD/Rlib/4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -x tfshared/bin/python ]]; then
    /usr/bin/python3.11 -m venv tfshared
fi
export RETICULATE_PYTHON=$PWD/tfshared/bin/python
tfshared/bin/python -m pip install --disable-pip-version-check tensorflow-cpu==2.15.1 tensorflow-probability==0.23.0 keras==2.15.0
tfshared/bin/python -m pip install --disable-pip-version-check --no-deps tf-keras==2.15.1
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1
Rscript --vanilla reproduction/paired_cpu/setup_mixdistreg.R
export PYTHONPATH=.:src:reproduction/rand
venv/bin/python -B -m reproduction.paired_cpu.predict "pred-$SLURM_JOB_ID"
exec Rscript --vanilla reproduction/paired_cpu/mixdistreg.R "pred-$SLURM_JOB_ID" 1
