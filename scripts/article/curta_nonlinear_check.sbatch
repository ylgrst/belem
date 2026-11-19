#!/bin/bash
# Non linear spot check of the mesh convergence on the curta cluster of MCIA.
#
# The convergence sweep judges the mesh on the linear moduli alone. This runs
# the tension and shear load cases of a few cells at several mesh scales, to
# see whether the plastic response is as converged as the moduli at the scale
# the campaign uses. One array task per cell position, every scale in SCALES:
#
#     mkdir -p /scratch/$USER/convergence_nonlinear/logs
#     sbatch --array=25,39,51,114,253,365 --export=ALL,SCALES="2 1.5" curta_nonlinear_check.sbatch
#     sbatch --array=25,39,51,114,253,365 --mem=180G --export=ALL,SCALES=1.25 curta_nonlinear_check.sbatch
#
# The positions are cells whose linear moduli sit between 3.5 and 5 percent
# from converged at scale 2, two lattices, two sheets and two skeletals.
#
#SBATCH --job-name=belem-nlconv
#SBATCH --partition=i2m
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=88G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/%u/convergence_nonlinear/logs/cell_%a_%A.log

set -u
ROOT=${ROOT:-/scratch/$USER/convergence_nonlinear}
SCALES=${SCALES:-"2 1.5 1.25"}
LOAD_CASES=${LOAD_CASES:-"tension shear"}
TIMEOUT=${TIMEOUT:-86400}
CONDA=${CONDA:-$HOME/miniforge3}
export PATH=$CONDA/envs/belem-article/bin:$PATH
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true

cd "$SLURM_SUBMIT_DIR"
for LOAD_CASE in $LOAD_CASES; do
    # shellcheck disable=SC2086
    python 05_convergence_check.py --root "$ROOT" --mesh-scales $SCALES \
        --shards 380 --shard "$SLURM_ARRAY_TASK_ID" \
        --workers 1 --threads "$SLURM_CPUS_PER_TASK" --timeout "$TIMEOUT" \
        --nonlinear-load-case "$LOAD_CASE"
done
