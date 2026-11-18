#!/bin/bash
# The convergence check on the curta cluster of MCIA, one cell per array task.
#
#     mkdir -p /scratch/$USER/convergence/logs
#     sbatch --array=0-379 curta_convergence.sbatch          (from this directory)
#
# Array task N runs the cell at position N of the campaign at every mesh scale
# in SCALES, coarsest first, linear homogenisation only. The finest scales set
# the memory: a TPMS cell takes 27 GB at scale 1, so scale 0.75 needs a large
# memory node for most of them,
#
#     sbatch --array=... --mem=180G --export=ALL,SCALES=0.75 curta_convergence.sbatch
#
#SBATCH --job-name=belem-conv
#SBATCH --partition=i2m
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=88G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/convergence/logs/cell_%a_%A.log

set -u
ROOT=${ROOT:-/scratch/$USER/convergence}
SCALES=${SCALES:-"2 1.5 1.25 1"}
# Seconds one cell may take at one scale. A cell mmg struggles with can go
# through all eleven samplings, so give such reruns more, with a longer --time.
TIMEOUT=${TIMEOUT:-10800}
CONDA=${CONDA:-$HOME/miniforge3}
export PATH=$CONDA/envs/belem-article/bin:$PATH
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true

cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC2086
python 05_convergence_check.py --root "$ROOT" --mesh-scales $SCALES \
    --shards 380 --shard "$SLURM_ARRAY_TASK_ID" \
    --workers 1 --threads "$SLURM_CPUS_PER_TASK" --timeout "$TIMEOUT" --discard-meshes
