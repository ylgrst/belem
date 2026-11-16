#!/bin/bash
# One cell of the article campaign per array task, on the curta cluster of MCIA.
#
#     mkdir -p /scratch/$USER/article/logs
#     sbatch --array=<positions> curta_campaign.sbatch      (from this directory)
#
# where <positions> comes from campaign_cells.py, run where the convergence
# results are. Array task N computes the cell at position N of the campaign,
# through every step, with launch_campaign.sh. A task that is resubmitted skips
# what it had finished.
#
# Ten cores because a cell is ten computations, one linear and nine non linear,
# each on one thread. 88 GB is what a standard 92 GB node can give; the launcher
# sizes its process count on it, eight at a time for a TPMS cell.
#SBATCH --job-name=belem-article
#SBATCH --partition=i2m
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=88G
#SBATCH --time=1-12:00:00
#SBATCH --output=/scratch/%u/article/logs/cell_%a_%A.log

set -u
ROOT=${ROOT:-/scratch/$USER/article}
CONDA=${CONDA:-$HOME/miniforge3}
export PATH=$CONDA/envs/belem-article/bin:$PATH
# keep fedoo and matplotlib from looking for a display on a compute node
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true

cd "$SLURM_SUBMIT_DIR"
./launch_campaign.sh "$ROOT" 380 "$SLURM_ARRAY_TASK_ID"
