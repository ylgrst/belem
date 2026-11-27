#!/bin/bash
# One cell of the article campaign per array task, on the curta cluster of MCIA.
#
#     mkdir -p /scratch/$USER/article/logs
#     sbatch --array=$(python campaign_cells.py --memory below 80) curta_campaign.sbatch
#     sbatch --array=$(python campaign_cells.py --memory above 80) \
#         --cpus-per-task=64 --mem=1500G \
#         --export=ALL,FEA_THREADS=7,FEA_TIMEOUT=345600 curta_campaign.sbatch
#
# from this directory. Array task N computes the cell at position N of the
# campaign, through every step, with launch_campaign.sh. A task that is
# resubmitted skips what it had finished.
#
# Each cell has its own mesh scale, and the launcher sizes its process count on
# what one of its runs takes, see article_config.fea_memory_gb.
#
# The first command takes the cells whose runs need 80 GB or less, on standard
# nodes: ten cores, because a cell is ten computations, one linear and nine non
# linear, each on one thread, and 88 GB, what a 92 GB node can give. Their
# longest run, a cyclic case on one thread, is estimated at 6 hours in the
# median and 39 at worst, hence four days.
#
# The second takes the 14 finest cells, up to 146 GB a run, on a large memory
# node of 64 cores and 3 TB: all nine runs at once, seven threads each. Their
# longest run is estimated at 31 to 63 hours, beyond the launcher's default
# timeout of two days, hence the four days given to FEA_TIMEOUT. These two
# estimates extrapolate run times measured up to 180 000 nodes to the 840 000
# of the finest cells, so watch the first ones.
#SBATCH --job-name=belem-article
#SBATCH --partition=i2m
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=88G
#SBATCH --time=4-00:00:00
#SBATCH --output=/scratch/%u/article/logs/cell_%a_%A.log

set -u
ROOT=${ROOT:-/scratch/$USER/article}
CONDA=${CONDA:-$HOME/miniforge3}
export PATH=$CONDA/envs/belem-article/bin:$PATH
# keep fedoo and matplotlib from looking for a display on a compute node
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true

cd "$SLURM_SUBMIT_DIR"
./launch_campaign.sh "$ROOT" 380 "$SLURM_ARRAY_TASK_ID"
