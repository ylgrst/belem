#!/usr/bin/env bash
# Run one machine's share of the article campaign, every step in order.
#
#     ./launch_campaign.sh ROOT SHARDS SHARD [SHARD ...]
#
# ROOT is the campaign directory on this machine. SHARDS is into how many parts
# the campaign is split, and the SHARD indices are the parts this machine takes.
# Two machines of equal speed:
#
#     machine A:  ./launch_campaign.sh /data/article 2 0
#     machine B:  ./launch_campaign.sh /data/article 2 1
#
# A machine twice as fast as the other takes two parts out of three:
#
#     machine A:  ./launch_campaign.sh /data/article 3 0 1
#     machine B:  ./launch_campaign.sh /data/article 3 2
#
# The split is by cell, a geometry at a density, and a machine meshes, computes
# and postprocesses its own cells, so the two machines share nothing while they
# run. Merge afterwards by copying one ROOT into the other, the cell
# directories are disjoint.
#
# Every step skips what is already done, so after an interruption run the same
# command again. Run it under nohup or tmux, the campaign lasts days:
#
#     nohup ./launch_campaign.sh /data/article 2 0 > campaign.log 2>&1 &
#
# The process counts are sized from the machine, see the variables below to
# override them, for instance on a workstation someone else is using:
#
#     CORES=6 NICE=10 nohup ./launch_campaign.sh /data/article 2 1 > campaign.log 2>&1 &
set -u

if [ "$#" -lt 3 ]; then
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

ROOT=$1
SHARDS=$2
shift 2
SHARD_ARGS=("$@")

HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python}

# microgen calls mmg3d_O3 through PATH. Put the environment's own bin first so
# that a system mmg (forest has a 5.7.0 in /usr/local/bin) never answers instead.
PATH=$(dirname "$(command -v "$PYTHON")"):$PATH
export PATH

# Step 4 needs simcoon 2.0.1, which lives in the belem-ident environment next
# to the active one, see environment-identification.yml.
if [ -z "${IDENT_PYTHON:-}" ]; then
    IDENT_PYTHON=$(dirname "$(dirname "$(command -v "$PYTHON")")")/../belem-ident/bin/python
    [ -x "$IDENT_PYTHON" ] || { echo "belem-ident environment not found, set IDENT_PYTHON" >&2; exit 2; }
fi

# Physical cores, not hardware threads: the solver gains nothing from
# hyperthreading and two workers on one core only slow each other down.
# Inside a Slurm job the machine is not ours to count: take what the job was
# given, cores and memory both.
if [ -n "${SLURM_CPUS_PER_TASK:-}" ]; then
    CORES=${CORES:-$SLURM_CPUS_PER_TASK}
    [ -n "${SLURM_MEM_PER_NODE:-}" ] && MEMORY_GB=${MEMORY_GB:-$((SLURM_MEM_PER_NODE / 1024))}
fi
CORES=${CORES:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}
# Memory that is free to take now, so a machine shared with other people is
# sized on what they leave.
MEMORY_GB=${MEMORY_GB:-$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)}
NICE=${NICE:-0}

# Peak memory of one process, in GB. Each cell has its own mesh scale, so its
# own node count, and a non linear run takes about 3 GB plus 0.17 GB per
# thousand nodes, see article_config.fea_memory_gb: 12 GB for a TPMS cell at
# scale 2, over 100 GB for the finest sheets. The FEA processes are sized on
# the largest cell of this machine's shards, so a machine given a few fine cells
# runs its coarse ones fewer at a time; split the cells by memory with
# campaign_cells.py --memory to avoid that. Meshing was not measured at the fine
# scales and is taken as half a non linear run, and never under 4 GB. The worker
# count is whichever of the cores and the memory runs out first, keeping a tenth
# of the memory free. If a cell still runs out of memory it is reported as
# failed with "process died without a result": run the command again with
# FEA_WORKERS=1.
if [ -z "${FEA_MEMORY_GB:-}" ]; then
    FEA_MEMORY_GB=$("$PYTHON" "$HERE/campaign_cells.py" --fea-memory-gb \
        --shards "$SHARDS" --shard "${SHARD_ARGS[@]}") \
        || { echo "could not size the FEA processes, set FEA_MEMORY_GB" >&2; exit 2; }
fi
MESH_MEMORY_GB=${MESH_MEMORY_GB:-$(( FEA_MEMORY_GB / 2 > 4 ? FEA_MEMORY_GB / 2 : 4 ))}

# One solver thread per process. A non linear run takes 500 s on one thread and
# 290 s on twelve, so ten single threaded runs side by side get through about
# six times the work of one run on all the cores.
FEA_THREADS=${FEA_THREADS:-1}

workers_for() {  # memory per process in GB, threads per process
    awk -v cores="$CORES" -v memory="$MEMORY_GB" -v each="$1" -v threads="$2" 'BEGIN {
        by_cores = int(cores / threads)
        by_memory = int(0.9 * memory / each)
        workers = by_cores < by_memory ? by_cores : by_memory
        print workers < 1 ? 1 : workers
    }'
}

# Disk, in GB. Until it is reduced, a run keeps every field at every saved
# increment in an archive on ROOT: about 0.42 GB per thousand nodes for a
# cyclic run, see article_config.fea_disk_gb, so 36 GB for a TPMS cell at scale
# 2. The three cyclic runs of a cell tend to run side by side, and the system
# disks of two workstations filled up and killed the campaign, so the FEA
# processes are also capped by the free disk, keeping a fifth of it free.
mkdir -p "$ROOT"
DISK_GB=${DISK_GB:-$(df -Pk "$ROOT" | awk 'NR == 2 {printf "%d", $4 / 1048576}')}
if [ -z "${FEA_DISK_GB:-}" ]; then
    FEA_DISK_GB=$("$PYTHON" "$HERE/campaign_cells.py" --fea-disk-gb \
        --shards "$SHARDS" --shard "${SHARD_ARGS[@]}") \
        || { echo "could not size the FEA processes, set FEA_DISK_GB" >&2; exit 2; }
fi

MESH_WORKERS=${MESH_WORKERS:-$(workers_for "$MESH_MEMORY_GB" 1)}
if [ -z "${FEA_WORKERS:-}" ]; then
    FEA_WORKERS=$(workers_for "$FEA_MEMORY_GB" "$FEA_THREADS")
    BY_DISK=$(awk -v disk="$DISK_GB" -v each="$FEA_DISK_GB" 'BEGIN {
        n = each > 0 ? int(0.8 * disk / each) : 1000; print n < 1 ? 1 : n }')
    [ "$BY_DISK" -lt "$FEA_WORKERS" ] && FEA_WORKERS=$BY_DISK
fi
POST_WORKERS=${POST_WORKERS:-$(workers_for "$FEA_MEMORY_GB" 1)}

# Seconds. A mesh at scale 2 takes about a minute, but the finest cells, at
# scale 0.75 and up to 840 000 nodes, go through several samplings of mmg and
# a lidinoid sheet at 30 percent was still meshing after 30 minutes; the step
# already retries a stuck mmg on its own. The slowest non linear run at scale 2
# is a cyclic case on a TPMS cell, about four hours; two days means something
# is wrong there, and the finest cells get more, see curta_campaign.sbatch.
MESH_TIMEOUT=${MESH_TIMEOUT:-14400}
FEA_TIMEOUT=${FEA_TIMEOUT:-172800}

# Extra arguments passed to every step, to try the chain on a few cells first:
#     EXTRA_ARGS="--only BodyCenteredCubic --densities 30" ./launch_campaign.sh /tmp/try 1 0
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
COMMON=(--root "$ROOT" --shards "$SHARDS" --shard "${SHARD_ARGS[@]}" "${EXTRA[@]}")

echo "campaign root      $ROOT"
echo "shards             ${SHARD_ARGS[*]} of $SHARDS"
echo "machine            $CORES physical cores, $MEMORY_GB GB available, $DISK_GB GB of disk free, niceness $NICE"
echo "mesh               $MESH_WORKERS processes, $MESH_MEMORY_GB GB each"
echo "FEA                $FEA_WORKERS processes x $FEA_THREADS threads, $FEA_MEMORY_GB GB and up to $FEA_DISK_GB GB of disk each"
echo "postprocessing     $POST_WORKERS processes"
echo

mkdir -p "$ROOT"
status=0

step() {  # name, then the command
    local name=$1
    shift
    echo "=== $name: started $(date '+%F %T')"
    if nice -n "$NICE" "$@"; then
        echo "=== $name: finished $(date '+%F %T')"
    else
        # a step exits non zero when some cells failed; the cells that did
        # succeed are still worth carrying through the steps that follow
        echo "=== $name: finished with failures $(date '+%F %T'), see the *_failures_*.log in $ROOT"
        status=1
    fi
    echo
}

step "meshes" "$PYTHON" "$HERE/01_generate_meshes.py" "${COMMON[@]}" \
    --workers "$MESH_WORKERS" --timeout "$MESH_TIMEOUT"
step "FEA" "$PYTHON" "$HERE/02_run_all_fea_computations.py" "${COMMON[@]}" \
    --workers "$FEA_WORKERS" --threads "$FEA_THREADS" --timeout "$FEA_TIMEOUT"
step "postprocessing" "$PYTHON" "$HERE/03_postprocess_all.py" "${COMMON[@]}" \
    --workers "$POST_WORKERS"
step "identification" "$IDENT_PYTHON" "$HERE/04_identify_homogenized_law.py" "${COMMON[@]}" \
    --workers "$POST_WORKERS"

exit $status
