"""
List the cells of the campaign, with what they need to run.

The cells are those of article_config.MESH_SCALES_FILE, the table the
convergence check writes: the cells that meshed, carry load along the three
axes, and have a mesh scale. The others are skeletal parts below the density at
which they come apart; the README lists them with their reasons.

Prints the positions of the cells in article_config.iter_jobs(), which is what
--shards 380 --shard POSITION selects, in the syntax of a Slurm job array:

    sbatch --array=$(python campaign_cells.py) curta_campaign.sbatch

A cell takes memory in proportion to its node count, and the finest cells need
more than a standard curta node holds for a single non linear run. --memory
splits them at a bound, in GB per run:

    python campaign_cells.py --memory below 80     cells for a 92 GB node
    python campaign_cells.py --memory above 80     cells for a large memory node

--positions restricts the output to a range, to split the cells between a
cluster and workstations, and --table prints the cells by name instead, with
their scale, node count, memory and estimated error.

--fea-memory-gb and --fea-disk-gb print the memory, and the disk of the field
archive, of the largest run among the cells of some shards, which is how
launch_campaign.sh sizes its process count:

    python campaign_cells.py --fea-memory-gb --shards 3 --shard 0 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import article_config as cfg


def campaign_positions() -> List[int]:
    """Positions in the campaign of the cells that have a mesh scale"""
    table = cfg.mesh_choices()
    return [position for position, job in enumerate(cfg.iter_jobs())
            if (job.geometry.slug, job.density_percent) in table]


def as_ranges(positions: List[int]) -> str:
    """Compact form Slurm accepts, 0-49,53,55-58"""
    runs: List[List[int]] = []
    for position in positions:
        if runs and position == runs[-1][1] + 1:
            runs[-1][1] = position
        else:
            runs.append([position, position])
    return ",".join(str(first) if first == last else f"{first}-{last}"
                    for first, last in runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--positions", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="keep only positions in this inclusive range")
    parser.add_argument("--memory", nargs=2, metavar=("below|above", "GB"),
                        help="keep only cells whose non linear runs need at most, or "
                             "more than, this many GB each")
    parser.add_argument("--table", action="store_true",
                        help="print the cells by name, one per line")
    parser.add_argument("--fea-memory-gb", action="store_true",
                        help="print the memory in GB of the largest run among the cells "
                             "of --shard out of --shards, rounded up")
    parser.add_argument("--fea-disk-gb", action="store_true",
                        help="print the disk in GB of the largest field archive among "
                             "the cells of --shard out of --shards, rounded up")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    jobs = list(cfg.iter_jobs())

    if args.fea_memory_gb or args.fea_disk_gb:
        mine = cfg.select_jobs(args.shard, args.shards, campaign=True)
        largest = max((cfg.mesh_choice(job).n_nodes for job in mine), default=0)
        size = cfg.fea_memory_gb(largest) if args.fea_memory_gb else cfg.fea_disk_gb(largest)
        print(int(-(-size // 1)))
        return

    positions = campaign_positions()
    if args.positions:
        first, last = args.positions
        positions = [p for p in positions if first <= p <= last]
    if args.memory:
        side, bound = args.memory[0], float(args.memory[1])
        if side not in ("below", "above"):
            parser.error("--memory takes below or above, then a number of GB")
        need = {p: cfg.fea_memory_gb(cfg.mesh_choice(jobs[p]).n_nodes) for p in positions}
        positions = [p for p in positions if (need[p] <= bound) == (side == "below")]

    if args.table:
        for position in positions:
            choice = cfg.mesh_choice(jobs[position])
            print(f"{position:>4d}  {jobs[position].label:<48s} scale {choice.mesh_scale:<5g}"
                  f"{choice.n_nodes:>8d} nodes {cfg.fea_memory_gb(choice.n_nodes):6.1f} GB  "
                  f"error {100 * choice.estimated_error:4.1f} percent"
                  f"{'' if choice.converged else ', not converged'}")
        print(f"{len(positions)} of {len(jobs)} cells")
    else:
        print(as_ranges(positions))


if __name__ == "__main__":
    main()
