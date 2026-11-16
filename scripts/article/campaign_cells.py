"""
List the cells of the campaign that are worth computing.

A cell is kept when the convergence check produced an effective stiffness tensor
for it at the campaign mesh scale: it meshed, it is one connected body spanning
the three axes, and it carries load. The others are skeletal parts below the
density at which they come apart, and a few cells mmg cannot mesh; their reasons
are in the convergence failure log.

Prints the positions of the kept cells in article_config.iter_jobs(), which is
what --shards 380 --shard POSITION selects, in the syntax of a Slurm job array:

    sbatch --array=$(python campaign_cells.py --convergence-root ROOT) curta_campaign.sbatch

--positions restricts the output to a range, to split the cells between a
cluster and workstations, and --table prints the cells by name instead.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import article_config as cfg


def kept_positions(convergence_root: Path, mesh_scale: float) -> List[int]:
    """Positions in the campaign of the cells with a result at this mesh scale"""
    scale_root = Path(convergence_root) / f"scale{mesh_scale:g}"
    return [position for position, job in enumerate(cfg.iter_jobs())
            if (job.directory(scale_root) / "effective_stiffness_tensor.txt").is_file()]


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
    parser.add_argument("--convergence-root", type=Path, required=True,
                        help="root the convergence check was run with")
    parser.add_argument("--mesh-scale", type=float, default=cfg.MESH_SCALE,
                        help="mesh scale whose results decide, the campaign one by default")
    parser.add_argument("--positions", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="keep only positions in this inclusive range")
    parser.add_argument("--table", action="store_true",
                        help="print the kept cells by name, one per line")
    args = parser.parse_args()

    positions = kept_positions(args.convergence_root, args.mesh_scale)
    if args.positions:
        first, last = args.positions
        positions = [p for p in positions if first <= p <= last]

    if args.table:
        jobs = list(cfg.iter_jobs())
        for position in positions:
            print(f"{position:>4d}  {jobs[position].label}")
        print(f"{len(positions)} of {len(jobs)} cells")
    else:
        print(as_ranges(positions))


if __name__ == "__main__":
    main()
