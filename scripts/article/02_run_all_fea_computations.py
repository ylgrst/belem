"""
Step 2 of the article campaign: run every FEA computation.

Adapted from scripts/non_linear_homogenization/run_all_fea_computations.py,
extended to sweep the whole campaign and to shard across machines.

For each geometry and density this runs

* one linear homogenisation, giving the effective stiffness tensor that step 4
  needs to build the elastic part of the homogenised law
* the nine non linear load cases: six monotonic ones that feed the yield surface
  identification, and three cyclic ones that feed the homogenised law

A non linear run stores every field at every Gauss point for each of its
hundred or more increments, about 3 GB for a 14 000 node mesh and ten times that
for a TPMS cell, which over the campaign adds up to tens of terabytes. Nothing
downstream reads the fields: steps 3 and 4 work on volume averages. So each run
is reduced to those averages as soon as it ends, with the same functions step 3
used to call, and its archive is deleted. Pass --keep-fields to keep the
archives of the runs you want to look at, with --only and --densities.

The bulk material is whichever alloy article_config.MATERIAL names, see the
materials package. Every run prints the properties it used.

Sharding is per cell, a geometry at a density, the same split as the mesh step,
so each machine computes on the meshes it generated. Across four machines:

    python 02_run_all_fea_computations.py --root /data/article --shard 0 --shards 4 --workers 4
    python 02_run_all_fea_computations.py --root /data/article --shard 1 --shards 4 --workers 4
    ...

Pick --workers to suit memory as well as core count: each process holds a full
factorised stiffness matrix. --threads caps the solver threads of each process,
and --workers times --threads should not exceed the physical cores. See
launch_campaign.sh, which sizes both from the machine it runs on.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import article_config as cfg

LINEAR_TASK = "linear_homogenisation"

# Smallest eigenvalue accepted for an effective stiffness tensor, as a fraction
# of the bulk Young modulus.
MIN_RELATIVE_STIFFNESS = 1.0e-6


class Task(NamedTuple):
    """One computation: either the linear homogenisation, or one load case"""

    job: cfg.Job
    load_case: str

    @property
    def label(self) -> str:
        return f"{self.job.geometry.slug} {self.job.density_percent}% {self.load_case}"


def build_tasks(jobs: List[cfg.Job], load_cases: List[str], with_linear: bool) -> List[Task]:
    """Expand jobs into individual computations

    The linear homogenisation comes first for each job: it is by far the cheapest
    and step 4 cannot start without it.
    """
    tasks: List[Task] = []
    for job in jobs:
        if with_linear:
            tasks.append(Task(job, LINEAR_TASK))
        for load_case in load_cases:
            tasks.append(Task(job, load_case))
    return tasks


def _mesh_file(task: Task, root: Path) -> Path:
    mesh = task.job.directory(root) / "mesh" / "remeshed.vtk"
    if not mesh.is_file():
        raise FileNotFoundError(
            f"{mesh} is missing, run 01_generate_meshes.py for this geometry first"
        )
    return mesh


def _pinned_nodes(task: Task, root: Path) -> Optional[List[int]]:
    """One node per body for a cell made of several, None for a single body

    A single body keeps the node fedoo and belem pin by default. Cells meshed
    before mesh_info.json recorded its bodies are single bodies, the only kind
    step 1 accepted then.
    """
    info = json.loads((task.job.directory(root) / "mesh" / "mesh_info.json").read_text())
    if info.get("bodies", 1) == 1:
        return None
    return [int(node) for node in info["pinned_nodes"]]


def run_linear(task: Task, root: Path) -> dict:
    """Effective stiffness tensor of the unit cell

    Run at the real bulk modulus rather than at a reference value and rescaled,
    so the tensor written out is directly the effective stiffness of the cell.
    """
    import numpy as np
    from belem.fem.fea import run_linear_homogenization

    directory = task.job.directory(root)
    output = directory / "effective_stiffness_tensor.txt"
    props = cfg.material().epicp_props()

    started = time.time()
    # the working directory is per job: fedoo writes scratch files into it
    with cfg.run_in_directory(directory / "scratch_linear"):
        stiffness = run_linear_homogenization(
            mesh_filename=str(_mesh_file(task, root)),
            young_modulus=float(props[0]),
            poisson_ratio=float(props[1]),
            pinned_nodes=_pinned_nodes(task, root),
        )
    # A cell that does not carry load in some direction, or that holds loose
    # material, shows up here as a stiffness tensor that is not positive
    # definite. Better to stop than to hand step 4 a tensor it will invert.
    # The bound is relative to the bulk modulus because a cell with no stiffness
    # comes out as rounding noise of either sign, not as an exact zero. A real
    # cell at 5 percent density is three orders of magnitude above it.
    eigenvalues = np.linalg.eigvalsh(0.5 * (stiffness + stiffness.T))
    floor = MIN_RELATIVE_STIFFNESS * float(props[0])
    if not np.all(np.isfinite(stiffness)) or eigenvalues.min() <= floor:
        raise ValueError(
            f"{task.label}: effective stiffness tensor is not positive definite, "
            f"smallest eigenvalue {eigenvalues.min():.3e} MPa for a floor of {floor:.3e}"
        )
    np.savetxt(output, stiffness)

    return {"seconds": time.time() - started}


def reduce_load_case(directory: Path, load_case: str) -> None:
    """Reduce the field archive of one load case to the arrays steps 3 and 4 read

    Writes exactly the files belem.fem.postprocess.
    postprocess_all_homogenization_computations writes for this load case, by
    calling the same two functions on the same archive.
    """
    import fedoo as fd
    import numpy as np
    from belem.fem.postprocess import (
        StrainFromDataset,
        analyse_last_frame,
        compute_all_arrays_from_data_fields,
    )

    component, node, variable = cfg.LOAD_CASE_RESPONSE[load_case]
    data = fd.read_data(str(directory / f"{load_case}.fdz"))

    for name, value in zip(cfg.LAST_FRAME_SCALARS, analyse_last_frame(data)):
        np.savetxt(directory / f"{name}.txt", np.array([value]))
    arrays = compute_all_arrays_from_data_fields(
        dataset=data, component=component,
        strain_from_dataset=StrainFromDataset(node, variable))
    for name in cfg.REDUCED_ARRAYS:
        np.savetxt(directory / f"{name}.txt", arrays[name])


def run_load_case(task: Task, root: Path, keep_fields: bool = False) -> dict:
    """One non linear load case, reduced to the arrays step 3 expects to find"""
    from belem.fem.fea import Load, run_fea_computation

    directory = task.job.directory(root) / task.load_case
    props = cfg.material().epicp_props()
    loads = [Load("Dirichlet", node_id, variables, values)
             for node_id, variables, values in cfg.LOAD_CASES[task.load_case]]

    started = time.time()
    # each computation gets its own working directory: fedoo writes a temporary
    # _mesh_.npz into the current directory while building the fdz archive, and
    # two computations sharing a directory will destroy each other's copy
    with cfg.run_in_directory(directory):
        run_fea_computation(
            mesh_filename=str(_mesh_file(task, root)),
            material_law="EPICP",
            props=props,
            results_dir=str(directory),
            output_file_name=task.load_case,
            load_list=loads,
            pinned_nodes=_pinned_nodes(task, root),
        )
        solved = time.time()
        reduce_load_case(directory, task.load_case)
        if not keep_fields:
            (directory / f"{task.load_case}.fdz").unlink()

    return {"seconds": time.time() - started, "solve_seconds": solved - started}


def run_one(task: Task, root: Path, force: bool, keep_fields: bool = False) -> dict:
    """Run one computation, skipping it when its output is already present"""
    if task.load_case == LINEAR_TASK:
        marker_dir = task.job.directory(root)
        step = "linear"
    else:
        marker_dir = task.job.directory(root) / task.load_case
        step = f"fea_{task.load_case}"

    if not force and cfg.is_done(marker_dir, step):
        return {"task": task.label, "status": "skipped"}

    if task.load_case == LINEAR_TASK:
        info = run_linear(task, root)
    else:
        info = run_load_case(task, root, keep_fields)

    cfg.write_status(marker_dir, step, {"task": task.label, **info})

    return {"task": task.label, "status": "done", **info}


def _worker(payload: Tuple[Task, Path, bool, bool]) -> dict:
    task, root, force, keep_fields = payload
    try:
        return run_one(task, root, force, keep_fields)
    except Exception:
        return {"task": task.label, "status": "failed", "error": traceback.format_exc()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cfg.add_common_arguments(parser)
    parser.add_argument("--load-cases", nargs="+", default=list(cfg.LOAD_CASES),
                        choices=list(cfg.LOAD_CASES), metavar="NAME",
                        help="restrict to these load cases")
    parser.add_argument("--keep-fields", action="store_true",
                        help="keep the field archive of each run instead of deleting it "
                             "once reduced; gigabytes per run, so restrict the selection")
    parser.add_argument("--no-linear", action="store_true",
                        help="skip the linear homogenisation, which step 4 requires")
    args = parser.parse_args()

    # Shard by cell, exactly as the mesh step does, so that a machine computes on
    # the meshes it generated itself and two machines need no shared storage.
    total = len(build_tasks(cfg.select_jobs(only=args.only, densities=args.densities, campaign=True),
                            args.load_cases, not args.no_linear))
    jobs = cfg.select_jobs(args.shard, args.shards, args.only, args.densities, campaign=True)
    mine = build_tasks(jobs, args.load_cases, not args.no_linear)

    print(f"FEA: {len(mine)} of {total} computations "
          f"({cfg.shard_label(args)}, {args.workers} worker process(es))",
          flush=True)
    print(cfg.material().describe(), flush=True)
    if args.dry_run:
        for task in mine:
            print(f"    {task.label}")
        return

    cfg.limit_threads(args.threads)
    payloads = [(task, args.root, args.force, args.keep_fields) for task in mine]
    failed = 0
    done = 0
    report: Optional[Path] = None
    for payload, result in cfg.run_pool(_worker, payloads, args.workers, args.timeout):
        done += 1
        label = payload[0].label
        if result["status"] == "failed":
            failed += 1
            report = cfg.record_failure(args.root, "fea", cfg.shard_tag(args), label, result["error"])
            print(f"[{done}/{len(mine)}] FAILED  {label}", flush=True)
        elif result["status"] == "skipped":
            print(f"[{done}/{len(mine)}] skipped {label}", flush=True)
        else:
            print(f"[{done}/{len(mine)}] {label:<58s} {result['seconds']:8.1f}s", flush=True)

    print(f"\ncompleted {len(mine) - failed} of {len(mine)}, {failed} failed")
    if failed:
        print(f"failure details written to {report}")
        sys.exit(1)


if __name__ == "__main__":
    main()
