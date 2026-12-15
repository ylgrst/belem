"""
Shared configuration for the article campaign.

Every step of the campaign derives its work list from this module, so the four
scripts always agree on what the campaign contains and where each result goes.

The campaign is a full factorial: every geometry at every density, and for each
of those one linear homogenisation plus nine non linear load cases.

Layout on disk, rooted at the directory given by --root:

    <root>/<geometry>/density<NN>/
        mesh/
            shape.step                      CAD of the unit cell
            mesh.vtk                        periodic mesh
            remeshed.vtk                    remeshed, this is what the FEA reads
            mesh_info.json                  density actually achieved, node count
        effective_stiffness_tensor.txt      linear homogenisation
        <load case>/<load case>.fdz         non linear FEA results
        <load case>/<array>.txt             postprocessed arrays
        dfa_params.txt                      identified yield surface
        identification/                     homogenised law identification

The <load case> subdirectories and the postprocessed file names are the layout
belem.fem.postprocess.postprocess_all_homogenization_computations expects, so
that function is reused as is.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import signal
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from multiprocessing.connection import Connection
from pathlib import Path
from typing import (TYPE_CHECKING, Callable, Dict, Iterator, List, NamedTuple, Optional,
                    Sequence, Tuple, TypeVar)

if TYPE_CHECKING:
    import materials

# --------------------------------------------------------------------------
# campaign definition
# --------------------------------------------------------------------------

# Side of the cubic RVE, in mm.
CELL_SIZE = 5.0
CENTER = (0.0, 0.0, 0.0)

# 5 percent to 50 percent in 5 percent steps. Built with integers so the
# directory names and the float densities cannot drift apart.
DENSITY_PERCENTS: Tuple[int, ...] = tuple(range(5, 55, 5))

# Strut based lattices, from belem.latticegen.
STRUT_LATTICES: Tuple[str, ...] = (
    "BodyCenteredCubic",
    "Cuboctahedron",
    "Kelvin",
    "OctetTruss",
    "TruncatedOctahedron",
)

# The triply periodic minimal surfaces microgen provides, by the snake_case name
# of their surface function in microgen.shape.surface_functions.
#
# microgen also ships honeycomb_gyroid, honeycomb_schwarz_p, honeycomb_schwarz_d,
# honeycomb_schoen_iwp and honeycomb_lidinoid. Those are extruded two dimensional
# sections rather than genuinely triply periodic surfaces, so they are left out;
# add them here if the article should cover them.
TPMS_SURFACES: Tuple[str, ...] = (
    "gyroid",
    "schwarz_p",
    "schwarz_d",
    "neovius",
    "schoen_iwp",
    "schoen_frd",
    "fischer_koch_s",
    "pmy",
    "honeycomb",
    "lidinoid",
    "split_p",
)

# Each TPMS yields three solids.
TPMS_PART_TYPES: Tuple[str, ...] = ("sheet", "upper skeletal", "lower skeletal")

# --------------------------------------------------------------------------
# meshing
# --------------------------------------------------------------------------

# belem-private meshes a 4 mm cell with gmsh size 0.08 and mmg hmax 0.08 for the
# strut lattices, and size 0.06 with hmax 0.05 for the TPMS. Those are expressed
# here as fractions of the cell size so a 5 mm cell keeps the same number of
# elements across the cell rather than a coarser mesh.
LATTICE_MESH_SIZE_RATIO = 0.08 / 4.0
LATTICE_REMESH_HMAX_RATIO = 0.08 / 4.0
TPMS_MESH_SIZE_RATIO = 0.06 / 4.0
TPMS_REMESH_HMAX_RATIO = 0.05 / 4.0

# Distance mmg lets the mesh surface stray from the geometry, its hausd, again as
# a fraction of the cell size: mmg's default of 0.01 on the 4 mm cell. It is
# scaled with the mesh scale like the sizes above, and has to be. On a slender
# strut it is this tolerance, not the element size, that decides how many
# elements go round the section: with it left fixed, a body centred cubic cell
# at 5 percent had 11 172 nodes at mesh scale 2 and 11 651 at 1.25, the same
# mesh three times, and a convergence check that compared noise.
REMESH_HAUSD_RATIO = 0.01 / 4.0

# Grid resolution microgen uses to sample the implicit TPMS function.
TPMS_RESOLUTION = 50

# Samplings the grid route goes through, in order, until mmg accepts the cell.
# Nearly every cell is meshed at the first one, but a few only go through at a
# sampling of 80 or 90, hence the range up to 100. The resolution a cell ended
# up with is recorded in its mesh_info.json.
TPMS_RESOLUTIONS: Tuple[int, ...] = tuple(range(TPMS_RESOLUTION, 101, 5))

# Seconds one mmg call may take at mesh scale 1 before the cell is retried at
# the next sampling; divided by the cube of the mesh scale, as the element
# count is. A call that works takes about five minutes at scale 1 and under one
# at scale 2.
MMG_TIMEOUT = 1800.0

# How a TPMS cell becomes a mesh.
#
#   grid   cut the part out of the sampled implicit field as tetrahedra, then
#          remesh with mmg keeping the periodicity
#   cad    belem-private's recipe: turn the sampled surfaces into a CAD solid,
#          export to STEP, mesh with gmsh, then the same mmg remeshing
#
# Both start from the same sampled surfaces, so they describe the same geometry,
# and they agree on the effective moduli far inside the mesh convergence
# tolerance. Measured at 30 percent and mesh scale 2, effective Young modulus in
# MPa by the cad route then the grid route:
#
#   gyroid sheet               22 044   22 057   0.06 percent apart
#   neovius sheet              29 700   29 704   0.01 percent apart
#   schwarz_p upper skeletal   22 426   22 435   0.04 percent apart
#
# The cad route builds one CAD face per sampled triangle, which is where it
# breaks down: schwarz_d gives a STEP file above 100 MB that gmsh does not get
# through, the upper skeletal parts of schoen_frd and schoen_iwp fail to sew
# into a shell at any resolution, and a cell that does work takes five to ten
# times longer. A third of the TPMS cells of the campaign were lost that way,
# five geometries entirely. The grid route has none of these steps, so it is
# the default; strut lattices are true CAD and always go through gmsh.
TPMS_ROUTE = "grid"

# Mesh scale of each cell. The scale multiplies the element sizes above, so
# smaller is finer and 1.0 is belem-private's resolution. 05_convergence_check.py
# --choose-scales writes the table from the convergence sweep: each cell gets the
# coarsest scale whose effective moduli lie within MESH_TOLERANCE of the value
# extrapolated from its two finest scales, and a cell that never gets there
# gets its finest computed scale, flagged as not converged. Either way the
# table carries the estimated error, which the dataset publishes. A cell absent
# from the table is one the sweep excluded: it does not carry load, see the
# README.
#
# The tolerance is on the linear moduli, because the sweep is linear. The non
# linear spot check puts the error on the stress at 0.2 percent plastic strain
# at 0.8 to 2.2 times that of the moduli, and on the stress at the end of the
# load at 1.4 to 3.3 times; the README has the table.
MESH_SCALES_FILE = Path(__file__).resolve().parent / "mesh_scales.csv"
MESH_TOLERANCE = 0.02


class MeshChoice(NamedTuple):
    """Mesh scale of one cell, as chosen by the convergence check"""

    mesh_scale: float
    estimated_error: float
    converged: bool
    n_nodes: int


_mesh_choices: Optional[Dict[Tuple[str, int], MeshChoice]] = None


def mesh_choices() -> Dict[Tuple[str, int], MeshChoice]:
    """The mesh scale table, keyed by geometry slug and density in percent"""
    global _mesh_choices
    if _mesh_choices is None:
        import csv

        with MESH_SCALES_FILE.open(newline="") as handle:
            _mesh_choices = {
                (row["geometry"], int(row["density_percent"])): MeshChoice(
                    float(row["mesh_scale"]), float(row["estimated_error"]),
                    row["converged"] == "true", int(row["n_nodes"]))
                for row in csv.DictReader(handle)
            }
    return _mesh_choices


def fea_memory_gb(n_nodes: int) -> float:
    """Peak memory of one non linear run of a cell, in GB

    Fitted on the non linear spot check, which ran tension and shear on six
    cells at three scales, each run on its own: 10 GB at 50 000 nodes, 15 GB at
    78 000, 20 GB at 124 000 and 31 GB at 180 000.
    """
    return 3.0 + 0.17 * n_nodes / 1000.0


def fea_disk_gb(n_nodes: int) -> float:
    """Disk taken by the field archive of one cyclic run of a cell, in GB

    A run keeps every field at every Gauss point for each saved increment until
    it is reduced, 100 increments per load step. On a gyroid sheet at 50 percent,
    86 000 nodes, an increment takes about 120 MB, so a cyclic run, three load
    steps, reaches about 36 GB, and a monotonic one a third of that.
    """
    return 0.42 * n_nodes / 1000.0


def mesh_choice(job: "Job") -> MeshChoice:
    """Mesh scale of a cell of the campaign"""
    try:
        return mesh_choices()[(job.geometry.slug, job.density_percent)]
    except KeyError:
        raise ValueError(
            f"{job.label} is not in {MESH_SCALES_FILE.name}: the convergence check "
            "excluded it, or pass --mesh-scale"
        ) from None

# --------------------------------------------------------------------------
# bulk material
# --------------------------------------------------------------------------

# The alloy the whole campaign runs on, one of materials.MATERIALS.
#
# Change it here and every step and every shard follows, which matters because
# a campaign mixing two bulk materials across its shards would be silently
# wrong: nothing downstream records which alloy a given result came from, so
# the FEA step prints the material summary into its log instead.
#
# Both materials are as built PBF-LB alloys whose hardening is fitted to
# measured AM tensile curves published by NIST, and both are ready to use:
#
#   inconel718   AMB2025-02, doi:10.18434/mds2-3735, 8 specimens, 1e-3 1/s
#   inconel625   AM Bench 2022, doi:10.18434/mds2-2760, 3 specimens, 1e-3 1/s
#
# Because the condition, the test standard, the strain rate and the publishing
# institution all match, switching between them varies the alloy and nothing
# else, so the pair is a genuine alloy comparison rather than a heat treatment
# one. That was not true of earlier revisions of this campaign, where Inconel
# 718 was solution treated and aged.
MATERIAL = "inconel718"


def material() -> "materials.Material":
    """Return the module holding the bulk material properties

    Imported on demand rather than at module import, so that a step which only
    needs the job list does not pay for numpy and the material modules.
    """
    import materials

    return materials.get(MATERIAL)


# --------------------------------------------------------------------------
# load cases
# --------------------------------------------------------------------------

# (constraint driver node id, variables, values) for belem.fem.fea.Load.
# Node 0 drives (E_xx, E_yy, E_zz), node 1 drives (E_xy, E_xz, E_yz), and the
# shear values are engineering shear angles, hence 0.1 for 5 percent shear.
_TENSION = ([0], ["DispX"], [0.05])
_BIAXIAL_TENSION = ([0], ["DispX", "DispY"], [0.05, 0.05])
_COMPRESSION = ([0], ["DispX"], [-0.05])
_BIAXIAL_COMPRESSION = ([0], ["DispX", "DispY"], [-0.05, -0.05])
_TENCOMP = ([0], ["DispX", "DispY"], [0.05, -0.05])
_SHEAR = ([1], ["DispX"], [0.1])
_TENSION_ZERO = ([0], ["DispX"], [0.0])
_BIAXIAL_TENSION_ZERO = ([0], ["DispX", "DispY"], [0.0, 0.0])
_SHEAR_ZERO = ([1], ["DispX"], [0.0])

# The monotonic cases feed the yield surface identification, the cyclic ones feed
# the homogenised law identification.
LOAD_CASES: Dict[str, Tuple[Tuple, ...]] = {
    "tension": (_TENSION,),
    "biaxial_tension": (_BIAXIAL_TENSION,),
    "compression": (_COMPRESSION,),
    "biaxial_compression": (_BIAXIAL_COMPRESSION,),
    "tencomp": (_TENCOMP,),
    "shear": (_SHEAR,),
    "tension_cycle": (_TENSION, _TENSION_ZERO, _TENSION),
    "biaxial_tension_cycle": (_BIAXIAL_TENSION, _BIAXIAL_TENSION_ZERO, _BIAXIAL_TENSION),
    "shear_cycle": (_SHEAR, _SHEAR_ZERO, _SHEAR),
}

# What the postprocessing reads out of each load case: the stress component
# reported as the response, and the constraint driver node and variable that
# carry the matching mean strain. Same table as
# belem.fem.postprocess.postprocess_all_homogenization_computations.
LOAD_CASE_RESPONSE: Dict[str, Tuple[str, int, str]] = {
    "tension": ("XX", 0, "DispX"),
    "biaxial_tension": ("XX", 0, "DispX"),
    "compression": ("XX", 0, "DispX"),
    "biaxial_compression": ("XX", 0, "DispX"),
    "tencomp": ("XX", 0, "DispX"),
    "shear": ("XY", 1, "DispX"),
    "tension_cycle": ("XX", 0, "DispX"),
    "biaxial_tension_cycle": ("XX", 0, "DispX"),
    "shear_cycle": ("XY", 1, "DispX"),
}

# Arrays the reduction of one load case writes, one text file each, and the
# three scalars read off its last frame.
REDUCED_ARRAYS: Tuple[str, ...] = (
    "time", "stress_component", "stress_tensor", "strain", "vm_stress", "vm_strain",
    "vm_plastic_strain", "principal_stresses",
)
LAST_FRAME_SCALARS: Tuple[str, ...] = (
    "sigma_vm_max_local", "max_local_plastic_strain", "ratio_local_vs_global_max_ep",
)

# Load cases the homogenised law identification consumes, in the order the
# identification expects its path_id files to be written.
IDENTIFICATION_LOAD_CASES: Tuple[str, ...] = (
    "tension_cycle",
    "biaxial_tension_cycle",
    "shear_cycle",
)

# --------------------------------------------------------------------------
# geometries and jobs
# --------------------------------------------------------------------------


class Geometry(NamedTuple):
    """One unit cell family, independent of density

    :param kind: either "lattice" or "tpms"
    :param name: lattice class name, or TPMS surface function name
    :param part_type: TPMS part, empty for a strut lattice
    """

    kind: str
    name: str
    part_type: str = ""

    @property
    def slug(self) -> str:
        """Filesystem safe identifier, unique across the campaign"""
        if self.kind == "lattice":
            return self.name
        return f"{self.name}_{self.part_type.replace(' ', '_')}"

    @property
    def label(self) -> str:
        """Readable identifier for logs"""
        if self.kind == "lattice":
            return self.name
        return f"{self.name} ({self.part_type})"


class Job(NamedTuple):
    """One geometry at one density, the unit of work every script shards on"""

    geometry: Geometry
    density_percent: int

    @property
    def density(self) -> float:
        return self.density_percent / 100.0

    @property
    def label(self) -> str:
        return f"{self.geometry.label} at {self.density_percent} percent"

    def directory(self, root: Path) -> Path:
        return Path(root) / self.geometry.slug / f"density{self.density_percent:02d}"


def iter_geometries() -> Iterator[Geometry]:
    """Every geometry of the campaign, strut lattices first"""
    for name in STRUT_LATTICES:
        yield Geometry("lattice", name)
    for surface in TPMS_SURFACES:
        for part_type in TPMS_PART_TYPES:
            yield Geometry("tpms", surface, part_type)


def iter_jobs() -> Iterator[Job]:
    """Every (geometry, density) pair, in a stable order

    The order is what makes sharding reproducible: every machine enumerates the
    same list and takes a disjoint slice of it, so no coordination is needed.
    """
    for geometry in iter_geometries():
        for density_percent in DENSITY_PERCENTS:
            yield Job(geometry, density_percent)


def select_jobs(
    shard: Sequence[int] = (0,),
    shards: int = 1,
    only: Sequence[str] = (),
    densities: Sequence[int] = (),
    campaign: bool = False,
) -> List[Job]:
    """Return this worker's slice of the campaign

    :param shard: the parts this worker takes, each from 0 to shards - 1. Several
        parts let a faster machine take a larger share of the campaign.
    :param shards: total number of workers splitting the campaign
    :param only: keep jobs whose geometry slug contains any of these substrings
    :param densities: keep only these densities, in percent
    :param campaign: drop the cells the convergence check excluded, those absent
        from the mesh scale table. Done after the split, so a position keeps
        naming the same cell, the one --shards 380 --shard POSITION selects.
    """
    if shards < 1:
        raise ValueError("shards must be at least 1")
    if not shard or any(not 0 <= index < shards for index in shard):
        raise ValueError(f"shard indices must be in [0, {shards}), got {list(shard)}")

    jobs = list(iter_jobs())
    if only:
        jobs = [j for j in jobs if any(pattern in j.geometry.slug for pattern in only)]
    if densities:
        jobs = [j for j in jobs if j.density_percent in densities]

    # round robin rather than contiguous blocks: cost grows with density, so
    # striding keeps the cheap and expensive jobs evenly spread over the workers
    mine = set(shard)
    selected = [job for position, job in enumerate(jobs) if position % shards in mine]
    if campaign:
        table = mesh_choices()
        selected = [job for job in selected
                    if (job.geometry.slug, job.density_percent) in table]
    return selected


# --------------------------------------------------------------------------
# command line plumbing shared by the four scripts
# --------------------------------------------------------------------------


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the campaign arguments every step understands"""
    parser.add_argument("--root", type=Path, required=True,
                        help="campaign root directory, shared by all four steps")
    parser.add_argument("--shard", type=int, nargs="+", default=[0], metavar="INDEX",
                        help="parts of the campaign this worker takes, each from 0 to "
                             "--shards minus 1; give several to take a larger share")
    parser.add_argument("--shards", type=int, default=1,
                        help="how many workers split the campaign")
    parser.add_argument("--workers", type=int, default=1,
                        help="processes to run in parallel inside this worker")
    parser.add_argument("--threads", type=int, default=1,
                        help="solver threads each process may use; keep --workers times "
                             "--threads at or below the number of physical cores")
    parser.add_argument("--timeout", type=float, default=0.0, metavar="SECONDS",
                        help="kill a job still running after this long and record it as "
                             "failed; 0 disables the limit")
    parser.add_argument("--only", action="append", default=[], metavar="PATTERN",
                        help="restrict to geometries whose slug contains PATTERN, repeatable")
    parser.add_argument("--densities", type=int, nargs="+", default=[], metavar="PERCENT",
                        help="restrict to these densities, in percent")
    parser.add_argument("--force", action="store_true",
                        help="redo jobs whose output is already present")
    parser.add_argument("--dry-run", action="store_true",
                        help="list the work this invocation would do, then stop")


def shard_label(args: argparse.Namespace) -> str:
    """Readable name of the share of the campaign an invocation takes"""
    parts = ", ".join(str(index) for index in args.shard)
    return f"shard {parts} of {args.shards}"


def shard_tag(args: argparse.Namespace) -> str:
    """The same, for file names"""
    return "-".join(str(index) for index in args.shard)


def report_selection(jobs: Sequence[Job], args: argparse.Namespace, step: str) -> None:
    """Print what this invocation is about to do"""
    total = len(list(iter_jobs()))
    print(f"{step}: {len(jobs)} of {total} campaign jobs "
          f"({shard_label(args)}, {args.workers} worker process(es))",
          flush=True)
    if args.dry_run:
        for job in jobs:
            print(f"    {job.geometry.slug:<34s} density {job.density_percent:>2d}%  "
                  f"-> {job.directory(args.root)}")


def is_reduced(case_directory: Path) -> bool:
    """Whether a load case directory holds every reduced array"""
    return all((Path(case_directory) / f"{name}.txt").is_file()
               for name in REDUCED_ARRAYS + LAST_FRAME_SCALARS)


def write_status(directory: Path, step: str, payload: Dict[str, object]) -> None:
    """Record that a step finished, so a rerun can skip it

    Written last, once the real outputs are on disk, so a job interrupted midway
    is retried rather than silently treated as complete.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f".{step}.done").write_text(json.dumps(payload, indent=2, default=str))


def is_done(directory: Path, step: str) -> bool:
    """Whether the given step already completed in this directory"""
    return (Path(directory) / f".{step}.done").is_file()


@contextmanager
def run_in_directory(directory: Path) -> Iterator[Path]:
    """Context manager that runs a job from inside its own directory

    fedoo writes a temporary _mesh_.npz into the current working directory while
    assembling an fdz archive, so two jobs sharing a working directory will
    clobber each other's temporary file and fail. Every parallel job therefore
    gets its own working directory.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    os.chdir(target)
    try:
        yield target
    finally:
        os.chdir(previous)


# --------------------------------------------------------------------------
# process pool shared by the steps
# --------------------------------------------------------------------------

Payload = TypeVar("Payload")

# Variables the numerical libraries read to size their thread pools.
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS")


def limit_threads(threads: int) -> None:
    """Cap the solver threads of every process started from here on

    Set in the environment rather than through a library call because the jobs
    run in spawned processes, which read these variables when they import numpy
    and the solver. Without the cap each process sizes its pool to the whole
    machine, and a pool of processes oversubscribes the cores many times over.
    """
    for variable in _THREAD_VARIABLES:
        os.environ[variable] = str(max(1, threads))


def _isolated(worker: Callable[[Payload], dict], payload: Payload,
              connection: "Connection[dict, dict]") -> None:
    """Body of one job process: run the worker and send its result back"""
    # own session, so that a timeout can kill the job together with the mmg and
    # gmsh subprocesses it started
    os.setsid()
    try:
        result = worker(payload)
    except BaseException:
        result = {"status": "failed", "error": traceback.format_exc()}
    connection.send(result)
    connection.close()


def _supervise(worker: Callable[[Payload], dict], payload: Payload,
               timeout: float) -> dict:
    """Run one job in a process of its own and wait for it, at most timeout seconds"""
    # spawn rather than fork: gmsh holds global state that does not survive being
    # forked, and a fresh process per job also returns its memory when it ends
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_isolated, args=(worker, payload, sender))
    process.start()
    sender.close()

    result: Optional[dict] = None
    if receiver.poll(timeout if timeout > 0 else None):
        try:
            result = receiver.recv()
        except EOFError:
            # the pipe closed with nothing in it: the process died without
            # raising, which is what a segfault or the OOM killer looks like
            process.join()
            result = {"status": "failed",
                      "error": f"process died without a result, exit code {process.exitcode}"}
    else:
        result = {"status": "failed", "error": f"killed after {timeout:g} s timeout"}

    if process.is_alive() and process.pid is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            # killed before it could open its own session
            process.kill()
    process.join()
    receiver.close()

    return result


def run_pool(worker: Callable[[Payload], dict], payloads: Sequence[Payload],
             workers: int, timeout: float = 0.0) -> Iterator[Tuple[Payload, dict]]:
    """Run every payload through worker, yielding (payload, result) as they finish

    Each job runs in its own process even with a single worker, so a job that
    hangs or crashes the interpreter costs that job only: it is reported as
    failed and the pool moves on. A plain process pool cannot do that, a hung
    task holds its slot for ever and a dead one breaks the whole pool.

    :param worker: function of one payload returning a dict with a "status" key
    :param payloads: the jobs, started in this order
    :param workers: how many jobs run at once
    :param timeout: seconds after which a job is killed, 0 for no limit
    """
    with ThreadPoolExecutor(max_workers=max(1, workers)) as threads:
        futures = {threads.submit(_supervise, worker, payload, timeout): payload
                   for payload in payloads}
        for future in as_completed(futures):
            yield futures[future], future.result()


def record_failure(root: Path, step: str, shard: str, label: str, error: str) -> Path:
    """Append one failure to the step's log straight away

    Written as failures happen rather than at the end of the run, so a run that
    is interrupted still leaves every traceback it had collected.
    """
    report = Path(root) / f"{step}_failures_shard{shard}.log"
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("a") as handle:
        handle.write(f"{label}\n{error}\n\n")
    return report


if __name__ == "__main__":
    geometries = list(iter_geometries())
    jobs = list(iter_jobs())
    print(f"{len(geometries)} geometries "
          f"({len(STRUT_LATTICES)} strut lattices, "
          f"{len(TPMS_SURFACES)} TPMS x {len(TPMS_PART_TYPES)} parts)")
    print(f"{len(DENSITY_PERCENTS)} densities: "
          f"{', '.join(str(d) for d in DENSITY_PERCENTS)} percent")
    print(f"{len(jobs)} meshes, "
          f"{len(jobs)} linear homogenisations, "
          f"{len(jobs) * len(LOAD_CASES)} non linear FEA runs")
    print()
    for geometry in geometries:
        print(f"    {geometry.slug}")
