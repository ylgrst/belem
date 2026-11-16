"""
Step 1 of the article campaign: generate one periodic mesh per geometry and density.

Strut lattices follow the meshing recipe of belem-private's lattice_cadgen:
build the unit cell as CAD, export it to STEP, mesh it periodically with gmsh,
then remesh with mmg while keeping the periodicity, which is what makes the mesh
usable with fedoo's periodic boundary conditions.

TPMS cells are meshed straight from the implicit field by default, see
article_config.TPMS_ROUTE for why and for how to get the CAD recipe back.

A mesh is only marked as done once it has passed two checks: the density it
reaches is the one asked for, and the cell is a single connected body once its
opposite faces are identified. A cell failing either is a failed job, not a
campaign point.

Run one shard per machine or container, for example across four machines:

    python 01_generate_meshes.py --root /data/article --shard 0 --shards 4 --workers 8
    python 01_generate_meshes.py --root /data/article --shard 1 --shards 4 --workers 8
    ...

Jobs already meshed are skipped, so an interrupted run is resumed by repeating
the same command.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.resources
import json
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Tuple

if TYPE_CHECKING:
    import pyvista as pv
    from microgen import Tpms

sys.path.insert(0, str(Path(__file__).resolve().parent))

import article_config as cfg

# belem ships the radius to density fit for the strut lattices measured on a 4 mm
# cell. Density depends only on the ratio of strut radius to cell size, so the
# radius for another cell size is the fitted one scaled by the size ratio.
REFERENCE_LATTICE_CELL_SIZE = 4.0

# The fit gives a good first radius but not an exact density. One or two
# multiplicative corrections on the measured volume close the gap; density grows
# roughly as the square of the radius for slender struts, which is what the
# correction exponent below assumes.
DENSITY_TOLERANCE = 0.002
MAX_DENSITY_REFINEMENTS = 3

# A coarse mesh facets curved surfaces from the inside and so holds less material
# than the geometry it approximates: one percent on a strut lattice at 30 percent
# and mesh scale 2, eleven percent on the slender struts of an octet truss at 5
# percent. That loss is a discretisation error, which the convergence check
# measures through the moduli, so it is recorded in mesh_info.json and not
# refused. This relative tolerance only catches a mesh that lost part of the cell.
MESH_DENSITY_RELATIVE_TOLERANCE = 0.25

# Two nodes on opposite faces are images of each other when their in-plane
# coordinates agree to this many decimals, in mm.
PERIODIC_MATCH_DECIMALS = 6


class _SubprocessWithTimeout:
    """Stand in for the subprocess module that bounds every mmg call

    microgen starts mmg through subprocess.check_output with no time limit, and
    mmg sometimes never returns. Swapped in for microgen.external's reference to
    the module, inside the process of one job only, this turns a stuck mmg into
    a TimeoutExpired the job can react to.
    """

    def __init__(self, timeout: float) -> None:
        self._timeout = timeout

    def check_output(self, *args: object, **kwargs: object) -> object:
        kwargs.setdefault("timeout", self._timeout)
        return subprocess.check_output(*args, **kwargs)  # type: ignore[call-overload]

    def __getattr__(self, name: str) -> object:
        return getattr(subprocess, name)


class DensityError(RuntimeError):
    """The cell built does not have the density that was asked for"""


class ConnectivityError(RuntimeError):
    """The cell is not a single body once its opposite faces are identified"""


def _check_density(job: cfg.Job, achieved: float) -> None:
    """Refuse a cell whose density is not the one of the campaign point

    Applies to every geometry. A TPMS part can come out wrong without any error
    being raised: a sheet thinner than the sampling grid, or a skeletal part
    below the density at which it pinches off into separate islands, both give a
    solid whose volume has little to do with the target.
    """
    if not abs(achieved - job.density) <= DENSITY_TOLERANCE:
        raise DensityError(
            f"{job.label}: density {achieved:.4f} achieved for {job.density:.4f} asked, "
            f"off by more than the {DENSITY_TOLERANCE} tolerance"
        )


def periodic_connectivity(mesh: "pv.UnstructuredGrid") -> Tuple[int, Tuple[bool, bool, bool]]:
    """Number of connected bodies in a periodic cell, and whether it spans each axis

    Bodies are counted with the opposite faces of the cell identified,
    because a unit cell is routinely made of several pieces that only join
    through the periodicity, a strut cut by a face for instance. More than one
    body after that identification means loose material, which leaves the
    stiffness matrix singular.

    One body is not enough. The eight corner pieces of a cell are a single body
    under periodicity even when nothing links that body to its own images in
    the neighbouring cells, and such a cell carries no load at all. So the cell
    must also span each axis: with the identification of that one pair of faces
    left out, some node of the lower face must still be connected to its image
    on the upper face.
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points = np.asarray(mesh.points)
    n_points = len(points)

    # a star of edges from the first node of each cell connects its nodes
    cell_rows = []
    cell_cols = []
    for cells in mesh.cells_dict.values():
        for column in range(1, cells.shape[1]):
            cell_rows.append(cells[:, 0])
            cell_cols.append(cells[:, column])
    cell_edges = np.column_stack([np.concatenate(cell_rows), np.concatenate(cell_cols)])

    # The faces are those of the cell, not of the bounding box of the mesh: a
    # blob floating in the middle of the cell has a bounding box too, and its
    # extreme nodes must not pass for nodes on a periodic face.
    lower = np.asarray(cfg.CENTER) - 0.5 * cfg.CELL_SIZE
    upper = np.asarray(cfg.CENTER) + 0.5 * cfg.CELL_SIZE
    tolerance = 10.0 ** -PERIODIC_MATCH_DECIMALS
    image_pairs = []
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        on_lower = np.flatnonzero(np.abs(points[:, axis] - lower[axis]) < tolerance)
        on_upper = np.flatnonzero(np.abs(points[:, axis] - upper[axis]) < tolerance)
        images = {tuple(key): node for key, node in
                  zip(np.round(points[on_upper][:, others], PERIODIC_MATCH_DECIMALS).tolist(),
                      on_upper.tolist())}
        keys = np.round(points[on_lower][:, others], PERIODIC_MATCH_DECIMALS).tolist()
        pairs = [(node, images[tuple(key)]) for node, key in zip(on_lower.tolist(), keys)
                 if tuple(key) in images]
        image_pairs.append(np.asarray(pairs, dtype=np.int64).reshape(-1, 2))

    def labels(identified_axes: Tuple[int, ...]) -> "np.ndarray":
        edges = np.vstack([cell_edges] + [image_pairs[axis] for axis in identified_axes])
        graph = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
                           shape=(n_points, n_points))
        return connected_components(graph, directed=False)[1]

    # nodes no cell uses would each count as a body of their own
    used = np.zeros(n_points, dtype=bool)
    used[cell_edges.ravel()] = True
    bodies = int(len(np.unique(labels((0, 1, 2))[used])))

    spans = []
    for axis in range(3):
        open_labels = labels(tuple(a for a in range(3) if a != axis))
        across = image_pairs[axis]
        spans.append(bool(len(across)) and bool(
            np.any(open_labels[across[:, 0]] == open_labels[across[:, 1]])))

    return bodies, (spans[0], spans[1], spans[2])


def _lattice_radius_fit(name: str) -> Callable[[float], float]:
    """Return belem's fitted radius(density) model for one lattice family"""
    import belem
    from belem.utils import compute_density_offset_polyfit_from_dataset_json_file

    dataset = str(importlib.resources.files(belem) / "data"
                  / "radius_densities_lattice_cell_size_4.json")
    return compute_density_offset_polyfit_from_dataset_json_file(dataset)[name]


def _build_lattice(job: cfg.Job) -> Tuple[object, float, dict]:
    """Build a strut lattice at the requested density

    :return: the CAD shape, the density achieved, and the parameters used
    """
    lattice_class = getattr(importlib.import_module("belem.latticegen"), job.geometry.name)
    cell_volume = cfg.CELL_SIZE ** 3

    radius = float(_lattice_radius_fit(job.geometry.name)(job.density))
    radius *= cfg.CELL_SIZE / REFERENCE_LATTICE_CELL_SIZE

    shape = None
    achieved = float("nan")
    for _ in range(MAX_DENSITY_REFINEMENTS):
        shape = lattice_class(strut_radius=radius, cell_size=cfg.CELL_SIZE,
                              center=cfg.CENTER).generate()
        achieved = shape.Volume() / cell_volume
        if abs(achieved - job.density) <= DENSITY_TOLERANCE:
            break
        # density scales roughly with the square of the radius
        radius *= (job.density / achieved) ** 0.5

    return shape, achieved, {"strut_radius": radius}


def _tpms(job: cfg.Job, resolution: int = cfg.TPMS_RESOLUTION) -> "Tpms":
    """The microgen TPMS of a job, with its offset still to be solved"""
    from microgen import Tpms
    from microgen.shape import surface_functions

    return Tpms(
        surface_function=getattr(surface_functions, job.geometry.name),
        density=job.density,
        cell_size=cfg.CELL_SIZE,
        resolution=resolution,
    )


def _build_tpms_grid(job: cfg.Job,
                     resolution: int) -> Tuple["pv.UnstructuredGrid", float, dict]:
    """Cut a TPMS part out of the sampled implicit field, as tetrahedra

    microgen solves the surface offset that gives the requested density on this
    same sampling, so the density of the part is the requested one by
    construction. The field is periodic and the sampling grid symmetric, so the
    cut leaves matching nodes on opposite faces.
    """
    tpms = _tpms(job, resolution)
    part = tpms.generate_grid_vtk(type_part=job.geometry.part_type).triangulate()
    achieved = abs(float(part.volume)) / cfg.CELL_SIZE ** 3

    return part, achieved, {"offset": float(tpms.offset), "resolution": resolution}


def _build_tpms(job: cfg.Job) -> Tuple[object, float, dict]:
    """Build a TPMS part at the requested density

    microgen solves the surface offset that gives the requested density, so no
    external offset to density dataset is needed and any cell size works.
    """
    tpms = _tpms(job)
    shape = tpms.generate(type_part=job.geometry.part_type)
    achieved = shape.Volume() / cfg.CELL_SIZE ** 3

    return shape, achieved, {"offset": float(tpms.offset),
                             "resolution": cfg.TPMS_RESOLUTION}


def generate_one(job: cfg.Job, root: Path, force: bool, mesh_scale: float = 1.0) -> dict:
    """Mesh a single geometry at a single density

    Runs entirely inside the job directory: gmsh and mmg both drop intermediate
    files into the working directory, so parallel jobs must not share one.
    """
    directory = job.directory(root)
    mesh_dir = directory / "mesh"
    if not force and cfg.is_done(mesh_dir, "mesh"):
        return {"job": job.label, "status": "skipped"}

    import cadquery as cq
    import pyvista as pv
    from microgen import Phase, Rve, mesh_periodic
    from microgen.mesh import is_periodic
    from microgen import external
    from microgen.remesh import OutputMeshNotPeriodicError, remesh_keeping_periodicity_for_fem

    started = time.time()
    # microgen's remesher leaves its intermediate .mesh files behind in the
    # temporary directory, tens of megabytes per cell, so give it one that goes
    # away with the job instead of filling /tmp over a campaign
    scratch = mesh_dir / "tmp"
    previous_tempdir = tempfile.tempdir
    with cfg.run_in_directory(mesh_dir):
        scratch.mkdir(exist_ok=True)
        tempfile.tempdir = str(scratch)
        try:
            route = "cad" if job.geometry.kind == "lattice" else cfg.TPMS_ROUTE
            remesh_hausd = cfg.REMESH_HAUSD_RATIO * cfg.CELL_SIZE * mesh_scale
            if job.geometry.kind == "lattice":
                remesh_hmax = cfg.LATTICE_REMESH_HMAX_RATIO * cfg.CELL_SIZE * mesh_scale
                mesh_size = cfg.LATTICE_MESH_SIZE_RATIO * cfg.CELL_SIZE * mesh_scale
            else:
                remesh_hmax = cfg.TPMS_REMESH_HMAX_RATIO * cfg.CELL_SIZE * mesh_scale
                mesh_size = cfg.TPMS_MESH_SIZE_RATIO * cfg.CELL_SIZE * mesh_scale

            if route == "grid":
                # mmg now and then fails on the cut of one particular sampling:
                # it stops, never returns, or gives back a mesh that lost its
                # periodicity. The next sampling up usually goes through, so try
                # those before giving the cell up.
                external.subprocess = _SubprocessWithTimeout(  # type: ignore[attr-defined]
                    cfg.MMG_TIMEOUT / mesh_scale ** 3)
                for attempt, resolution in enumerate(cfg.TPMS_RESOLUTIONS):
                    last_attempt = attempt == len(cfg.TPMS_RESOLUTIONS) - 1
                    premesh, achieved, parameters = _build_tpms_grid(job, resolution)
                    _check_density(job, achieved)
                    if not is_periodic(premesh.points, tol=1e-8):
                        if last_attempt:
                            raise RuntimeError(f"{job.label}: the cut of the implicit "
                                               f"field is not periodic")
                        continue
                    try:
                        remeshed = remesh_keeping_periodicity_for_fem(
                            input_mesh=premesh, hmax=remesh_hmax, hausd=remesh_hausd)
                        break
                    except (external.MmgError, OutputMeshNotPeriodicError,
                            subprocess.TimeoutExpired):
                        if last_attempt:
                            raise
            else:
                if job.geometry.kind == "lattice":
                    shape, achieved, parameters = _build_lattice(job)
                else:
                    shape, achieved, parameters = _build_tpms(job)
                _check_density(job, achieved)

                cq.exporters.export(shape, "shape.step")
                rve = Rve(dim=cfg.CELL_SIZE, center=cfg.CENTER)
                mesh_periodic(mesh_file="shape.step", rve=rve, list_phases=[Phase(shape)],
                              size=mesh_size, order=1, output_file="mesh.vtk")
                premesh = pv.read("mesh.vtk")
                parameters["mesh_size"] = mesh_size
                remeshed = remesh_keeping_periodicity_for_fem(
                    input_mesh=premesh, hmax=remesh_hmax, hausd=remesh_hausd)

            bodies, spans = periodic_connectivity(remeshed)
            if bodies != 1:
                raise ConnectivityError(
                    f"{job.label}: {bodies} separate bodies once opposite faces are "
                    f"identified, this is not a connected structure"
                )
            if not all(spans):
                missing = ", ".join(name for name, spanned in zip("xyz", spans) if not spanned)
                raise ConnectivityError(
                    f"{job.label}: the cell is not connected to its neighbours along "
                    f"{missing}, it carries no load in that direction"
                )
            # the mesh is what the FEA sees, so its density is checked as well
            mesh_density = float(remeshed.volume) / cfg.CELL_SIZE ** 3
            if (abs(mesh_density - job.density)
                    > MESH_DENSITY_RELATIVE_TOLERANCE * job.density):
                raise DensityError(
                    f"{job.label}: the mesh has density {mesh_density:.4f} for "
                    f"{job.density:.4f} asked"
                )

            remeshed.save("remeshed.vtk")
        finally:
            tempfile.tempdir = previous_tempdir
            shutil.rmtree(scratch, ignore_errors=True)

        info = {
            "geometry": job.geometry.slug,
            "kind": job.geometry.kind,
            "surface_or_class": job.geometry.name,
            "part_type": job.geometry.part_type,
            "route": route,
            "cell_size": cfg.CELL_SIZE,
            "target_density": job.density,
            "achieved_density": achieved,
            "density_error": achieved - job.density,
            "mesh_density": mesh_density,
            "mesh_scale": mesh_scale,
            "remesh_hmax": remesh_hmax,
            "remesh_hausd": remesh_hausd,
            "n_nodes": int(remeshed.n_points),
            "n_cells": int(remeshed.n_cells),
            "mesh_volume": float(remeshed.volume),
            "seconds": time.time() - started,
            **parameters,
        }
        Path("mesh_info.json").write_text(json.dumps(info, indent=2))

    cfg.write_status(mesh_dir, "mesh", info)

    return {"job": job.label, "status": "done", **info}


def _worker(payload: Tuple[cfg.Job, Path, bool, float]) -> dict:
    job, root, force, mesh_scale = payload
    try:
        return generate_one(job, root, force, mesh_scale)
    except Exception:
        return {"job": job.label, "status": "failed", "error": traceback.format_exc()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cfg.add_common_arguments(parser)
    parser.add_argument("--mesh-scale", type=float, default=cfg.MESH_SCALE, metavar="FACTOR",
                        help="multiply the gmsh size and the mmg hmax by FACTOR. "
                             "1.0 reproduces belem-private's resolution. Defaults to "
                             "article_config.MESH_SCALE, the value the convergence "
                             "check settled on.")
    args = parser.parse_args()

    jobs = cfg.select_jobs(args.shard, args.shards, args.only, args.densities)
    cfg.report_selection(jobs, args, "mesh generation")
    if args.dry_run:
        return

    cfg.limit_threads(args.threads)
    payloads = [(job, args.root, args.force, args.mesh_scale) for job in jobs]
    failed = 0
    done = 0
    report: Optional[Path] = None
    for payload, result in cfg.run_pool(_worker, payloads, args.workers, args.timeout):
        done += 1
        label = payload[0].label
        if result["status"] == "failed":
            failed += 1
            report = cfg.record_failure(args.root, "mesh", cfg.shard_tag(args), label, result["error"])
            print(f"[{done}/{len(jobs)}] FAILED  {label}", flush=True)
        elif result["status"] == "skipped":
            print(f"[{done}/{len(jobs)}] skipped {label}", flush=True)
        else:
            print(f"[{done}/{len(jobs)}] {label:<44s} "
                  f"density {100 * result['achieved_density']:5.2f}% "
                  f"(target {100 * result['target_density']:.0f}%)  "
                  f"{result['n_nodes']:>7d} nodes  {result['seconds']:6.1f}s", flush=True)

    print(f"\nmeshed {len(jobs) - failed} of {len(jobs)}, {failed} failed")
    if failed:
        print(f"failure details written to {report}")
        sys.exit(1)


if __name__ == "__main__":
    main()
