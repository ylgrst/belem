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
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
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

# Fraction of the range of the field the offset is moved by when the cut is not
# periodic. At 50 percent the offset of a symmetric surface is exactly zero and
# the surface then runs through nodes of the sampling grid, which leaves one
# node on an upper face without its image on the lower one, a gyroid lower
# skeletal for instance. This moves the density by about a hundred thousandth.
OFFSET_NUDGE = 1.0e-5

# The larger move tried when mmg fails on the cut, as it does at every sampling
# on a schwarz_d skeletal at 50 percent with the offset at or near zero. It
# moves the density by about a thousandth, inside DENSITY_TOLERANCE.
MESH_OFFSET_NUDGE = 1.0e-3

# A body holding less than this fraction of the solid is a sliver of the
# sampling and is removed, see check_bodies.
FRAGMENT_FRACTION = 0.01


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


def _periodic_graph(mesh: "pv.UnstructuredGrid"
                    ) -> Tuple["npt.NDArray[np.int64]", List["npt.NDArray[np.int64]"], int]:
    """Edges joining the nodes of each element, and node pairs facing across each axis"""
    import numpy as np

    points = np.asarray(mesh.points)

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

    return cell_edges, image_pairs, len(points)


def _node_labels(cell_edges: "npt.NDArray[np.int64]",
                 image_pairs: List["npt.NDArray[np.int64]"], n_points: int,
                 identified_axes: Tuple[int, ...]) -> "npt.NDArray[np.int32]":
    """Connected component of each node, with the given pairs of faces identified"""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = np.vstack([cell_edges] + [image_pairs[axis] for axis in identified_axes])
    graph = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
                       shape=(n_points, n_points))
    labels: "npt.NDArray[np.int32]" = connected_components(graph, directed=False)[1]
    return labels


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

    cell_edges, image_pairs, n_points = _periodic_graph(mesh)

    # nodes no cell uses would each count as a body of their own
    used = np.zeros(n_points, dtype=bool)
    used[cell_edges.ravel()] = True
    labels = _node_labels(cell_edges, image_pairs, n_points, (0, 1, 2))
    bodies = int(len(np.unique(labels[used])))

    spans = []
    for axis in range(3):
        open_labels = _node_labels(cell_edges, image_pairs, n_points,
                                   tuple(a for a in range(3) if a != axis))
        across = image_pairs[axis]
        spans.append(bool(len(across)) and bool(
            np.any(open_labels[across[:, 0]] == open_labels[across[:, 1]])))

    return bodies, (spans[0], spans[1], spans[2])


def split_bodies(mesh: "pv.UnstructuredGrid") -> List[Tuple[float, "npt.NDArray[np.int64]"]]:
    """The bodies of a periodic cell, largest first, as (volume fraction, cell ids)"""
    import numpy as np

    cell_edges, image_pairs, n_points = _periodic_graph(mesh)
    node_labels = _node_labels(cell_edges, image_pairs, n_points, (0, 1, 2))
    first_nodes = np.concatenate([cells[:, 0] for cells in mesh.cells_dict.values()])
    cell_labels = node_labels[first_nodes]
    volumes = mesh.compute_cell_sizes(length=False, area=False, volume=True)["Volume"]
    total = float(np.sum(volumes))
    bodies = [(float(np.sum(volumes[cell_labels == label])) / total,
               np.flatnonzero(cell_labels == label)) for label in np.unique(cell_labels)]
    return sorted(bodies, key=lambda body: -body[0])


def check_bodies(job: cfg.Job, mesh: "pv.UnstructuredGrid"
                 ) -> Tuple["pv.UnstructuredGrid", int, float]:
    """Keep the load bearing bodies of a cell, or refuse it

    Bodies under FRAGMENT_FRACTION of the solid are slivers the sampling leaves
    where two walls nearly touch, a few thousandths of a percent of the volume
    on a schoen_frd sheet at 45 percent. They carry nothing and would leave the
    stiffness matrix singular, so they are removed.

    Every body left must span all three axes. A cell then made of several of
    them is a set of interpenetrating networks that never touch, two halves of
    the lidinoid upper skeletal for instance: each one carries load on its own,
    and the FEA pins one node of each, see pinned_nodes.

    :return: the mesh without its slivers, the number of bodies kept, and the
        volume fraction removed
    """
    import numpy as np

    bodies = split_bodies(mesh)
    kept = [cells for fraction, cells in bodies if fraction >= FRAGMENT_FRACTION]
    removed = float(sum(fraction for fraction, _ in bodies if fraction < FRAGMENT_FRACTION))
    if len(kept) < len(bodies):
        mesh = _without_point_data(mesh.extract_cells(np.sort(np.concatenate(kept))))
        bodies = split_bodies(mesh)

    for _, cells in bodies:
        part = mesh if len(bodies) == 1 else _without_point_data(mesh.extract_cells(cells))
        _, spans = periodic_connectivity(part)
        if not all(spans):
            missing = ", ".join(name for name, spanned in zip("xyz", spans) if not spanned)
            what = "the cell" if len(bodies) == 1 else f"one of its {len(bodies)} bodies"
            raise ConnectivityError(
                f"{job.label}: {what} is not connected to its neighbours along "
                f"{missing}, it carries no load in that direction"
            )

    return mesh, len(bodies), removed


def drop_orphan_nodes(mesh: "pv.UnstructuredGrid") -> Tuple["pv.UnstructuredGrid", int]:
    """Remove the nodes no element uses

    mmg now and then leaves one behind, inside the cell: one node of 49 203 on a
    lidinoid sheet at 20 percent meshed on curta, and none on the same cell
    meshed on another machine. Such a node has no stiffness, so its row of the
    stiffness matrix is empty and the solver refuses the matrix as singular.

    :return: the mesh without its orphan nodes, and how many were removed
    """
    import numpy as np
    import pyvista as pv

    connectivity = np.asarray(mesh.cell_connectivity)
    used = np.zeros(mesh.n_points, dtype=bool)
    used[connectivity] = True
    orphans = int((~used).sum())
    if not orphans:
        return mesh, 0

    # extract_cells keeps every point, so renumber by hand
    new_index = np.cumsum(used) - 1
    offsets = np.asarray(mesh.offset)
    sizes = np.diff(offsets)
    cells = np.insert(new_index[connectivity], offsets[:-1], sizes)
    clean = pv.UnstructuredGrid(cells, mesh.celltypes, np.asarray(mesh.points)[used])
    return clean, orphans


def pinned_nodes(mesh: "pv.UnstructuredGrid") -> List[int]:
    """One node per body, the one nearest the centre of the cell

    Periodicity leaves each body free to translate. Pinning one node of each
    removes those translations and nothing else: strains and stresses, hence
    the homogenised response, do not change.
    """
    import numpy as np

    points = np.asarray(mesh.points)
    distance = np.linalg.norm(points - np.asarray(cfg.CENTER), axis=1)
    nodes = []
    for _, cells in split_bodies(mesh):
        body_nodes = np.unique(mesh.extract_cells(cells)["vtkOriginalPointIds"])
        nodes.append(int(body_nodes[np.argmin(distance[body_nodes])]))
    return nodes


def _without_point_data(mesh: "pv.UnstructuredGrid") -> "pv.UnstructuredGrid":
    """A mesh extracted from another, without the id arrays VTK attaches to it"""
    import pyvista as pv

    clean = pv.UnstructuredGrid(mesh.cells, mesh.celltypes, mesh.points)
    return clean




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


def neovius(x: "npt.NDArray[np.float64]", y: "npt.NDArray[np.float64]",
            z: "npt.NDArray[np.float64]") -> "npt.NDArray[np.float64]":
    """Neovius surface, 3 (cos x + cos y + cos z) + 4 cos x cos y cos z = 0

    microgen 1.3.2 drops the parentheses and writes 3 cos x + cos y + cos z,
    which is no longer cubic: its skeletal parts then reach the faces normal to
    y and z but not those normal to x. Used in its place until microgen is fixed.
    """
    from numpy import cos

    return 3 * (cos(x) + cos(y) + cos(z)) + 4 * cos(x) * cos(y) * cos(z)


def _tpms(job: cfg.Job, resolution: int = cfg.TPMS_RESOLUTION) -> "Tpms":
    """The microgen TPMS of a job, with its offset still to be solved"""
    from microgen import Tpms
    from microgen.shape import surface_functions

    function = (neovius if job.geometry.name == "neovius"
                else getattr(surface_functions, job.geometry.name))
    tpms = Tpms(
        surface_function=function,
        density=job.density,
        cell_size=cfg.CELL_SIZE,
        resolution=resolution,
    )
    # microgen 1.3.2 brackets the skeletal offset by twice the field extrema,
    # (2 min, 2 max). The upper skeletal, where the field exceeds offset / 2,
    # does go from full to empty over it, but the lower skeletal is where the
    # field stays below -offset / 2 and only empties at -2 min. On a field that
    # is not symmetric the low densities of the lower skeletal fall outside the
    # bracket: schoen_frd runs from -7 to 2, and its lower skeletal still holds
    # 11 percent at the top of the bracket. A bracket symmetric about zero holds
    # every density of both parts, and is the same one on a symmetric field.
    low, high = tpms.offset_lim["skeletal"]
    bound = max(-low, high)
    tpms.offset_lim["skeletal"] = (-bound, bound)
    return tpms


def _build_tpms_grid(job: cfg.Job, resolution: int, nudge: float = 0.0
                     ) -> Tuple["pv.UnstructuredGrid", float, dict]:
    """Cut a TPMS part out of the sampled implicit field, as tetrahedra

    microgen solves the surface offset that gives the requested density on this
    same sampling, so the density of the part is the requested one by
    construction. The field is periodic and the sampling grid symmetric, so the
    cut leaves matching nodes on opposite faces.

    :param nudge: moves the solved offset by this fraction of the range of the
        field before cutting, see OFFSET_NUDGE
    """
    from microgen import Tpms

    tpms = _tpms(job, resolution)
    part = tpms.generate_grid_vtk(type_part=job.geometry.part_type).triangulate()
    offset = float(tpms.offset)
    if nudge:
        low, high = tpms.offset_lim["skeletal"]
        offset += nudge * float(high - low)
        part = Tpms(surface_function=tpms.surface_function, offset=offset,
                    cell_size=cfg.CELL_SIZE, resolution=resolution,
                    ).generate_grid_vtk(type_part=job.geometry.part_type).triangulate()
    achieved = abs(float(part.volume)) / cfg.CELL_SIZE ** 3

    return part, achieved, {"offset": offset, "resolution": resolution}


def _touches_faces(mesh: "pv.UnstructuredGrid") -> bool:
    """Whether any node of the mesh lies on a face of the cell"""
    import numpy as np

    points = np.asarray(mesh.points)
    lower = np.asarray(cfg.CENTER) - 0.5 * cfg.CELL_SIZE
    upper = np.asarray(cfg.CENTER) + 0.5 * cfg.CELL_SIZE
    tolerance = 10.0 ** -PERIODIC_MATCH_DECIMALS
    return bool(np.any(np.abs(points - lower) < tolerance)
                or np.any(np.abs(points - upper) < tolerance))


def _remesh_tpms_grid(job: cfg.Job, hmax: float, hausd: float
                      ) -> Tuple["pv.UnstructuredGrid", "pv.UnstructuredGrid", float, dict]:
    """Cut and remesh a TPMS cell, through the samplings and offsets it may need

    Each sampling of TPMS_RESOLUTIONS is tried in turn. At each one the solved
    offset comes first, then OFFSET_NUDGE when the cut is not periodic, then
    MESH_OFFSET_NUDGE when mmg fails on it. The density of a nudged cut is
    checked like any other, and a nudge that moves it out of tolerance is
    skipped.

    :return: the remeshed cell, the cut it came from, its density and the
        parameters of the cut
    """
    from microgen import external
    from microgen.remesh import (
        OutputMeshNotPeriodicError,
        is_periodic,
        remesh_keeping_periodicity_for_fem,
    )

    error: Exception = RuntimeError(f"{job.label}: no sampling tried")
    for resolution in cfg.TPMS_RESOLUTIONS:
        premesh, achieved, parameters = _build_tpms_grid(job, resolution)
        _check_density(job, achieved)
        if not _touches_faces(premesh):
            raise ConnectivityError(
                f"{job.label}: the part touches no face of the cell, it is an "
                f"island that carries no load")
        nudges = [0.0] if is_periodic(premesh.points, tol=1e-8) else [OFFSET_NUDGE]
        nudges.append(MESH_OFFSET_NUDGE)
        for nudge in nudges:
            if nudge:
                premesh, achieved, parameters = _build_tpms_grid(job, resolution, nudge)
                try:
                    _check_density(job, achieved)
                except DensityError as density_error:
                    error = density_error
                    continue
            if not is_periodic(premesh.points, tol=1e-8):
                error = RuntimeError(f"{job.label}: the cut of the implicit field is "
                                     f"not periodic")
                continue
            try:
                remeshed = remesh_keeping_periodicity_for_fem(
                    input_mesh=premesh, hmax=hmax, hausd=hausd)
            except (external.MmgError, OutputMeshNotPeriodicError,
                    subprocess.TimeoutExpired) as mesh_error:
                error = mesh_error
                continue
            parameters["offset_nudge"] = nudge
            return remeshed, premesh, achieved, parameters
    raise error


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
                # periodicity. A slightly different offset or the next sampling
                # up usually goes through, so try those before giving up.
                external.subprocess = _SubprocessWithTimeout(  # type: ignore[attr-defined]
                    cfg.MMG_TIMEOUT / mesh_scale ** 3)
                remeshed, premesh, achieved, parameters = _remesh_tpms_grid(
                    job, remesh_hmax, remesh_hausd)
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

            remeshed, orphan_nodes = drop_orphan_nodes(remeshed)
            remeshed, bodies, fragments_removed = check_bodies(job, remeshed)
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
            "bodies": bodies,
            "fragments_removed": fragments_removed,
            "orphan_nodes_removed": orphan_nodes,
            "pinned_nodes": pinned_nodes(remeshed),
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
    parser.add_argument("--mesh-scale", type=float, default=None, metavar="FACTOR",
                        help="multiply the gmsh size and the mmg hmax by FACTOR for every "
                             "cell. 1.0 reproduces belem-private's resolution. By default "
                             "each cell takes the scale the convergence check chose for "
                             "it, see article_config.MESH_SCALES_FILE.")
    args = parser.parse_args()

    jobs = cfg.select_jobs(args.shard, args.shards, args.only, args.densities, campaign=True)
    cfg.report_selection(jobs, args, "mesh generation")
    if args.dry_run:
        return

    cfg.limit_threads(args.threads)
    payloads = [(job, args.root, args.force,
                 args.mesh_scale if args.mesh_scale is not None
                 else cfg.mesh_choice(job).mesh_scale)
                for job in jobs]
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
