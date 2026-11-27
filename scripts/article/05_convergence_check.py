"""
Mesh convergence check for the article campaign.

Checking convergence on every geometry, density and load case would cost more
than the campaign it is meant to justify. This exploits the fact that what drives
mesh convergence here is how well the ligament cross section is resolved, which
shows up just as sharply in the linear effective stiffness as in the plastic
response, and a linear homogenisation costs seconds rather than minutes.

So the default sweep is exhaustive in geometry and density but linear only: every
cell, remeshed at each requested scale, homogenised, and the effective cubic
moduli compared between successive scales. That is cheap enough to cover the
whole campaign rather than a sample.

    python 05_convergence_check.py --root /data/convergence

Measured on a body centred cubic cell at 30 percent, effective Young modulus
against the finest mesh tested:

    scale 6.00    10 809 nodes    1.69 percent
    scale 4.00    10 965 nodes    3.53 percent
    scale 3.00    11 116 nodes    5.17 percent
    scale 2.00    13 813 nodes    4.42 percent
    scale 1.50    26 953 nodes    2.37 percent
    scale 1.25    45 339 nodes    1.23 percent
    scale 1.00    88 075 nodes    reference

Scales 6, 4 and 3 all land near 11 000 nodes because the curvature of the ligament
surfaces floors the element size, but they do not agree with each other: only the
element distribution changes, and the modulus scatters over 7 percent between
them. That region is noise rather than a plateau, and scale 6 sitting closest to
the converged value is luck. Monotonic convergence sets in from about scale 2.

The effective shear modulus converges far faster than the Young modulus, 0.54
percent against 4.42 at scale 2, so the Young modulus is what binds. Note that
the Young modulus is still drifting monotonically at scale 1, which is
belem-private's own resolution, so that resolution is itself roughly one to two
percent from converged rather than exact.

Then spot check the non linear response where the linear result converged
slowest, which is where a coarse mesh will actually bite:

    python 05_convergence_check.py --root /data/convergence --mesh-scales 2 1.25 \
        --nonlinear-load-case tension --only gyroid_sheet --densities 5

--report rereads a finished sweep and writes the comparison without recomputing.

Sharding and --workers behave as in the other steps.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import article_config as cfg

HERE = Path(__file__).resolve().parent


def _load(stem: str) -> ModuleType:
    """Import one of the numbered step modules, whose names are not identifiers"""
    path = next(HERE.glob(f"{stem}*.py"))
    spec = importlib.util.spec_from_file_location(f"step_{stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scale_root(root: Path, mesh_scale: float) -> Path:
    """Each mesh scale gets its own tree, so the steps below can be reused as is"""
    return Path(root) / f"scale{mesh_scale:g}"


def run_one(job: cfg.Job, root: Path, mesh_scale: float, force: bool,
            nonlinear_load_case: str, discard_meshes: bool = False) -> dict:
    """Mesh one cell at one scale and homogenise it, optionally one load case too"""
    meshes = _load("01")
    fea = _load("02")

    target = scale_root(root, mesh_scale)
    started = time.time()

    # Nothing left to do when the moduli are already out and no load case is
    # wanted. This is what makes a resumed sweep cheap: --discard-meshes removes
    # the mesh, so without this the rerun would rebuild every mesh it had just
    # deleted purely to skip the homogenisation that follows.
    stiffness = job.directory(target) / "effective_stiffness_tensor.txt"
    mesh_info_file = job.directory(target) / "mesh" / "mesh_info.json"
    if (not force and not nonlinear_load_case
            and stiffness.is_file() and mesh_info_file.is_file()):
        info = json.loads(mesh_info_file.read_text())
        return {"job": job.label, "status": "skipped", "mesh_scale": mesh_scale,
                "n_nodes": info["n_nodes"], "achieved_density": info["achieved_density"],
                "seconds": 0.0, "meshed": "skipped"}

    # a discarded cell keeps its mesh done marker, so force a rebuild when the
    # mesh the linear homogenisation needs is no longer on disk
    remeshed = job.directory(target) / "mesh" / "remeshed.vtk"
    needs_mesh = force or not remeshed.is_file()
    mesh_result = meshes.generate_one(job, target, needs_mesh, mesh_scale)

    linear_task = fea.Task(job, fea.LINEAR_TASK)
    if force or not cfg.is_done(job.directory(target), "linear"):
        fea.run_linear(linear_task, target)
        cfg.write_status(job.directory(target), "linear", {"mesh_scale": mesh_scale})

    if nonlinear_load_case:
        marker = job.directory(target) / nonlinear_load_case
        if force or not cfg.is_done(marker, f"fea_{nonlinear_load_case}"):
            fea.run_load_case(fea.Task(job, nonlinear_load_case), target)
            cfg.write_status(marker, f"fea_{nonlinear_load_case}",
                             {"mesh_scale": mesh_scale})

    info = json.loads((job.directory(target) / "mesh" / "mesh_info.json").read_text())

    if discard_meshes:
        # a sweep keeps only the moduli and the mesh statistics, so the geometry
        # and the meshes themselves are dead weight: one fine TPMS cell is about
        # 266 MB, and the full sweep would need hundreds of gigabytes to hold
        # meshes nothing reads again
        mesh_dir = job.directory(target) / "mesh"
        for leftover in ("shape.step", "mesh.vtk", "remeshed.vtk"):
            (mesh_dir / leftover).unlink(missing_ok=True)
        for scratch in (job.directory(target) / "scratch_linear",):
            if scratch.is_dir():
                for item in scratch.iterdir():
                    item.unlink()
                scratch.rmdir()

    return {
        "job": job.label,
        "status": "done",
        "mesh_scale": mesh_scale,
        "n_nodes": info["n_nodes"],
        "achieved_density": info["achieved_density"],
        "seconds": time.time() - started,
        "meshed": mesh_result["status"],
    }


def _worker(payload: Tuple) -> dict:
    job, root, mesh_scale, force, nonlinear, discard = payload
    try:
        return run_one(job, root, mesh_scale, force, nonlinear, discard)
    except Exception:
        return {"job": job.label, "mesh_scale": mesh_scale,
                "status": "failed", "error": traceback.format_exc()}


def cubic_moduli(stiffness_file: Path) -> Tuple[float, float, float]:
    """Effective Young modulus, Poisson ratio and shear modulus of a cubic cell"""
    import numpy as np
    from simcoon import simmit as sim

    # L_cubic_props returns a (3, 1) array, hence the indexing
    young, poisson, shear = sim.L_cubic_props(np.loadtxt(stiffness_file))

    return float(young[0]), float(poisson[0]), float(shear[0])


def build_report(jobs: Sequence[cfg.Job], root: Path,
                 mesh_scales: Sequence[float]) -> List[dict]:
    """Compare the effective moduli across mesh scales, finest scale as reference

    A small mesh scale means a fine mesh, so the finest available scale is the
    reference and every coarser one is reported as a relative deviation from it.
    """
    finest = min(mesh_scales)
    rows: List[dict] = []

    for job in jobs:
        reference = None
        reference_file = job.directory(scale_root(root, finest)) / "effective_stiffness_tensor.txt"
        if reference_file.is_file():
            reference = cubic_moduli(reference_file)

        for mesh_scale in sorted(mesh_scales, reverse=True):
            directory = job.directory(scale_root(root, mesh_scale))
            stiffness_file = directory / "effective_stiffness_tensor.txt"
            mesh_info = directory / "mesh" / "mesh_info.json"
            if not stiffness_file.is_file() or not mesh_info.is_file():
                continue

            young, poisson, shear = cubic_moduli(stiffness_file)
            info = json.loads(mesh_info.read_text())
            row = {
                "geometry": job.geometry.slug,
                "density_percent": job.density_percent,
                "mesh_scale": mesh_scale,
                "n_nodes": info["n_nodes"],
                "achieved_density": round(info["achieved_density"], 5),
                "young": round(young, 3),
                "poisson": round(poisson, 5),
                "shear": round(shear, 3),
            }
            if reference is not None and mesh_scale != finest:
                row["young_deviation"] = round(abs(young - reference[0]) / reference[0], 5)
                row["shear_deviation"] = round(abs(shear - reference[2]) / reference[2], 5)
            else:
                row["young_deviation"] = 0.0
                row["shear_deviation"] = 0.0
            rows.append(row)

    return rows


def write_report(rows: List[dict], root: Path, tolerance: float) -> None:
    """Write the comparison table and the coarsest scale that meets the tolerance"""
    if not rows:
        print("no results found to report on")
        return

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fields = ["geometry", "density_percent", "mesh_scale", "n_nodes", "achieved_density",
              "young", "poisson", "shear", "young_deviation", "shear_deviation"]
    table = root / "convergence.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # coarsest scale, so cheapest, that stays within tolerance of the finest one
    acceptable: Dict[Tuple[str, int], float] = {}
    worst: Dict[Tuple[str, int], float] = {}
    for row in rows:
        key = (row["geometry"], row["density_percent"])
        deviation = max(row["young_deviation"], row["shear_deviation"])
        worst[key] = max(worst.get(key, 0.0), deviation)
        if deviation <= tolerance:
            acceptable[key] = max(acceptable.get(key, 0.0), row["mesh_scale"])

    summary = root / "convergence_summary.txt"
    lines = [
        f"Coarsest mesh scale within {100 * tolerance:.1f} percent of the finest one",
        f"for the effective Young and shear moduli. {len(worst)} cells.",
        "",
        f"{'geometry':<34s} {'density':>8s} {'scale':>7s} {'worst dev':>10s}",
    ]
    for key in sorted(worst):
        chosen = acceptable.get(key)
        lines.append(f"{key[0]:<34s} {key[1]:>7d}% "
                     f"{('%.4g' % chosen) if chosen else 'none':>7s} "
                     f"{100 * worst[key]:>9.2f}%")

    unconverged = [k for k in worst if k not in acceptable]
    lines += ["", f"{len(unconverged)} cells met the tolerance at no tested scale."]
    if unconverged:
        lines.append("Those need a finer scale, or a non linear spot check:")
        lines += [f"    {g} at {d} percent" for g, d in sorted(unconverged)]
    if acceptable:
        lines += ["",
                  f"Coarsest scale acceptable everywhere it converged: "
                  f"{min(acceptable.values()):g}",
                  "Use that as --mesh-scale for the campaign, and report it."]

    summary.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\ntable written to {table}")
    print(f"summary written to {summary}")


# Order of convergence of the effective moduli with the mesh scale, for the
# Richardson extrapolation below. Over the sweep the order observed on three
# successive scales has a median of 1.75 on scales 1.5, 1.25 and 1, and 1.84 on
# 1.25, 1 and 0.75. A lower order extrapolates further, so 1.6 errs towards
# overestimating the error.
CONVERGENCE_ORDER = 1.6


def choose_mesh_scales(rows: List[dict], output: Path, tolerance: float) -> None:
    """Write the mesh scale of every cell, the table article_config reads

    The converged moduli are extrapolated from the two finest scales of the
    cell, and the error of each scale is its largest deviation from them, over
    the Young and shear moduli. The cell gets the coarsest scale within
    tolerance. A cell no scale of which is within tolerance gets its finest
    one, marked as not converged, with its error. A cell with fewer than two
    scales cannot be extrapolated and is left out, as are those that never
    meshed.
    """
    by_cell: Dict[Tuple[str, int], Dict[float, dict]] = {}
    for row in rows:
        by_cell.setdefault((row["geometry"], row["density_percent"]), {})[row["mesh_scale"]] = row

    choices: List[dict] = []
    for (geometry, density), scales in by_cell.items():
        if len(scales) < 2:
            continue
        finest, next_finest = sorted(scales)[:2]
        ratio = (next_finest / finest) ** CONVERGENCE_ORDER - 1.0
        errors: Dict[float, float] = {}
        for mesh_scale, row in scales.items():
            error = 0.0
            for modulus in ("young", "shear"):
                fine, coarse = scales[finest][modulus], scales[next_finest][modulus]
                converged_value = fine + (fine - coarse) / ratio
                error = max(error, abs(row[modulus] - converged_value) / abs(converged_value))
            errors[mesh_scale] = error
        within = [scale for scale, error in errors.items() if error <= tolerance]
        chosen = max(within) if within else finest
        choices.append({
            "geometry": geometry,
            "density_percent": density,
            "mesh_scale": chosen,
            "estimated_error": round(errors[chosen], 5),
            "converged": "true" if within else "false",
            "n_nodes": scales[chosen]["n_nodes"],
            "finest_scale": finest,
        })

    with Path(output).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(choices[0]))
        writer.writeheader()
        writer.writerows(choices)

    converged = [c for c in choices if c["converged"] == "true"]
    print(f"\n{len(choices)} cells, {len(converged)} within {100 * tolerance:g} percent:")
    for scale in sorted({c["mesh_scale"] for c in choices}, reverse=True):
        print(f"    scale {scale:<5g} {sum(c['mesh_scale'] == scale for c in converged):4d}")
    print(f"    not converged {len(choices) - len(converged)}, "
          f"worst estimated error {100 * max(c['estimated_error'] for c in choices):.1f} percent")
    print(f"mesh scales written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cfg.add_common_arguments(parser)
    parser.add_argument("--mesh-scales", type=float, nargs="+",
                        default=[2.0, 1.5, 1.25, 1.0], metavar="SCALE",
                        help="mesh scales to compare; smaller is finer, and the finest "
                             "one is the reference. The knob saturates above about 2: "
                             "the curvature of the ligament surfaces sets a floor on the "
                             "element size, so scales 3, 4 and 6 all give a mesh of much "
                             "the same size, but with arbitrarily different element "
                             "distributions and results scattering over several percent. "
                             "The useful range lies between 1 and 2.")
    parser.add_argument("--nonlinear-load-case", default="", metavar="NAME",
                        choices=[""] + list(cfg.LOAD_CASES),
                        help="also run this load case at each scale, for spot checks")
    parser.add_argument("--tolerance", type=float, default=0.02,
                        help="relative deviation accepted on the effective moduli")
    parser.add_argument("--discard-meshes", action="store_true",
                        help="delete the CAD and the meshes once the moduli are out. "
                             "A sweep reads none of them again and a fine TPMS cell is "
                             "about 266 MB, so a full sweep otherwise needs hundreds of "
                             "gigabytes. Incompatible with --nonlinear-load-case reruns, "
                             "which need the mesh to still be there.")
    parser.add_argument("--report", action="store_true",
                        help="only rebuild the comparison from results already on disk")
    parser.add_argument("--choose-scales", type=Path, metavar="CSV", nargs="?",
                        const=cfg.MESH_SCALES_FILE,
                        help="with --report, also write the mesh scale of every cell, to "
                             "article_config.MESH_SCALES_FILE by default, choosing within "
                             "article_config.MESH_TOLERANCE")
    args = parser.parse_args()

    jobs = cfg.select_jobs(args.shard, args.shards, args.only, args.densities)

    if args.report:
        rows = build_report(jobs, args.root, args.mesh_scales)
        write_report(rows, args.root, args.tolerance)
        if args.choose_scales:
            choose_mesh_scales(rows, args.choose_scales, cfg.MESH_TOLERANCE)
        return

    # coarsest first: the cheap scales finish early and expose failures sooner
    payloads = [(job, args.root, scale, args.force, args.nonlinear_load_case,
                 args.discard_meshes)
                for scale in sorted(args.mesh_scales, reverse=True)
                for job in jobs]

    print(f"convergence: {len(jobs)} cells at {len(args.mesh_scales)} mesh scales "
          f"= {len(payloads)} runs "
          f"({cfg.shard_label(args)}, {args.workers} worker process(es))",
          flush=True)
    if args.nonlinear_load_case:
        print(f"including the {args.nonlinear_load_case} load case at each scale", flush=True)
    if args.dry_run:
        for job, _, scale, *_ in payloads:
            print(f"    {job.geometry.slug:<34s} {job.density_percent:>2d}%  scale {scale:g}")
        return

    cfg.limit_threads(args.threads)
    failed = 0
    done = 0
    report: Optional[Path] = None
    for payload, result in cfg.run_pool(_worker, payloads, args.workers, args.timeout):
        done += 1
        job, _, scale, *_ = payload
        if result["status"] == "failed":
            failed += 1
            report = cfg.record_failure(args.root, "convergence", cfg.shard_tag(args),
                                        f"{job.label} scale {scale:g}", result["error"])
            print(f"[{done}/{len(payloads)}] FAILED  {job.label} scale {scale:g}", flush=True)
        elif result["status"] == "skipped":
            print(f"[{done}/{len(payloads)}] skipped {job.label} scale {scale:g}", flush=True)
        else:
            print(f"[{done}/{len(payloads)}] {job.label:<44s} scale {scale:<4g} "
                  f"{result['n_nodes']:>7d} nodes  {result['seconds']:6.1f}s", flush=True)

    print(f"\ncompleted {len(payloads) - failed} of {len(payloads)}, {failed} failed\n")
    if failed:
        print(f"failure details written to {report}")

    write_report(build_report(jobs, args.root, args.mesh_scales), args.root, args.tolerance)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
