# Article campaign

A full factorial homogenisation study: every strut based lattice and every TPMS
part microgen offers, in a 5 mm cubic RVE, at ten densities from 5 to 50 percent,
in an additively manufactured nickel superalloy.

| | count |
| --- | --- |
| strut lattices | 5 |
| TPMS surfaces x parts | 11 x 3 = 33 |
| geometries | 38 |
| densities | 10 (5 to 50 percent in steps of 5) |
| cells, a geometry at a density | 380 |
| cells that are structures, see Which cells exist | 303 |
| non linear FEA runs | 2727 (9 load cases for each of those) |

`python article_config.py` prints the campaign, `python materials/inconel718.py`
prints the material. Both are as built, see Bulk material below.

## The four steps

Run them in order; each reads what the previous one wrote.

| script | produces |
| --- | --- |
| `01_generate_meshes.py` | periodic mesh, achieved density, checked for connectivity |
| `02_run_all_fea_computations.py` | effective stiffness tensor, reduced arrays of the 9 non linear runs |
| `03_postprocess_all.py` | response and hardening plots, yield surface |
| `04_identify_homogenized_law.py` | identified EPCHG parameters, fit quality plots |

`launch_campaign.sh` runs the four of them for one machine's share of the
campaign, and `curta_campaign.sbatch` does the same for one cell per Slurm array
task. See Running the campaign below.

`05_convergence_check.py` sits beside them rather than in the chain. Checking
convergence on every geometry, density and load case would cost more than the
campaign it justifies, so it exploits the fact that mesh convergence here is set
by how well the ligament cross section is resolved, which already shows in the
linear effective stiffness at seconds per run instead of hours. The default
sweep is therefore exhaustive in geometry and density but linear only, and
`--report --choose-scales` turns it into the mesh scale of every cell, see Mesh
resolution. The plastic response converges more slowly than the moduli, so
`--nonlinear-load-case` adds a load case per scale for spot checks, and the
tolerance on the moduli is set from one.

Steps 2, 3 and 4 refuse to start on a cell whose inputs are missing, and name what
to run first.

## Which cells exist

Not every geometry is a structure at every density, and the mesh step refuses
the ones that are not rather than hand the solver something meaningless. A cell
is kept only if

* the density reached is the one asked for, to 0.002,
* it touches the faces of the cell, rather than float inside it as an island,
* once opposite faces are identified, every body it is made of is connected to
  its own images in the neighbouring cells along x, y and z.

Bodies under 1 percent of the solid are slivers the sampling leaves where two
walls nearly touch, and are removed first: a few thousandths of a percent of the
volume on a schoen_frd sheet at 45 percent. A cell may then hold several bodies
that each span the three axes and never touch, the interpenetrating networks of
a lidinoid upper skeletal for instance. Each carries load on its own, and the
FEA blocks one node of each to remove its rigid translation. fedoo's
homogenisation, which imposes macroscopic stresses, comes out 9 percent low on
such a cell, so for those cells the stiffness comes from six runs at imposed
macroscopic strain, which reproduce the sum of the networks computed apart to
1e-13.

The last two are what the skeletal parts of the TPMS fail at low density. The
level set that defines a skeletal part shrinks as the density drops and at some
point pinches off. For schwarz_p this happens at 21.3 percent, the volume
fraction of cos x + cos y + cos z > 1: below it each cell holds one blob that
touches nothing. The linear step adds a last guard and refuses an effective
stiffness tensor that is not positive definite.

303 of the 380 cells are kept: all 50 strut lattice cells, and 253 of the 330
TPMS cells. The 77 others are all skeletal parts, and all fail for a physical
reason rather than a meshing one: 8 are islands, 35 hold a body that is
connected to its images along no axis, and 34 are not connected along one axis
or more. The honeycomb skeletal parts are prisms along x, connected along x
only. `campaign_cells.py` lists the kept cells.

| part | densities left out, percent | reason |
| --- | --- | --- |
| honeycomb, both skeletal | 5 to 45 | connected along x only |
| pmy, both skeletal | 5 to 30 | isolated body |
| schoen_frd upper skeletal | 5 to 30 | isolated body |
| neovius lower skeletal | 5 to 30 | not connected |
| neovius upper skeletal | 5 to 30 | island to 25, not connected at 30 |
| lidinoid lower skeletal | 5 to 25 | isolated body |
| schwarz_p, both skeletal | 5 to 20 | not connected |
| schoen_frd lower skeletal | 5 to 20 | isolated body |
| fischer_koch_s, both skeletal | 5 and 10 | isolated body |
| schoen_iwp lower skeletal | 5 and 10 | isolated body |
| split_p lower skeletal | 5 and 10 | isolated body |
| lidinoid upper skeletal | 5 | not connected |
| schwarz_d, both skeletal | 5 | island |
| split_p upper skeletal | 5 | island |

Two errors of microgen 1.3.2 are worked around in `01_generate_meshes.py`
rather than fixed there. Its neovius function reads 3 cos x + cos y + cos z +
4 cos x cos y cos z, which is not cubic; the script uses 3 (cos x + cos y +
cos z) + 4 cos x cos y cos z. And it brackets the offset of a skeletal part by
twice the extrema of the field, which misses the low densities of the lower
skeletal on a field that is not symmetric: schoen_frd runs from -7 to 2, and
its lower skeletal still holds 11 percent at the end of the bracket. The script
brackets symmetrically about zero.

## How a TPMS cell is meshed

Strut lattices follow belem-private's recipe: CAD, STEP, gmsh, then mmg keeping
the periodicity. TPMS cells skip the CAD: the part is cut out of the sampled
implicit field as tetrahedra and handed to the same mmg remeshing. Both routes
start from the same sampled surfaces, and at 30 percent and mesh scale 2 they
give the same effective Young modulus to 0.06 percent for the gyroid sheet, 0.01
for the neovius sheet and 0.04 for the schwarz_p upper skeletal.

The CAD route builds one CAD face per sampled triangle, and that is where it
breaks down: schwarz_d gives STEP files above 100 MB that gmsh does not get
through, the upper skeletal parts of schoen_frd and schoen_iwp fail to sew into
a shell at any resolution, and a cell that does work takes five to ten times
longer. `TPMS_ROUTE = "cad"` in `article_config.py` brings it back.

mmg sometimes fails on the cut of one particular sampling, by stopping, never
returning, or returning a mesh that lost its periodicity. Each mmg call is
bounded in time and such a cell is retried at 60 then 70 sampling points per
cell instead of 50; `mesh_info.json` records the sampling a cell ended up with.

## Layout

```
<root>/<geometry>/density<NN>/
    mesh/remeshed.vtk  mesh_info.json    (and shape.step, mesh.vtk for a lattice)
    effective_stiffness_tensor.txt
    <load case>/<array>.txt              reduced arrays
    dfa_params.txt                       identified yield surface
    all_stress_strain.png  all_hardening.png  ...
    identification/                      identified law and its inputs
```

A non linear run stores every field at every Gauss point for each of its hundred
or more increments: 3 GB for a 14 000 node mesh, four times that for a typical
TPMS cell, tens of terabytes over the campaign. Steps 3 and 4 only read volume
averages, so step 2 reduces each run to those as soon as it ends, with the
functions of `belem.fem.postprocess`, and deletes the archive. A finished cell
weighs about 6 MB. `--keep-fields` keeps the archives of the cells you want to
look at.

## Running the campaign

The campaign is split by cell, a geometry at a density. A machine meshes,
computes and postprocesses its own cells, so machines share no storage while
they run, and the results are merged afterwards by copying the cell directories
together.

On a workstation, `launch_campaign.sh ROOT SHARDS SHARD [SHARD ...]` runs the
four steps for the listed parts of the campaign and sizes its process counts on
the cores and the memory that are free. Two machines, the first taking two
thirds:

```
machine A:  nohup ./launch_campaign.sh /data/article 3 0 1 > campaign.log 2>&1 &
machine B:  nohup ./launch_campaign.sh /data/article 3 2   > campaign.log 2>&1 &
```

On the curta cluster, one array task per kept cell:

```
sbatch --array=$(python campaign_cells.py --convergence-root ROOT) curta_campaign.sbatch
```

Every script also takes `--shard`, `--shards`, `--workers`, `--threads` and
`--timeout` directly, `--only PATTERN` and `--densities 30 40` for a partial run,
and `--dry-run` to see the work list.

Details that matter:

* Every job records a `.<step>.done` marker once its real output is on disk.
  Rerunning the same command skips finished work, so an interrupted run is
  resumed by repeating it. `--force` redoes work anyway.
* Every job runs in a process of its own, under `--timeout`. A hung mesher or an
  interpreter killed for lack of memory costs that job only.
* A failure never stops a run. Each one is appended, with its traceback, to
  `<root>/<step>_failures_shard<i>.log` as it happens, and the exit status is non
  zero at the end.
* One solver thread per process. A non linear run on a 14 000 node mesh takes
  500 s on one thread and 290 s on twelve, so ten single threaded runs side by
  side get through about six times the work of one run on all the cores. Memory
  then decides how many runs fit: 7.8 GB for a 54 000 node TPMS cell.
* Each computation runs in its own working directory, because fedoo writes
  temporary files into the current one.

Two environments, `environment.yml` for steps 1 to 3 and
`environment-identification.yml` for step 4, pin every version. The split is
there because `belem.fem.identification` calls simcoon's file based solver,
which simcoon removed in 2.1, while fedoo 1.1 requires simcoon 2.1. Step 4 fits
a law to curves and runs no finite element computation, so it stays on simcoon
2.0.1 and the rest moves to fedoo 1.1.0 and simcoon 2.4.0, which run the same
non linear case in 325 s instead of 520 s and give the same stresses.

## Mesh resolution

The mesh scale multiplies the element sizes: smaller is finer, and 1.0 is
belem-private's resolution. Each cell has its own, in `mesh_scales.csv`, which
step 1 reads; `--mesh-scale` overrides it for every cell.

The convergence check swept every cell at scales 2, 1.5, 1.25 and 1, and at
0.75 the cells that still needed it. For each cell the converged moduli are
extrapolated from its two finest scales, assuming an order of convergence of
1.6; the order observed on three successive scales has a median of 1.75 to
1.84, so 1.6 slightly overestimates the error. The error of a scale is its
largest deviation from the extrapolated Young and shear moduli, and the cell
gets the coarsest scale within 2 percent:

| | scale 2 | 1.5 | 1.25 | 1 | 0.75 | never within 2 percent |
| --- | --- | --- | --- | --- | --- | --- |
| strut lattices | 5 | 6 | 12 | 5 | 11 | 11 |
| TPMS sheets | 18 | 20 | 16 | 19 | 6 | 31 |
| TPMS skeletal parts | 75 | 33 | 9 | 10 | 1 | 15 |
| all | 98 | 59 | 37 | 34 | 18 | 57 |

The 57 cells never within 2 percent get their finest computed scale, 1 or
0.75, and are flagged as not converged. They are mostly at 5 to 20 percent
density, thin sheets and slender struts. Their estimated error has a median of
2.8 percent, 14 of them are above 5, and the worst are the sheets at 5 percent:
lidinoid 9.9, schoen_frd 8.7, split_p 8.5. `mesh_scales.csv` carries the
estimated error of every cell, and the dataset publishes it.

The tolerance is on the linear moduli, and the plastic response converges more
slowly. A non linear spot check ran tension and shear at scales 2, 1.5 and 1.25
on six cells whose moduli are 3.5 to 5 percent from converged at scale 2, and
extrapolated each quantity the same way. Error at scale 2, worst of the two
load cases:

| cell | moduli | stress at 0.2 percent plastic strain | stress at the end of the load |
| --- | --- | --- | --- |
| Kelvin, 30 percent | 3.6 | 3.8 | 7.7 |
| octet truss, 50 percent | 3.5 | 4.6 | 7.3 |
| gyroid sheet, 10 percent | 4.1 | 3.2 | 5.8 |
| schwarz_d sheet, 25 percent | 4.7 | 4.3 | 9.4 |
| fischer_koch_s lower skeletal, 20 percent | 3.8 | 6.6 | 10.3 |
| split_p upper skeletal, 30 percent | 4.3 | 9.6 | 14.1 |

The stress at 0.2 percent plastic strain, which the yield surface uses, is off
by 0.8 to 2.2 times the error of the moduli, and the stress at the end of the
load by 1.4 to 3.3 times. A coarse mesh overestimates the stress, along the
whole curve. With 2 percent on the moduli, the first stays within about 4.5
percent and the second within about 6.5.

What a scale costs. For a gyroid sheet at 30 percent:

| scale | nodes | memory, linear step | one monotonic run, one thread |
| --- | --- | --- | --- |
| 2 | 54 000 | 3.7 GB | 83 min, 7.8 GB |
| 1.5 | 112 000 | 7.9 GB | not measured |
| 1.25 | 183 000 | 14.3 GB | not measured |
| 1 | 348 000 | 27.2 GB | not measured |

The non linear figure was measured with fedoo 1.0.1 on a ten core workstation
shared with other users; the current environment is about a third faster. Over
the spot check a non linear run took 3 GB plus 0.17 GB per thousand nodes,
which is how `launch_campaign.sh` sizes its processes. The cells of the
campaign range from 10 000 nodes to 840 000, the finest sheets at scale 0.75,
which take up to 146 GB a run. A cell is six monotonic runs and three cyclic
ones, each cyclic one three times as long. Extrapolating the run times of the
spot check, the 289 cells whose runs need 80 GB or less take about 16 000 core
hours on one thread a run, and the 14 others about 600 hours of a 64 core large
memory node each running a cell at a time; `curta_campaign.sbatch` has both
commands.

Above scale 2 the knob stops working: the curvature of the ligament surfaces
puts a floor under the element size, scales 3, 4 and 6 all land near the same
node count on a strut lattice, and their moduli scatter over 7 percent. The
useful range is between 2 and 0.75.

## Bulk material

Set `MATERIAL` in `article_config.py`; every step and every shard reads it from
there, and step 2 prints the properties it used into its log. The default is
`inconel718`.

Both alloys are as built PBF-LB material whose hardening is fitted to measured
AM tensile curves published by NIST, at the same condition, test standard and
strain rate, from the same institution. Switching between them therefore varies
the alloy and nothing else, so the pair is a genuine alloy comparison.

| | `inconel718` (default) | `inconel625` |
| --- | --- | --- |
| dataset | AMB2025-02, doi:10.18434/mds2-3735 | AM Bench 2022, doi:10.18434/mds2-2760 |
| specimens | 8, ASTM E8 miniature | 3, ASTM E8 subsize |
| strain rate | 1e-3 1/s | 1e-3 1/s |
| modulus | 184 000 MPa, Renishaw sheet | 195 973 MPa, measured |
| Re, k, m | 685.5, 1146.4 MPa, 0.5621 | 817.2, 1531.1 MPa, 0.7540 |
| measured proof, UTS | 690 MPa, 952 MPa | 814 MPa, 1037 MPa |
| points fitted | 17 683 | 632 |
| residual | 7.2 MPa rms | 3.8 MPa rms |

Each module fetches its own dataset and caches the fit, which is committed, so a
normal run needs no network:

    python materials/inconel718.py --download && python materials/inconel718.py --fit
    python materials/inconel625.py --download && python materials/inconel625.py --fit

Neither dataset is redistributed here.

### Where the elastic moduli come from

They are not symmetric, and the reason matters. Inconel 625 was measured on ASTM
E8 subsize specimens with a 6 mm gauge width and stereo DIC over a 25.4 mm
extensometer, so its modulus is measured from the curves themselves.

Inconel 718 was measured on specimens about 1.25 mm wide and 1 mm thick with a
3 mm contact extensometer, which measures its own compliance along with the
specimen's. The curves give 124 GPa, which is what NIST publishes as its own
challenge answer and which this module reproduces to 1.3 GPa, but it is about
two thirds of what IN718 actually is and NIST states plainly that elastic
properties are not provided by the dataset. The modulus therefore comes from the
Renishaw RenAM 500 sheet, 184 GPa for as built horizontal material, whose proof
stress and UTS on the same line (735 and 1051 MPa) sit close to the 691 and
952 MPa measured here on a different build.

That compliance does not contaminate the hardening. The elastic part is
subtracted using each specimen's own apparent slope, so a compliance
proportional to load appears in the measurement and the subtraction alike and
cancels, leaving the plastic strain right. Using a handbook modulus for the
subtraction would have left the error in.

It is fair to ask whether the same compliance taints the other reported
quantities. Removing it explicitly and recomputing gives:

| quantity | as measured | compliance removed | shift |
| --- | --- | --- | --- |
| 0.2 percent offset yield | 689.8 MPa | 689.8 MPa | 0.00% |
| UTS | 951.6 MPa | 951.6 MPa | 0.00% |
| strain at UTS | 0.247 | 0.244 | -1.00% |

UTS is force over measured area and never sees the extensometer. The offset
yield is exact rather than lucky: the offset line is drawn at the measured
slope, and that construction rearranges to the offset condition on the true
curve, so the compliance cancels. Only strain at UTS carries it, as a fixed
0.0025 of strain at that load, and nothing in the EPICP law uses that quantity.

That the error is load proportional rather than a mis-stated gauge length was
tested rather than assumed, since the two look identical in the elastic slope
but a gauge length error would inflate every plastic strain by 1.47 and ruin the
fit. Under the Considere criterion the load proportional reading predicts
necking at a plastic strain of 0.239 against 0.212 observed, while the gauge
length reading predicts 0.255 against 0.149 observed and would have the
specimens necking while still clearly stable. The latter is rejected.

### Checks the modules run on themselves

`inconel718.py` re-derives the modulus, 0.2 percent proof stress, UTS and strain
at UTS from the raw machine files and compares all four against the answers NIST
publishes for the same specimens. It refuses to produce a fit if any disagrees by
more than 2 percent, which is what makes trusting a parse of a vendor specific
format reasonable. Current agreement is 1.02, 0.13, 0.00 and 0.06 percent.

`inconel625.py` has no published answers to check against, so it reports the
measured proof stress beside the model's own and the strain rate sensitivity,
1.3 percent of flow stress per decade, measured from the dataset's faster
specimen.

### Known bias at the yield knee

Both fits run high where the curve bends: about 1.7 percent over the measurement
between 0.2 and 0.4 percent plastic strain for IN718 and about 1 percent for
IN625, against better than 0.5 percent everywhere above that. Ludwik cannot
follow a sharp knee and the regression is driven by the far larger number of
points at higher strain. Step 3 identifies yield surfaces, so the homogenised
yield onset carries that same bias, uniformly across every cell rather than
differently between geometries.

## Assumptions worth reviewing

* **Specimen size.** Both datasets are small. Inconel 718 is 1.25 mm wide by
  1 mm thick, excised from the legs of a larger build; Inconel 625 is ASTM E8
  subsize at 6 by 4 mm. For a lattice whose struts are a fraction of a
  millimetre this is arguably closer than a bulk specimen would be, since the
  grain structure and defect population are those of a thin printed section
  rather than of a block, but it is a property of the available data rather than
  a choice, and no measured AM curve on a full size specimen was found for
  either alloy in the as built condition. Pass measured `(k, m)` via
  `epicp_props(hardening=...)` to override either fit.
* **Poisson ratio and thermal expansion** are in none of the sources. 0.29 and
  13e-6 per K for IN718 come from NASA CR-123774 and are consistent with the
  Renishaw sheet's wrought band; 0.28 and 12.8e-6 for IN625 are the usual
  wrought values near room temperature.
* **Identification bounds** scale with each cell's own stress at 0.2 percent
  plastic strain, which is what lets one set of bounds span a 5 percent and a
  50 percent dense cell. The multipliers are in `PARAMETER_BOUNDS` in step 4.
* **Honeycomb variants.** microgen also ships `honeycomb_gyroid`,
  `honeycomb_schwarz_p`, `honeycomb_schwarz_d`, `honeycomb_schoen_iwp` and
  `honeycomb_lidinoid`. They are extruded two dimensional sections rather than
  genuinely triply periodic surfaces, so they are left out of `TPMS_SURFACES`.
  Add them there if the article should cover them.
