core304_ebsd_rve_realizations -- periodic RVEs built from the EBSD map of our Core 304
steel sheet: 50 realizations with 8 grains, 20 with 100 grains and 10 with 200 grains

Prepared by Ehsan, Linköping University, 2026-12-18. Meshes only: no simulations were run
on these RVEs.

Folder contents
8_grains/     core304_ebsd_8grain_seed<s>.msh and ..._grains.txt, s = 1 ... 53
              without 11, 36 and 41 (see below)
100_grains/   core304_ebsd_100grain_seed<s>.msh and ..._grains.txt, s = 1 ... 20
200_grains/   core304_ebsd_200grain_seed<s>.msh and ..._grains.txt, s = 1 ... 10
realizations_summary.csv   one row per realization: nodes, elements, periodic node
              pairs, elements per grain, smallest and largest grain volume fraction,
              element size, position of the cube in the periodic tessellation

What a realization is
All 80 RVEs follow the same EBSD statistics: grain-size distribution and orientations.
The seed changes two things: the grain arrangement (a new Neper tessellation) and which
EBSD grains supply the orientations. Comparing seeds therefore shows the scatter between
statistically equivalent RVEs. Seed 1 of the 100-grain and 200-grain sets is the RVE of our grain-count study, identical
file for file.

The 8-grain RVEs are made the same way, but 8 grains cannot represent the sheet: they carry
8 orientations drawn from the EBSD map and nothing more. Use them for fast tests and for
studying the scatter of very small RVEs, not for quantitative predictions.

How they were made
1. EBSD map: Core 304 sheet, 240 x 240 um, step 0.3 um, 98 % indexed, 15 deg grain
   boundaries. 413 grains. Twins count as separate grains (Sigma-3 boundaries are 64 % of
   the high-angle boundary length).
2. Grain shapes: Neper 5.0.0 periodic Laguerre tessellation of the unit cube,
   -morpho "diameq:lognormal(1,0.55),1-sphericity:lognormal(0.145,0.03)". The 3D size
   spread (0.55) was fitted so that random 2D sections of the RVE reproduce the EBSD grain
   size spread. Grains are equiaxed: the in-plane elongation seen in the map is not
   modelled.
3. Orientations: N different EBSD grains are drawn at random (no orientation is used
   twice). They are matched by size rank, so the largest EBSD grain goes to the largest RVE
   grain, and the RVE's volume-weighted texture follows the area-weighted EBSD texture.
4. Cube cut: Neper keeps periodic grains whole, so their outline is jagged. We cut the
   tessellation to a flat-faced unit cube (Neper-Mosaic + Gmsh), at a cube position that
   avoids very small cut features. Opposite faces carry matching nodes.
5. Mesh: Gmsh, linear tetrahedra (TET4), element size cl = 0.153 (8 grains), 0.066
   (100 grains) and 0.0524 (200 grains), i.e. about the same number of elements per grain
   for all three sizes.

Sizes (min - max over the realizations)
  grains  RVEs  nodes          TET4 elements    elements/grain  largest grain  smallest grain
  8       50    899 - 1071     3911 - 4728      about 540       up to 59 %     0.3 %
  100     20    8783 - 9239    45705 - 47597    about 470       up to 18 %     0.004 %
  200     10    16849 - 17418  90578 - 93043    about 460       up to 9 %      0.001 %
(grain sizes as volume fractions of the cube; per realization in realizations_summary.csv)

8-grain seeds 11, 36 and 41 are missing: for them the cube cut failed its own volume check
at every cube position we tried (a CAD robustness problem, not a property of the grains).
Seeds 51, 52 and 53 replace them, so the set still has 50 realizations.

File formats
<name>.msh        Gmsh 2.2 ASCII. Physical volume i = grain i (i = 1 ... N). The unit cube
                  [0,1]^3 (dimensionless: the response does not depend on the RVE size).
                  It includes a Neper-style $Periodicity section, the same format as the
                  meshes we sent before:
                      slave master sx sy sz   (1-based node ids, X_slave - X_master = (sx,sy,sz))
                  Each slave is listed once; edge and corner nodes point to their root
                  image, e.g. shift (1, 1, 0).
<name>_grains.txt one row per grain:
                      grain  phi1 Phi phi2  q0 q1 q2 q3  volume_fraction
                  Bunge Euler angles in degrees (EBSD sample frame) and the same
                  orientation as a unit quaternion, scalar first. The quaternion is the one
                  JAX-CPFEM's get_rot_mat(q) expects (your cp_model.rotation_matrices uses the
                  same formula), so it replaces the *ori quaternions of a .tess file directly:
                      quat = numpy.loadtxt('<name>_grains.txt')[:, 4:8]
                  No .tess file is included on purpose: the *ori section Neper writes there
                  holds random orientations, not the EBSD ones.

Frame
RVE x = EBSD map x = rolling direction (RD), z = sheet normal. That the map x axis is RD is
our assumption from the sample preparation.

Checks done on every realization
All N grains are present in the mesh; one orientation per grain; every node on a face has
its periodic image on the opposite face; no inverted element; grain volumes sum to 1. For
seed 1, the quaternions equal those our solver reads (to 5e-9) and the $Periodicity
section reads back with the expected number of pairs.

Notes for use
- Mesh: TET4 at about 460-540 elements per grain is not mesh-converged. On our 400-grain RVE
  the stresses dropped about 1 % between 600 and 1100 elements per grain.
- Cutting to a cube leaves a few small grain pieces (smallest grain volume fractions in
  realizations_summary.csv). They are real grains, not mesh errors.
- Material: our calibrated parameters (Core 304) were fitted on the 400-grain RVE, seed 1.
  These realizations have not been calibrated separately.
- 100 grains is close to the lower limit of a representative volume for this texture.
  Expect visible scatter between seeds; the 200-grain set should scatter less.

Contact: Ehsan, Linköping University.
