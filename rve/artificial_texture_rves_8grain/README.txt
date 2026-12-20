artificial_texture_rves_8grain -- 20 periodic RVEs with 8 grains and increasing anisotropy

Prepared by Ehsan, Linköping University, 2026-12-20. Meshes and orientations only: no
simulations were run on these RVEs. The textures are artificial, not measured.

Folder contents
voronoi_8grain_cube_cut_periodicity.msh   the one mesh all 20 RVEs share (522 nodes, 2132 TET4).
                                          Identical to rve/rve8_box_periodicity.msh in cp_fe2.
artificial_8grain_<level>_draw<d>.tess        orientations of one RVE, 5 levels x 4 draws
artificial_8grain_<level>_draw<d>_grains.txt  the same orientations as a table
anisotropy_summary.csv                        Taylor factors of every RVE (see below)

Using them in your code
Pass the shared .msh and one of the .tess files, as you do now for rve8. No code change is
needed: each .tess is rve8.tess with only the *ori section (quaternions) replaced.

What changes between the RVEs
Grain shapes and mesh are the same everywhere, so any difference in the response comes from
the orientations. Levels, from most to least anisotropic:
  cube_spread05deg, 10deg, 15deg, 20deg   cube texture (<100> along x, y and z), each grain
                                          turned away from it at random. The angle is the
                                          standard deviation per rotation-vector component.
  random                                  uniformly random orientations
Draws 1-4 are four random samples of each level. One draw uses the same random numbers at all
four cube levels, so it can be followed from 5 to 20 deg. The random level is independent.

How anisotropic they are
The Taylor factor M (mean slip needed per unit axial strain, proportional to the yield stress
in the Taylor model) was computed for about 150 loading directions and averaged over the
grains by volume. A max/min of 1 means isotropic.
  level              M max/min (range of the 4 draws)
  cube_spread05deg   1.51 - 1.54
  cube_spread10deg   1.42 - 1.51
  cube_spread15deg   1.36 - 1.47
  cube_spread20deg   1.30 - 1.43
  random             1.18 - 1.25
The ranges of neighbouring cube levels overlap, so compare RVEs by their own value in
anisotropy_summary.csv. taylor_x is M along x, taylor_xy45 at 45 deg between x and y.

Notes for use
- Random is not isotropic here: 8 random grains still differ by about 20 % with direction.
- The anisotropy is plastic only. The elastic constants in our model are almost isotropic
  (Zener ratio 0.99), so the elastic response hardly changes between the RVEs.
- These are estimates from the Taylor model, not from finite element runs.
- Grain volumes are 3 - 22 % of the cube. The mesh is coarse, for tests and comparisons.

_grains.txt columns
grain  phi1 Phi phi2 (Bunge, degrees)  q0 q1 q2 q3 (scalar first)  volume_fraction
The quaternion gives the crystal -> sample rotation in cp_model.rotation_matrices.

Contact: Ehsan, Linköping University.
