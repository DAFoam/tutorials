# S809 field inversion with DARhoJSTFoam

The SA and SST cases use the same S809 mesh at 14 degrees and a measured lift coefficient of 1.0478. Each case fits a cellwise turbulence-production correction, initialized at one and bounded between −5 and 10. The minimized objective is the squared lift error plus the cell-average squared departure of the correction from one.

| Case | Correction field | Primal solver |
| --- | --- | --- |
| SA | `betaFINuTilda` | ANK |
| SST | `betaFIOmega` | ANK |

For each new beta field, ANK resumes from the previous flow and its converged CFL. The first flow starts at `ANK.CFL0`. SA uses a relative flow tolerance of `1e-9` so the lift responds to the small beta changes near the optimum.

Both cases select the entropy sensor with `jst_k2 = 0.25` and `jst_k4 = 0.0165`. ANK switches from the frozen-sensor operator to the exact JST operator below a relative residual of `1e-5` (`secondOrdSwitchTol`). With the frozen-sensor operator alone, the line search fails near convergence and the SST flow for the next beta field does not converge. Both models resolve the wall directly. The wall patches in `0.orig/` use `kqRWallFunction`, `omegaWallFunction`, `nutLowReWallFunction`, and `compressible::alphatWallFunction`. With `useWallFunction: False` in `primalBC`, DAFoam keeps `omegaWallFunction` and `nutLowReWallFunction` at run time and sets k and alphat to fixed values at the wall.

Preprocessing generates the shared mesh and populates `0/` from `0.orig/`. The `profiles/` directory contains the same four contours as Airfoil_Opt. PreFoil reads `profiles/S809.dat` for this case, rounds the trailing edge, and samples the contour with cosine spacing. pyHyp extrudes the mesh to a far field 30 chords away, with one cell across the span in y. The x axis is streamwise and z is vertical. Positive incidence tilts the freestream toward +z. The mesh settings are at the top of `genMesh.py`. Both models use the same freestream boundary conditions. DAFoam creates the selected beta field at one. DAFoam computes `betaVar` against the selected model’s uniform-one reference field in `0/`. OpenMDAO adds `CLError` and `betaVar` to form the objective. Set `turbulence_model` near the top of `runScript.py` to `"SA"` (default) or `"SST"` to select the model and its correction field.

```bash
./preProcessing.sh
mpirun -np 4 python runScript.py
```

DAFoam handles parallel decomposition. Start with a fresh decomposition when changing the MPI rank count or after editing the initial fields in `0/`. Run one model at a time. Pass `-task run_model` for a baseline solve. Uno logs and optimization histories include the model name. OpenFOAM solution fields share the same output paths, so save any fields you want to retain before starting the next run.

`./Allclean.sh` removes generated results and the mesh after confirmation. Run `./preProcessing.sh` again to rebuild the mesh.
