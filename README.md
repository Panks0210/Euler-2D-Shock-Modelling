# euler2d — shock modelling with the 2-D Euler equations

This project extends the 1-D study *Shock Modeling by different Numerical Methods of 1-D Euler Equation*
(Hooda, Aggarwal, Chhatwani, IISc, April 2025) to two dimensions. It uses the same four schemes:

| Scheme | Type | Implementation |
|---|---|---|
| Steger–Warming | flux-vector splitting on eigenvalues | `sw_split` |
| Van Leer | flux-vector splitting on Mach number | `vl_split` |
| KFVS | kinetic splitting with half-range Maxwellian moments | `kfvs_split` |
| Roe | approximate Riemann solver with a Harten–Hyman entropy fix | `roe_flux` |

## Numerical method

* **Discretisation:** cell-centred finite volumes on a uniform Cartesian mesh, with unsplit fluxes through x- and y-faces.
* **Rotational invariance:** each scheme is written once, as a 1-D flux in the face frame (normal velocity
  `un` plus a passively advected tangential velocity `ut`). The face flux rotates into that frame and back
  (`face_flux` in `src/fluxes.hpp`), so all four 1-D schemes carry over to 2-D without change.
* **First order** (`--order 1`): piecewise-constant states with forward Euler, the same setup as the 1-D study.
* **Second order** (`--order 2`): MUSCL reconstruction of primitive variables (minmod or van Leer limiter)
  with SSP-RK2 time stepping, and a fall-back to first order at any face where positivity fails.
* **Boundary conditions:** transmissive, reflective wall, Dirichlet (which may vary in space), periodic, and a
  *diagonal* treatment. The diagonal treatment fills ghost cells by translation along x + y = const, which is
  exact for a planar wave at 45°. With it, a 1-D Riemann problem rotated 45° can be compared directly with the
  exact solution.
* **Initial data:** cell averages from sub-sampling, so that circles and diagonals start out conservative.

## Test cases (`src/cases.cpp`)

| 1-D study | 2-D extension | Reference used |
|---|---|---|
| Test 1: steady contact | `contact_x` (aligned), `contact_diag` (45°) | exact |
| Test 2: steady M = 2 shock | `shock_x`, `shock_diag` | Rankine–Hugoniot |
| | `oblique`: Yee's M = 2.9, β = 29° oblique-shock reflection (steady) | exact oblique-shock states |
| | `carbuncle`: perturbed steady M = 20 shock (Dumbser et al. 2004) | — |
| | `quirk`: Mach-6 channel shock (Quirk 1994, odd–even decoupling) | — |
| Test 3: modified Sod | `sod_x`, `sod_diag` | exact Riemann solver |
| | `explosion`: cylindrical Sod (Toro §17.1) | 4000-cell 1-D radial solution |
| — | `riemann3`: Lax–Liu 2-D Riemann problem, configuration 3 | — |

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/test_fluxes            # consistency, rotational invariance, Roe exactness on a shock
./run_all.sh                   # every case × every scheme (about 3 min on 2 cores)
python3 python/plot_all.py     # figures/ (needs numpy + matplotlib)
python3 python/errors.py       # L1 error table
```

To run a single case:
`./build/euler2d --case explosion --scheme kfvs --order 2 --set n=800 --out results/my_run`

Each run writes `<out>.npy` (an array of shape (ny, nx, 4) holding ρ, u, v, p) and `<out>.json` (metadata).
Steady runs also write `<out>_hist.csv` (the residual history).

## Results: L1 error against the reference

| Scheme | Sod aligned o1 | Sod 45° o1 | Sod 45° o2 | Oblique p (o1) | Explosion o1 | Explosion o2 |
|---|---|---|---|---|---|---|
| Steger–Warming | 0.0221 | 0.0225 | 0.0087 | 0.0581 | 0.0125 | 0.0038 |
| Van Leer | 0.0166 | 0.0172 | 0.0074 | 0.0509 | 0.0098 | 0.0034 |
| KFVS | 0.0213 | 0.0208 | 0.0083 | 0.0532 | 0.0112 | 0.0036 |
| Roe | 0.0163 | 0.0174 | 0.0076 | 0.0482 | 0.0093 | 0.0033 |

## What carries over from 1-D, and what is new in 2-D

* **Ranking:** the 1-D ranking holds in 2-D. Roe is the most accurate and Van Leer is close behind;
  Steger–Warming is the most diffusive, with KFVS between the two. MUSCL closes most of the gap between schemes.
* **Contacts:** Roe holds a stationary contact exactly both aligned with the grid and at 45°. All three
  flux-vector splittings smear it and create spurious velocity and pressure perturbations of about 1e-3.
* **Grid orientation:** a wave at 45° gives each face only the projection u_n/√2 of the normal velocity.
  This removes the sonic-point glitch that Steger–Warming shows in the aligned Sod rarefaction, but it
  also adds cross-diffusion.
* **New in 2-D: shock instability.** Roe, the best scheme in 1-D, is the only one of the four that fails the
  multi-dimensional shock tests:
  * In Quirk's channel the Roe shock front breaks up (odd–even decoupling), while the three flux-vector
    splittings keep it planar.
  * In the perturbed steady M = 20 shock, transverse velocity grows by four orders of magnitude under Roe
    and decays to round-off under the others.
  * In configuration 3 of the Riemann problem the same defect appears as spurious streaks along x = 0.5 and
    y = 0.5.
  The Harten–Hyman entropy fix acts only on the acoustic waves, so it does not cure this.
