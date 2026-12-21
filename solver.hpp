// solver.hpp — cell-centred finite-volume solver for the 2-D Euler equations
// on a uniform Cartesian mesh.
//
//   dU_ij/dt = -(F_{i+1/2,j} - F_{i-1/2,j})/dx - (G_{i,j+1/2} - G_{i,j-1/2})/dy
//
// Spatial order 1 : piecewise-constant states (as in the 1-D study)
// Spatial order 2 : MUSCL reconstruction of primitive variables with a TVD limiter
// Time stepping   : forward Euler (order 1) or SSP-RK2 / Heun (order 2)
#pragma once
#include "fluxes.hpp"
#include <functional>
#include <string>
#include <vector>

namespace euler {

enum class BCType { TRANSMISSIVE, REFLECTIVE, DIRICHLET, PERIODIC };
enum class Limiter { MINMOD, VANLEER };

struct BC {
    BCType type = BCType::TRANSMISSIVE;
    std::function<Prim(double x, double y)> state;   // used by DIRICHLET
};

struct CaseDef {
    std::string name;
    double x0 = 0, x1 = 1, y0 = 0, y1 = 1;
    int nx = 100, ny = 100;
    double tend = 0.2;
    BC left, right, bottom, top;
    // Problems that depend only on (x + y): ghost cells are filled by
    // translating along the diagonal, which is exact for a planar wave at 45°.
    bool diagonal = false;
    std::function<Prim(double x, double y)> init;
    int subsample = 4;           // sub-cell samples per direction for cell-averaged initial data
    bool steady = false;         // iterate to steady state instead of to tend
    int maxit = 0;               // iteration cap for steady runs
    double tol = 0;              // relative residual drop for steady runs
    double noise = 0;            // random perturbation amplitude added to U at t = 0
    std::function<void(int i, int j, double x, double y, Vec4& U)> init_cell;   // optional override
};

struct RunOptions {
    FluxOptions flux;
    int order = 1;
    Limiter limiter = Limiter::MINMOD;
    double cfl = 0.5;
    int history_every = 10;
};

class Solver {
public:
    Solver(const CaseDef& c, const RunOptions& o);

    void initialise();
    double compute_dt() const;
    void step(double dt);                 // one full time step (FE or SSP-RK2)
    double residual_norm() const { return res_norm_; }
    double max_abs_v() const;
    double total_mass() const;

    void write_npy(const std::string& path) const;   // interior primitives (ny, nx, 4)

    const CaseDef& c;
    RunOptions opt;
    int nx, ny;
    static constexpr int ng = 2;
    double dx, dy;
    double t = 0;
    long iter = 0;

private:
    int idx(int i, int j) const { return (i + ng) + (j + ng) * (nx + 2 * ng); }
    double xc(int i) const { return c.x0 + (i + 0.5) * dx; }
    double yc(int j) const { return c.y0 + (j + 0.5) * dy; }

    void apply_bc(std::vector<Vec4>& U) const;
    void fill_ghost_side(std::vector<Vec4>& U, const BC& bc, int side) const;
    void compute_rhs(std::vector<Vec4>& U, std::vector<Vec4>& rhs);
    void reconstruct(const Prim& wmm, const Prim& wm, const Prim& wp, const Prim& wpp,
                     Prim& L, Prim& R) const;

    std::vector<Vec4> U_, U1_, rhs_;
    std::vector<Prim> W_;
    std::vector<Vec4> Fx_, Fy_;
    double res_norm_ = 0;
};

}  // namespace euler
