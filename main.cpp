// main.cpp — command-line driver
//
//   euler2d --case sod_diag --scheme roe [--order 1|2] [--limiter minmod|vanleer]
//           [--efix hh|none] [--cfl 0.5] [--set key=value ...] [--out results/name]
//
// Writes <out>.npy (interior primitives rho,u,v,p with shape (ny, nx, 4)),
// <out>.json (run metadata) and, for steady runs, <out>_hist.csv.
#include "cases.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

using namespace euler;

int main(int argc, char** argv) {
    std::string case_name = "sod_diag", scheme = "roe", out, limiter = "minmod", efix = "hh";
    RunOptions opt;
    Params params;
    for (int a = 1; a < argc; ++a) {
        auto next = [&]() -> std::string {
            if (a + 1 >= argc) { std::cerr << "missing value for " << argv[a] << "\n"; std::exit(1); }
            return argv[++a];
        };
        const std::string k = argv[a];
        if (k == "--case") case_name = next();
        else if (k == "--scheme") scheme = next();
        else if (k == "--order") opt.order = std::stoi(next());
        else if (k == "--limiter") limiter = next();
        else if (k == "--efix") efix = next();
        else if (k == "--cfl") opt.cfl = std::stod(next());
        else if (k == "--out") out = next();
        else if (k == "--set") {
            const std::string kv = next();
            const auto e = kv.find('=');
            params[kv.substr(0, e)] = std::stod(kv.substr(e + 1));
        } else { std::cerr << "unknown option " << k << "\n"; return 1; }
    }
    if (out.empty()) out = "results/" + case_name + "_" + scheme + "_o" + std::to_string(opt.order);

    try {
        opt.flux.scheme = parse_scheme(scheme);
        opt.flux.fix = efix == "none" ? EntropyFix::NONE : EntropyFix::HARTEN_HYMAN;
        opt.limiter = limiter == "vanleer" ? Limiter::VANLEER : Limiter::MINMOD;

        const CaseDef c = make_case(case_name, params);
        Solver s(c, opt);
        s.initialise();
        const double mass0 = s.total_mass();

        const auto t0 = std::chrono::steady_clock::now();
        std::ofstream hist;
        double res0 = -1;
        bool converged = false;
        if (c.steady) {
            hist.open(out + "_hist.csv");
            hist << "iter,time,residual,rel_residual,max_abs_v\n";
            while (s.iter < c.maxit) {
                const double dt = s.compute_dt();
                s.step(dt);
                if (res0 < 0) res0 = s.residual_norm();
                const double rel = s.residual_norm() / res0;
                if (s.iter % opt.history_every == 0 || s.iter == 1)
                    hist << s.iter << ',' << s.t << ',' << s.residual_norm() << ',' << rel << ','
                         << s.max_abs_v() << '\n';
                if (!std::isfinite(rel)) { std::cerr << "diverged at iter " << s.iter << "\n"; break; }
                if (c.tol > 0 && rel < c.tol) { converged = true; break; }
            }
        } else {
            while (s.t < c.tend - 1e-14) {
                double dt = s.compute_dt();
                if (s.t + dt > c.tend) dt = c.tend - s.t;
                s.step(dt);
            }
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        s.write_npy(out + ".npy");

        std::ofstream js(out + ".json");
        js << "{\n"
           << "  \"case\": \"" << c.name << "\",\n"
           << "  \"scheme\": \"" << scheme << "\",\n"
           << "  \"order\": " << opt.order << ",\n"
           << "  \"limiter\": \"" << limiter << "\",\n"
           << "  \"cfl\": " << opt.cfl << ",\n"
           << "  \"nx\": " << c.nx << ", \"ny\": " << c.ny << ",\n"
           << "  \"x0\": " << c.x0 << ", \"x1\": " << c.x1 << ", \"y0\": " << c.y0 << ", \"y1\": " << c.y1 << ",\n"
           << "  \"time\": " << s.t << ",\n"
           << "  \"iterations\": " << s.iter << ",\n"
           << "  \"converged\": " << (converged ? "true" : "false") << ",\n"
           << "  \"mass_drift\": " << (s.total_mass() - mass0) / mass0 << ",\n"
           << "  \"wall_seconds\": " << wall << "\n}\n";
        std::printf("%-13s %-5s o%d  it=%-7ld t=%.4f  wall=%.2fs%s\n", c.name.c_str(), scheme.c_str(),
                    opt.order, s.iter, s.t, wall, c.steady ? (converged ? "  converged" : "") : "");
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
