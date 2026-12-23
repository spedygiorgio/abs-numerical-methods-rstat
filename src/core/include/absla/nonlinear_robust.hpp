// nonlinear_robust.hpp - GLOBALISED nonlinear ABS methods for F(x) = 0: damped sweeps, an order of
// the equations chosen by their nonlinearity, and a safe fallback step.
//
// ================================================================================================
// WHY
// ================================================================================================
// The sweep of nonlinear.hpp converges fast NEAR a solution.  From a poor starting point it can
// diverge, cycle or break down, exactly like the pure Newton method, and it has a weakness that
// Newton does not have: the result depends on the ORDER of the equations.  This file adds
//   1. a damped sweep with a guaranteed decrease of ||F||      (section A)
//   2. an automatic order of the equations                     (section B)
//   3. a Levenberg-Marquardt step for when the sweep is useless (section C)
//
// Sources.  The ordering of the equations for nonlinear ABS methods was studied by Li, Deng and Wang
// (Quaderno DMSIA 96/12, Bergamo 1996), quoted by the survey of Galantai and Spedicato (2007,
// https://hdl.handle.net/10446/329, section 5), which gives no algorithm.  WE DO NOT HAVE that
// report.  The survey does not treat damping either.  Everything below is therefore OUR
// construction from the definition of the class, using classical tools (Armijo's rule, the Newton
// path, Levenberg-Marquardt), and has not been compared with the 1996 report.
//
// ================================================================================================
// A. THE DAMPED SWEEP
// ================================================================================================
// The usual remedy is a line search: compute the full step s = y_{n+1} - x and try x + tau s with
// tau = 1, 1/2, 1/4...  For Newton this always works, because s_N = -J(x)^{-1} F(x) is a descent
// direction of ||F||.  For an ABS sweep it may NOT work: far from the solution the rows are taken
// at points y_i far from x, so s can be very different from s_N, and ||F|| can grow along it for
// every tau > 0.  (nonlinear.hpp's option `line_search` has this limit; the tests show a case.)
//
// The remedy is to damp INSIDE the sweep.  Instead of asking equation i to become zero, ask it to
// become (1 - lambda) times its value at the start x of the sweep:
//
//        y_{i+1} = y_i - ( f_i(y_i) - (1 - lambda) f_i(x) ) / (p_i^T a_i) * p_i .
//
// This is the ordinary sweep applied to the SHIFTED SYSTEM  F(y) - (1 - lambda) F(x) = 0, so it needs
// no change in the code of the methods.  Its properties:
//   * lambda = 1 is the original method;
//   * as lambda -> 0 all the y_i tend to x and the displacement is
//            s(lambda) = lambda s_N + O(lambda^2),            s_N = Newton step at x.
//     Reason: all the moves are O(lambda), so f_i(y_i) = f_i(x) + a_i(x)^T (y_i - x) + O(lambda^2)
//     and the row a_i(y_i) differs from a_i(x) by O(lambda).  Up to O(lambda^2) the sweep is
//     therefore the linear ABS method applied to J(x) s = -lambda F(x).
//   * hence ||F(x + s(lambda))|| = (1 - lambda) ||F(x)|| + O(lambda^2): if J(x) is nonsingular, a
//     small enough lambda ALWAYS reduces ||F||.  The curve s(lambda) follows the "Newton path".
// The price is that every new lambda needs new gradients, while a point on the segment x + tau s
// needs F only.  So a few points of the segment are always tried first.  If they fail there are
// two choices:
//   Damping::Sweep       repeat the sweep with a smaller lambda (the construction above);
//   Damping::FrozenRows  (default) repeat it ONCE with all the rows at x (RowPoint::Frozen).  This is the
//                        linear ABS method applied to J(x) s = -F(x): it gives the Newton direction with
//                        the same code, and on its segment the decrease is guaranteed, so the rest of
//                        the search costs only values of F.  It needs whole gradients.
// In our tests FrozenRows solves slightly more problems (docs/NONLINEAR_ROBUST.md).  Sweep has
// the advantage of keeping the reduced derivative count of ReducedFiniteDifference.
//
// ================================================================================================
// B. THE ORDER OF THE EQUATIONS
// ================================================================================================
// When equation i is processed, y_i satisfies the LINEARISED equations 1..i-1.  Moving later along
// directions orthogonal to a_j leaves equation j satisfied if f_j is linear, and spoils it by the
// curvature of f_j otherwise.  So linear equations should come FIRST: they stay satisfied exactly for the
// rest of the sweep and all later gradients are evaluated on their solution set, whereas a strongly
// nonlinear equation is best treated last, at the best point available.  Brown's almost linear
// function is the classical example: its product equation is easy when it is the last one.
//
// A measure of nonlinearity that costs two evaluations of F and no derivatives: take a vector d
// (a pseudo-random one, with a size comparable to x) and compare second and first differences,
//        nu_i = |f_i(x+d) - 2 f_i(x) + f_i(x-d)| / |f_i(x+d) - f_i(x-d)|.
// It is zero (to rounding) for a linear equation and does not depend on the scale of f_i.
//   EquationOrder::Natural        the order given by the user
//   EquationOrder::LinearFirst    the equations with nu_i = 0 first, otherwise the given order
//   EquationOrder::ByNonlinearity increasing nu_i
// nu depends on the point; it is measured once, at x_0, and the order is then kept.  (Measuring it
// again whenever a sweep failed gave no improvement in our tests.)  With ByNonlinearity the result
// no longer depends on the order in which the user wrote the equations, except for ties.
// Newton does not depend on the order.
//
// ================================================================================================
// C. THE FALLBACK STEP
// ================================================================================================
// If J(x) is singular or nearly so, lambda may have to be tiny.  Then one Levenberg-Marquardt step
// is taken,
//        (J^T J + mu D) s = -J^T F,        D = diag(J^T J),
// with mu increased until ||F|| decreases.  This is possible unless J^T F = 0, i.e. unless x is a
// stationary point of ||F||^2 that is not a solution; that case is reported as
// NonlinearStop::LocalMinimum, because no method based on decreasing ||F|| can leave it.
//
// Every accepted step decreases ||F||_2.  Close to a solution with nonsingular Jacobian the full
// sweep is accepted and the convergence is that of the original method.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "matrix.hpp"
#include "nonlinear.hpp"

namespace absla {

// How the step is shortened when the full sweep fails (section A of the header comment).
enum class Damping {
    FrozenRows,  // repeat the sweep with the rows at x: Newton direction, then points on its segment
    Sweep        // repeat the sweep with a smaller lambda; keeps the reduced derivative cost
};
enum class EquationOrder { Natural, LinearFirst, ByNonlinearity };

struct RobustOptions {
    Damping damping = Damping::FrozenRows;
    EquationOrder order = EquationOrder::ByNonlinearity;
    double armijo = 1e-4;         // accept if ||F_new|| <= (1 - armijo * step) ||F||
    int segment_trials = 3;       // points tau = 1/2, 1/4, ... on the segment of an ABS sweep (F only)
    int newton_trials = 12;       // the same on the segment of a frozen (Newton) sweep
    double shrink = 0.25;         // Damping::Sweep: factor for lambda after a failure
    double grow = 4.0;            // Damping::Sweep: factor for the first lambda of the next iteration
    double min_damping = 1e-4;    // Damping::Sweep: below this lambda the fallback step is used
    bool fallback = true;         // Levenberg-Marquardt step when the sweep fails
    double stationary_tol = 1e-10;  // ||J^T F|| <= tol * ||J||_F ||F||: local minimum of ||F||
};

struct RobustResult : NonlinearResult {
    int sweeps = 0;               // sweeps computed, the rejected and the frozen ones included
    int damped_iterations = 0;    // iterations in which the full sweep was not accepted
    int fallback_steps = 0;       // Levenberg-Marquardt steps
    std::vector<std::size_t> order;  // the order used: order[i] = equation processed i-th
};

// The system with its equations permuted: equation i of the result is equation order[i] of sys.
// It can be given to ANY solver of the library; the solutions do not change.
// (sys is copied, so the result does not depend on its lifetime.)
inline NonlinearSystem permuted_system(const NonlinearSystem& sys, std::vector<std::size_t> order) {
    if (order.size() != sys.n) throw std::invalid_argument("permuted_system: wrong length of the order");
    std::vector<bool> seen(sys.n, false);
    for (std::size_t k : order) {
        if (k >= sys.n || seen[k]) throw std::invalid_argument("permuted_system: not a permutation");
        seen[k] = true;
    }
    NonlinearSystem q;
    q.n = sys.n;
    q.f = [f = sys.f, order](std::size_t i, const Vector& x) { return f(order[i], x); };
    if (sys.grad)
        q.grad = [g = sys.grad, order](std::size_t i, const Vector& x, double* out) { g(order[i], x, out); };
    return q;
}

// The nonlinearity nu_i of every equation around x (section B).  Fx = F(x).  `radius` is the size of
// d relative to max(1, |x_j|).  Two vectors d are used, because one could by chance be a direction in which
// a nonlinear equation looks linear: 4 evaluations of F.  Values below 1e-9 are rounding: set to 0.
inline Vector equation_nonlinearity(const NonlinearSystem& sys, const Vector& x, const Vector& Fx,
                                    double radius = 0.1) {
    const std::size_t n = sys.n;
    Vector second(n, 0.0), first(n, 0.0), plus(n), minus(n), nu(n);
    std::uint64_t state = 0x9E3779B97F4A7C15ull;  // fixed seed: the results are reproducible
    for (int probe = 0; probe < 2; ++probe) {
        for (std::size_t j = 0; j < n; ++j) {
            // xorshift generator; the entry has a random sign and a size between 1/2 and 1
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            const double u = double(state >> 12) / 4503599627370496.0;  // in [0, 1)
            const double d = radius * std::max(1.0, std::fabs(x[j])) * (u < 0.5 ? -(0.5 + u) : u);
            plus[j] = x[j] + d;
            // recompute d as represented, so that the two points are exactly symmetric
            minus[j] = x[j] - (plus[j] - x[j]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double fp = sys.f(i, plus), fm = sys.f(i, minus);
            const double s = std::fabs((fp - Fx[i]) + (fm - Fx[i])), t = std::fabs(fp - fm);
            const double rounding = 1e-14 * (std::fabs(fp) + std::fabs(fm) + std::fabs(Fx[i]));
            second[i] += (s <= rounding ? 0.0 : s);
            first[i] += t;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        nu[i] = second[i] == 0.0 ? 0.0 : second[i] / first[i];
        if (!std::isfinite(nu[i])) nu[i] = std::numeric_limits<double>::infinity();
        if (nu[i] < 1e-9) nu[i] = 0.0;
    }
    return nu;
}

// The permutation for a given measure (stable: ties keep the order of the user).
inline std::vector<std::size_t> equation_order(const Vector& nu, EquationOrder how) {
    std::vector<std::size_t> p(nu.size());
    std::iota(p.begin(), p.end(), std::size_t(0));
    if (how == EquationOrder::LinearFirst)
        std::stable_partition(p.begin(), p.end(), [&](std::size_t i) { return nu[i] == 0.0; });
    if (how == EquationOrder::ByNonlinearity)
        std::stable_sort(p.begin(), p.end(), [&](std::size_t a, std::size_t b) { return nu[a] < nu[b]; });
    return p;
}

namespace detail_nl {

// One sweep (or Newton step) of the chosen method, moving y in place.
inline bool one_sweep(Evaluator& ev, Vector& y, NonlinearMethod method, bool frozen) {
    switch (method) {
        case NonlinearMethod::Huang: return sweep_huang(ev, y, false, frozen);
        case NonlinearMethod::ModifiedHuang: return sweep_huang(ev, y, true, frozen);
        case NonlinearMethod::HuangOrthonormal: return sweep_huang_orthonormal(ev, y, frozen);
        case NonlinearMethod::ImplicitLU: return sweep_implicit_lu(ev, y, frozen);
        default: return newton_step(ev, y);
    }
}

// Solves (S + mu diag(S)) s = -g for S symmetric positive semidefinite, by Cholesky.  Unknowns with a
// zero diagonal (columns of J equal to zero) stay at 0.  False if the matrix is not numerically
// positive definite: the caller then increases mu.
inline bool damped_normal_solve(Matrix S, const Vector& g, double mu, Vector& s, NonlinearStats& st) {
    const std::size_t n = S.rows;
    for (std::size_t i = 0; i < n; ++i) S(i, i) = S(i, i) > 0.0 ? S(i, i) * (1.0 + mu) : 1.0;
    for (std::size_t j = 0; j < n; ++j) {
        double d = S(j, j);
        for (std::size_t k = 0; k < j; ++k) d -= S(j, k) * S(j, k);
        if (!(d > 1e-15 * S(j, j))) return false;
        S(j, j) = std::sqrt(d);
        for (std::size_t i = j + 1; i < n; ++i) {
            double v = S(i, j);
            for (std::size_t k = 0; k < j; ++k) v -= S(i, k) * S(j, k);
            S(i, j) = v / S(j, j);
        }
    }
    s.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double v = -g[i];
        for (std::size_t k = 0; k < i; ++k) v -= S(i, k) * s[k];
        s[i] = v / S(i, i);
    }
    for (std::size_t i = n; i-- > 0;) {
        double v = s[i];
        for (std::size_t k = i + 1; k < n; ++k) v -= S(k, i) * s[k];
        s[i] = v / S(i, i);
    }
    st.multiplications += static_cast<long long>(n * n * n / 6 + n * n);
    return true;
}

// The Levenberg-Marquardt step of section C from a point where the Jacobian is J and ||F||_2 = phi.  try_point(s) moves
// by s and returns the new ||F||_2.  mu grows until the decrease is sufficient.
enum class LmOutcome { Accepted, Stationary, NoDecrease, NotFinite };
template <class TryPoint>
LmOutcome levenberg_marquardt(const Matrix& J, const Vector& F, double phi, const RobustOptions& ro, NonlinearStats& st,
                              TryPoint try_point) {
    const std::size_t n = J.rows;
    Matrix S(n, n, 0.0);                 // J^T J
    Vector g(n, 0.0), s;                 // J^T F
    double jj = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t r = 0; r < n; ++r) {
            g[r] += J(i, r) * F[i];
            for (std::size_t c = 0; c < n; ++c) S(r, c) += J(i, r) * J(i, c);
            jj += J(i, r) * J(i, r);
        }
    st.multiplications += static_cast<long long>(n * n * n / 2 + n * n);
    const double gn = norm(g);
    if (!std::isfinite(gn)) return LmOutcome::NotFinite;
    if (gn <= ro.stationary_tol * std::sqrt(jj) * phi) return LmOutcome::Stationary;
    for (double mu = 1e-3; mu <= 1e12; mu *= 10.0) {
        if (!damped_normal_solve(S, g, mu, s, st)) continue;
        const double phiz = try_point(s);
        // sufficient decrease measured on the slope: d(phi^2)/ds = 2 g^T s < 0
        if (phiz * phiz <= phi * phi + 2.0 * ro.armijo * dot(g, s) && phiz < phi) return LmOutcome::Accepted;
    }
    return LmOutcome::NoDecrease;        // none at working precision
}
inline NonlinearStop stop_after(LmOutcome lm) {
    return lm == LmOutcome::Stationary ? NonlinearStop::LocalMinimum
         : lm == LmOutcome::NotFinite  ? NonlinearStop::Breakdown : NonlinearStop::SmallStep;
}

// 2-norm of F, the quantity that every step decreases.  Overflow or NaN counts as "too large".
inline double merit(const Vector& F) {
    const double big = inf_norm(F);  // scaled, so that the squares do not overflow
    if (big == 0.0) return 0.0;
    double s = 0.0;
    for (double v : F) s += (v / big) * (v / big);
    const double v = big * std::sqrt(s);
    return std::isfinite(v) ? v : std::numeric_limits<double>::infinity();
}

}  // namespace detail_nl

// ------------------------------------------------------------------------------------------------
// The damped sweep alone (section A): the point x + s(lambda).  Exposed for study and tests; the
// solver below uses the same construction.  False on a breakdown.
// ------------------------------------------------------------------------------------------------
inline bool damped_sweep(const NonlinearSystem& sys, Vector& x, const Vector& Fx, double lambda,
                         NonlinearMethod method, const NonlinearOptions& opt, NonlinearStats& st) {
    NonlinearSystem shifted;
    shifted.n = sys.n;
    const double keep = 1.0 - lambda;
    // References are safe here: `shifted` does not outlive this function.
    shifted.f = [&sys, &Fx, keep](std::size_t i, const Vector& y) { return sys.f(i, y) - keep * Fx[i]; };
    if (sys.grad)
        shifted.grad = [&sys](std::size_t i, const Vector& y, double* g) { sys.grad(i, y, g); };
    detail_nl::Evaluator ev(lambda == 1.0 ? sys : shifted, opt, st);
    return detail_nl::one_sweep(ev, x, method, opt.row_point == RowPoint::Frozen);
}

// ------------------------------------------------------------------------------------------------
// The globalised solver.  The meaning of `opt` is that of solve_nonlinear, except that
// opt.line_search and opt.max_halvings are ignored (the damping replaces them).
//
//   RobustResult r = solve_nonlinear_robust(sys, x0, NonlinearMethod::ImplicitLU);
//
// With NonlinearMethod::Newton it is the classical damped Newton method, the fair term of
// comparison: same tests, same fallback, only the sweep changes.
// ------------------------------------------------------------------------------------------------
inline RobustResult solve_nonlinear_robust(const NonlinearSystem& sys, Vector x0,
                                           NonlinearMethod method = NonlinearMethod::ImplicitLU,
                                           RobustOptions ro = {}, NonlinearOptions opt = {},
                                           bool keep_iterates = false) {
    using namespace detail_nl;
    if (sys.n == 0 || x0.size() != sys.n || !sys.f)
        throw std::invalid_argument("solve_nonlinear_robust: inconsistent system / starting point");
    if (!(ro.shrink > 0.0 && ro.shrink < 1.0 && ro.grow >= 1.0 && ro.min_damping > 0.0))
        throw std::invalid_argument("solve_nonlinear_robust: need 0 < shrink < 1 <= grow, min_damping > 0");
    if (opt.derivatives == Derivatives::ReducedFiniteDifference &&
        method != NonlinearMethod::ImplicitLU && method != NonlinearMethod::HuangOrthonormal)
        opt.derivatives = Derivatives::FiniteDifference;
    const std::size_t n = sys.n;

    RobustResult res;
    NonlinearStats& st = res.stats;
    const auto t0 = std::chrono::steady_clock::now();

    // The equations in the order in use.  F below is always in THIS order; the norms do not depend on it.
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t(0));
    NonlinearSystem cur = sys;
    auto evalF = [&](const Vector& y) {
        Vector r(n);
        for (std::size_t i = 0; i < n; ++i) r[i] = cur.f(i, y);
        st.component_evals += static_cast<long long>(n);
        return r;
    };

    Vector x = std::move(x0);
    Vector Fx = evalF(x);
    double phi = merit(Fx);
    double lambda = 1.0;  // Damping::Sweep: first lambda tried in the next iteration
    // Options of the frozen sweep.  It needs whole gradients, not only the reduced ones.
    NonlinearOptions frozen_opt = opt;
    frozen_opt.row_point = RowPoint::Frozen;
    if (opt.derivatives == Derivatives::ReducedFiniteDifference)
        frozen_opt.derivatives = Derivatives::FiniteDifference;
    // "No progress" is judged on ||F||_2, which decreases at every step (the largest component may
    // well grow for a while): less than 0.1% in opt.no_progress iterations.
    double phi_mark = phi;
    int since_mark = 0;

    auto finish = [&](NonlinearStop s) {
        res.stop = s;
        res.converged = (s == NonlinearStop::Residual);
        res.order = order;
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    };
    res.x = x;
    res.fnorm = inf_norm(Fx);
    res.history.push_back(res.fnorm);
    if (keep_iterates) res.iterates.push_back(x);
    if (!std::isfinite(phi)) return finish(NonlinearStop::Breakdown);
    if (res.fnorm <= opt.eps_f) return finish(NonlinearStop::Residual);
    if (ro.order != EquationOrder::Natural && method != NonlinearMethod::Newton) {
        const Vector nu = equation_nonlinearity(sys, x, Fx);
        st.component_evals += static_cast<long long>(4 * n);
        order = equation_order(nu, ro.order);
        cur = permuted_system(sys, order);
        const Vector Fu = Fx;
        for (std::size_t i = 0; i < n; ++i) Fx[i] = Fu[order[i]];
    }

    Vector z, Fz;  // the accepted point and its F
    for (int it = 1; it <= opt.max_iter; ++it) {
        st.iterations = it;
        bool accepted = false;
        double phiz = phi;

        // Tries the points x + tau (y - x), tau = 1, 1/2, 1/4, ...  `step` is the fraction of ||F||
        // that the point y should remove.  Leaves the accepted point in z, Fz, phiz and returns its tau.
        auto search = [&](const Vector& y, double step, int trials) {
            double tau = 1.0;
            for (int trial = 0; trial <= trials; ++trial, tau *= 0.5) {
                z = x;
                for (std::size_t j = 0; j < n; ++j) z[j] += tau * (y[j] - x[j]);
                Fz = evalF(z);
                phiz = merit(Fz);
                if (trial > 0) ++st.halvings;
                if (phiz <= (1.0 - ro.armijo * tau * step) * phi) return tau;
            }
            return 0.0;
        };
        bool full = false;  // the first sweep was accepted as it is

        if (ro.damping == Damping::FrozenRows || method == NonlinearMethod::Newton) {
            // First the ABS sweep; then, if its segment fails, the sweep with the rows at x.  Where the
            // rows are at x in any case (Newton) there is only the second part.
            const bool always_frozen = method == NonlinearMethod::Newton || opt.row_point == RowPoint::Frozen;
            for (int part = always_frozen ? 1 : 0; part < 2 && !accepted; ++part) {
                Vector y = x;
                ++res.sweeps;
                if (!damped_sweep(cur, y, Fx, 1.0, method, part == 0 ? opt : frozen_opt, st)) continue;
                const double tau = search(y, 1.0, part == 0 ? ro.segment_trials : ro.newton_trials);
                accepted = tau > 0.0;
                full = tau == 1.0 && (part == 0 || always_frozen);
            }
        } else {
            for (double lam = lambda; !accepted && lam >= ro.min_damping; lam *= ro.shrink) {
                Vector y = x;
                ++res.sweeps;
                if (!damped_sweep(cur, y, Fx, lam, method, opt, st)) continue;
                const double tau = search(y, lam, ro.segment_trials);
                if (tau == 0.0) continue;
                accepted = true;
                full = lam * tau == 1.0;
                lambda = std::min(1.0, ro.grow * lam * tau);  // start of the next iteration
            }
            if (!accepted) lambda = 1.0;
        }

        // ---- fallback: Levenberg-Marquardt ----------------------------------------------------
        if (!accepted) {
            if (!ro.fallback) return finish(NonlinearStop::Breakdown);
            Matrix J(n, n);
            Evaluator ev(cur, opt, st);
            for (std::size_t i = 0; i < n; ++i) ev.gradient(i, x, Fx[i], J.row(i));
            const auto try_point = [&](const Vector& s) {
                z = x;
                for (std::size_t j = 0; j < n; ++j) z[j] += s[j];
                Fz = evalF(z);
                return phiz = merit(Fz);
            };
            const LmOutcome lm = levenberg_marquardt(J, Fx, phi, ro, st, try_point);
            if (lm != LmOutcome::Accepted) return finish(stop_after(lm));
            ++res.fallback_steps;
        }
        if (!full) ++res.damped_iterations;

        // ---- the common end of an iteration ------------------------------------------------------
        double dx = 0.0;
        for (std::size_t j = 0; j < n; ++j) dx = std::max(dx, std::fabs(z[j] - x[j]));
        const double xn = inf_norm(x);
        x = z;
        Fx = Fz;
        phi = phiz;
        const double fnew = inf_norm(Fx);
        res.history.push_back(fnew);
        if (keep_iterates) res.iterates.push_back(x);
        if (fnew < res.fnorm) {
            res.fnorm = fnew;
            res.x = x;
            res.best_iteration = it;
        }
        ++since_mark;
        if (phi < 0.999 * phi_mark) { phi_mark = phi; since_mark = 0; }
        if (fnew <= opt.eps_f) return finish(NonlinearStop::Residual);
        if (dx <= opt.xtol * xn) return finish(NonlinearStop::SmallStep);
        if (since_mark >= opt.no_progress) return finish(NonlinearStop::NoProgress);
    }
    return finish(NonlinearStop::MaxIterations);
}

}  // namespace absla
