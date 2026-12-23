// nonlinear_quasi_newton.hpp - the quasi-Newton ABS methods N8-N11 with safeguards for poor starting points.
//
// The methods are those of nonlinear_multistep.hpp: one Jacobian at the start, then Broyden's rank-one updates, O(n^2) per
// iteration.  The safeguards are those of nonlinear_robust.hpp, adapted to a matrix that is only an approximation.
//
// WHAT IS DIFFERENT FROM THE SWEEPS WITH TRUE DERIVATIVES
//   The direction of a quasi-Newton step comes from an old matrix, corrected.  It may not be a descent direction of
//   ||F||, however short the step.  So when a step fails there are two suspects, the length and the matrix.  Values of F
//   are cheap and a Jacobian costs about n of them, hence this order of the attempts:
//     1. the quasi-Newton sweep, then a few points on its segment                        (values of F only)
//     2. a new Jacobian at x, the sweep with it, a few points on its segment
//     3. the same Jacobian with all the equations taken at x: this is the Newton step, whose segment always contains a
//        point where ||F|| decreases if the Jacobian is nonsingular
//     4. a Levenberg-Marquardt step with the same Jacobian                               (section C of nonlinear_robust.hpp)
//   If the matrix is already the Jacobian at x, 2 is skipped.  So one iteration computes at most ONE Jacobian.
//
//   A matrix can also be bad without failing: every step decreases ||F||, but very little.  After `poor_steps`
//   consecutive steps that reduce ||F||_2 by less than `poor_factor` the Jacobian is computed again (the same idea is in
//   MINPACK's hybrj, Powell 1970).  This solves no more problems, but saves about 5% of the work.
//
// THE ORDER OF THE EQUATIONS matters here too, because the moving form evaluates f_i at the point reached by the previous
// equations.  It is chosen as in section B of nonlinear_robust.hpp.
//
// With QuasiNewtonOptions::moving = false this is Broyden's method with the same safeguards, the fair term of comparison.
// Results: docs/NONLINEAR_ROBUST.md.
#pragma once
#include "nonlinear_multistep.hpp"
#include "nonlinear_robust.hpp"

namespace absla {

struct QuasiNewtonSafeguards {
    RobustOptions common;         // order, armijo, segment_trials, newton_trials, fallback, stationary_tol.
                                  // The options of Damping are not used
    int poor_steps = 2;           // consecutive poor steps after which the Jacobian is computed again; 0 = never
    double poor_factor = 0.5;     // a step is poor if ||F_new|| > poor_factor ||F||
};

struct QuasiNewtonResult : RobustResult {
    int jacobians = 0;            // Jacobians computed (also counted, entry by entry, in stats)
};

// restart_on_increase of `qo` is ignored (||F|| never increases), as opt.line_search and opt.max_halvings.
inline QuasiNewtonResult solve_quasi_newton_robust(const NonlinearSystem& sys, Vector x0, QuasiNewtonOptions qo = {},
                                                   QuasiNewtonSafeguards guard = {}, NonlinearOptions opt = {},
                                                   bool keep_iterates = false) {
    using namespace detail_nl;
    if (sys.n == 0 || x0.size() != sys.n || !sys.f)
        throw std::invalid_argument("solve_quasi_newton_robust: inconsistent system / starting point");
    if (opt.derivatives == Derivatives::ReducedFiniteDifference) opt.derivatives = Derivatives::FiniteDifference;
    const RobustOptions& ro = guard.common;
    const std::size_t n = sys.n;

    QuasiNewtonResult res;
    NonlinearStats& st = res.stats;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&](NonlinearStop s) {
        res.stop = s;
        res.converged = (s == NonlinearStop::Residual);
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    };

    // ---- start, and order of the equations ----------------------------------------------------------
    Vector x = std::move(x0), Fx;
    NonlinearSystem cur = sys;            // the equations in the order in use; F is always in this order
    {
        Evaluator ev(sys, opt, st);
        Fx = ev.F(x);
    }
    res.order.resize(n);
    std::iota(res.order.begin(), res.order.end(), std::size_t(0));
    double phi = merit(Fx);
    res.x = x;
    res.fnorm = inf_norm(Fx);
    res.history.push_back(res.fnorm);
    if (keep_iterates) res.iterates.push_back(x);
    if (!std::isfinite(phi)) return finish(NonlinearStop::Breakdown);
    if (res.fnorm <= opt.eps_f) return finish(NonlinearStop::Residual);
    if (ro.order != EquationOrder::Natural && qo.moving) {
        const Vector nu = equation_nonlinearity(sys, x, Fx);
        st.component_evals += static_cast<long long>(4 * n);
        res.order = equation_order(nu, ro.order);
        cur = permuted_system(sys, res.order);
        const Vector Fu = Fx;
        for (std::size_t i = 0; i < n; ++i) Fx[i] = Fu[res.order[i]];
    }
    Evaluator ev(cur, opt, st);

    // ---- the pieces of an iteration -------------------------------------------------------------------
    QuasiNewtonMatrix M(n, qo.form);
    bool usable = false;                  // M can be used for a sweep
    bool exact = false;                   // M.A is the Jacobian at the present x
    Vector z, Fz;                         // the point tried last, its F and its norm
    double phiz = phi;
    auto new_jacobian = [&] {
        ++res.jacobians;
        exact = true;
        usable = M.start(ev, x, Fx);
    };
    auto try_step = [&](const Vector& s, double tau) {
        z = x;
        for (std::size_t j = 0; j < n; ++j) z[j] += tau * s[j];
        Fz = ev.F(z);
        return phiz = merit(Fz);
    };
    // The sweeps of the method from x, then the points at tau = 1, 1/2, 1/4... of the segment.  Returns the tau accepted,
    // 0 if none.
    auto attempt = [&](bool moving, int sweeps, int trials) {
        Vector y = x;
        ++res.sweeps;
        for (int j = 0; j < sweeps; ++j) {
            Vector F0;
            if (!moving) F0 = j == 0 ? Fx : ev.F(y);
            if (!M.sweep(ev, y, F0, moving)) return 0.0;
        }
        for (std::size_t j = 0; j < n; ++j) y[j] -= x[j];
        double tau = 1.0;
        for (int trial = 0; trial <= trials; ++trial, tau *= 0.5) {
            if (trial > 0) ++st.halvings;
            if (try_step(y, tau) <= (1.0 - ro.armijo * tau) * phi) return tau;
        }
        return 0.0;
    };

    // ---- iterations -------------------------------------------------------------------------------------
    const int sweeps = std::max(1, qo.sweeps);
    double phi_mark = phi;                // "no progress" as in solve_nonlinear_robust
    int since_mark = 0, poor = 0;
    for (int it = 1; it <= opt.max_iter; ++it) {
        st.iterations = it;
        if (!usable || (guard.poor_steps > 0 && poor >= guard.poor_steps)) {
            if (!exact) new_jacobian();
            poor = 0;
        }
        double tau = usable ? attempt(qo.moving, sweeps, ro.segment_trials) : 0.0;
        const bool full = tau == 1.0;
        if (tau == 0.0 && !exact) {
            new_jacobian();
            if (usable) tau = attempt(qo.moving, sweeps, ro.segment_trials);
        }
        if (tau == 0.0 && usable) tau = attempt(false, 1, ro.newton_trials);
        if (tau == 0.0) {
            if (!ro.fallback) return finish(NonlinearStop::Breakdown);
            // Here M.A is the Jacobian at x: all the ways to this point have computed it.
            const LmOutcome lm = levenberg_marquardt(M.A, Fx, phi, ro, st, [&](const Vector& s) { return try_step(s, 1.0); });
            if (lm != LmOutcome::Accepted) return finish(stop_after(lm));
            ++res.fallback_steps;
        }
        if (!full) ++res.damped_iterations;
        poor = phiz > guard.poor_factor * phi ? poor + 1 : 0;

        double dx = 0.0;
        for (std::size_t j = 0; j < n; ++j) dx = std::max(dx, std::fabs(z[j] - x[j]));
        const double xn = inf_norm(x);
        if (usable) M.update(x, Fx, z, Fz, st);
        exact = false;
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
        if (phi < 0.999 * phi_mark) phi_mark = phi, since_mark = 0;
        if (fnew <= opt.eps_f) return finish(NonlinearStop::Residual);
        if (dx <= opt.xtol * xn) return finish(NonlinearStop::SmallStep);
        if (since_mark >= opt.no_progress) return finish(NonlinearStop::NoProgress);
    }
    return finish(NonlinearStop::MaxIterations);
}

}  // namespace absla
