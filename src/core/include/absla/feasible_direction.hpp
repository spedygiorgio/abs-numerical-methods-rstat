// feasible_direction.hpp - minimise a smooth function under LINEAR constraints: three classical
// methods that are ONE method, with three choices of the Abaffian.
//
// THE PROBLEM
//      minimise f(x)   subject to   a_i^T x  = b_i  (first `equalities` rows),   a_i^T x >= b_i  (others)
//
// THE ABS VIEW  (Spedicato-Xia, NATO ASI 434, 1994, section 8)
//   Let A hold the constraints that must stay satisfied with equality and H be the Abaffian after
//   processing its rows.  Then  A H^T = 0, so EVERY direction that keeps A x = b is  d = -H^T q.
//   With g = grad f(x) and  q = Z H g, Z symmetric positive definite,                        (8.8)
//        d = -H^T Z H g      satisfies      g^T d = -(H g)^T Z (H g) < 0     unless  H g = 0,
//   a descent direction; and H g = 0 means  g = A^T lambda, i.e. a stationary point.  Then:
//
//      Abaffian of        Z     direction             classical name
//      implicit LX        I     -H^T H g              Wolfe 1967, reduced gradient
//      Huang (G = I)      I     -H g                  Rosen 1960, gradient projection
//      Xia, H_1 = G^{-1}  G     -H g                  Goldfarb-Idnani 1983, projected (quasi-)Newton
//
//   NOTE ON THE SOURCE.  The chapter lists the three as cases of (8.6), i.e. Z = I.  For Xia this
//   cannot be: with H_1 = G^{-1},  H^T H g is not the vector (8.7).  The right choice is Z = G,
//   because an Abaffian satisfies  H H_1^{-1} H = H, hence  H^T G H g = H g, which is (8.7).  Also,
//   (8.6) has a minus sign that disagrees with (8.1) and (8.4): there x_new = x - alpha p needs
//   p^T g > 0.  Here the convention is x_new = x + alpha d with d = -p.  Tests check both points.
//
// INEQUALITIES: ACTIVE SET
//   The inequalities satisfied with equality are held as if they were equations.
//     * ADD: the step along d stops at the first constraint not held that becomes active.
//     * REMOVE: near a stationary point of the constraints held, if some multiplier is negative,
//       f decreases by leaving that constraint: the most negative one is removed.
//   Each change is one row of the Abaffian, O(n^2) or less (xia.hpp, incremental.hpp).
//   For Rosen and Xia the new direction leaves the removed constraint on the right side, always:
//   a_k^T d = -lambda_k / (y^T y) > 0.  For Wolfe this holds only exactly at the stationary point, so
//   there the first direction after a removal is the old one plus the edge along which only the
//   removed constraint changes: again a member of the class, with the right sign by construction.
//
// WHAT TO EXPECT
//   Wolfe and Rosen are steepest descent methods inside the face: robust, but linearly convergent
//   and slow on ill-conditioned problems, as the originals.  Xia with the BFGS update of G converges
//   superlinearly; it is the one to use.  The other two are here to show the unification and to compare.
#pragma once
#include <functional>
#include <memory>
#include <utility>

#include "incremental.hpp"
#include "quadratic_programming.hpp"

namespace absla {

enum class FeasibleDirection {
    Wolfe,   // implicit LX: reduced gradient
    Rosen,   // Huang: gradient projection
    Xia      // Xia: projected quasi-Newton (BFGS), or projected Newton with a constant given G
};

struct FeasibleDirectionOptions {
    FeasibleDirection method = FeasibleDirection::Xia;
    Matrix G;                    // Xia only: approximation of the Hessian at x0 (empty = I, scaled)
    bool bfgs = true;            // Xia only: update G at each step; false keeps G constant
    // Stop when no multiplier has the wrong sign and |grad f - A^T lambda|_inf <= tol |grad f|_inf.  Xia only: also when the
    // decrease of f that the quasi-Newton model still promises is below tol^2 |f|, because without active constraints grad f
    // goes to zero and the first test alone would never be satisfied.  Neither test depends on the units of f and x.  For
    // Wolfe and Rosen, which have no model, the first test has 1 + |grad f| on the right.
    double tol = 1e-7;
    std::size_t max_iter = 2000;
};

struct FeasibleDirectionResult {
    enum class Status {
        Converged,        // first-order (Kuhn-Tucker) conditions satisfied
        Infeasible,       // the constraints have no common point
        IterationLimit,
        NoStart,          // no feasible point was found, nor a proof that there is none
        Undefined,        // f or its gradient is not a number at the (feasible) starting point
        Stalled,          // no further decrease possible in this arithmetic; see kkt_residual
        Unbounded         // f decreases without limit along a feasible direction
    };
    Status status = Status::IterationLimit;
    Vector x;
    Vector lambda;                        // one multiplier per row, zero for the rows not held
    std::vector<std::size_t> active;      // rows held at the end
    double f = 0;
    double kkt_residual = 0;              // |grad f - A^T lambda|_inf at the last point
    std::size_t iterations = 0, evaluations = 0;   // evaluations of f and its gradient together
    std::size_t additions = 0, removals = 0;       // changes of the active set, start excluded
    bool ok() const { return status == Status::Converged; }
};

// Computes f(x) and writes the gradient in g (already of the right size).
using Objective = std::function<double(const Vector& x, Vector& g)>;

namespace detail {

// What the solver needs from an Abaffian.  Row numbers are positions in the order of insertion.
struct HeldRows {
    virtual ~HeldRows() = default;
    virtual bool add(const double* a) = 0;                       // false if dependent
    virtual void remove(std::size_t k, const Vector& g) = 0;     // g: gradient at the current point
    virtual Vector direction(const Vector& g) = 0;               // the descent direction d
    virtual Vector multipliers(const Vector& g) const = 0;
    virtual void step_done(double /*alpha*/, const Vector& /*change of g*/) {}
};

struct WolfeRows : HeldRows {          // implicit LX in compact form
    IncrementalLx lx;
    Vector pending;                    // direction prepared by remove(), used once
    explicit WolfeRows(std::size_t n) : lx(n, 1e-13, 1e-8, true) {}
    // b = 0: the solution stored by IncrementalLx stays zero and is not used here.
    bool add(const double* a) override { return lx.add_equation(a, 0.0) == IncrementalLx::Status::Added; }
    void remove(std::size_t k, const Vector& g) override {
        pending = lx.expand(lx.reduce(g));
        const Vector u = lx.release_direction(k);
        const double um = max_abs(u), slope = dot(u, g);         // slope = multiplier of row k (< 0)
        for (std::size_t j = 0; j < g.size(); ++j) pending[j] = -pending[j] - u[j] * slope / (um * um);
        lx.remove_equation(k);
    }
    Vector direction(const Vector& g) override {
        if (!pending.empty()) return std::exchange(pending, Vector());
        Vector d = lx.expand(lx.reduce(g));                      // Z Z^T g = H^T H g
        for (double& v : d) v = -v;
        return d;
    }
    Vector multipliers(const Vector& g) const override { return lx.multipliers(g); }
};

struct XiaRows : HeldRows {            // Xia; with G = I and no update it is Huang, i.e. Rosen
    XiaAbaffian xia;
    bool update, scale_first;
    Vector w;                          // coordinates of the last direction, d = J w
    XiaRows(XiaAbaffian x, bool update_G, bool scale) : xia(std::move(x)), update(update_G), scale_first(scale) {}
    bool add(const double* a) override { return xia.add_row(a, 1e-13); }
    void remove(std::size_t k, const Vector&) override { xia.remove_row(k); }
    Vector direction(const Vector& g) override {
        w = xia.apply_JT(g.data());
        for (std::size_t j = 0; j < w.size(); ++j) w[j] = j < xia.rank() ? 0.0 : -w[j];
        return xia.apply_J(w);
    }
    Vector multipliers(const Vector& g) const override { return xia.multipliers(g); }
    void step_done(double alpha, const Vector& y) override {
        if (!update) return;
        for (double& v : w) v *= alpha;
        if (scale_first) {             // first step from G = I: give G the size of the true Hessian
            const double sy = dot(xia.apply_J(w), y), yy = dot(y, y);
            if (sy > 0 && yy > 0) {
                const double f = std::sqrt(sy / yy);
                xia.scale(f);
                for (double& v : w) v /= f;                      // the step J w is still the same
                scale_first = false;
            }
        }
        xia.bfgs_update(w, y);         // skipped by itself when the curvature is not positive
    }
};

// Line search along d from (f0, slope0 < 0): find alpha <= limit with enough decrease and a slope
// reduced to  |slope| <= c2 |slope0|  (strong Wolfe conditions), by secant steps kept in a bracket.
// If the decrease is still going on at `limit` then alpha = limit, exactly.  A point where f or its gradient is not a
// number counts as too far.
struct LineSearch {
    double alpha = 0, f = 0;
    Vector x, g;
    bool ok = false, unbounded = false;
};
inline LineSearch line_search(const Objective& fun, const Vector& x0, const Vector& d, double f0, double slope0,
                              double first, double limit, double c2, std::size_t& evaluations) {
    const double noise = 1e-14 * std::fabs(f0);                  // rounding error of f
    const double inf = std::numeric_limits<double>::infinity();
    const std::size_t n = x0.size();
    LineSearch best, now;
    now.x.resize(n), now.g.resize(n);
    double lo = 0, flo = f0, slo = slope0, hi = inf, a = std::min(first, limit);
    for (int trial = 0; trial < 60; ++trial) {
        for (std::size_t j = 0; j < n; ++j) now.x[j] = x0[j] + a * d[j];
        now.f = fun(now.x, now.g);
        now.alpha = a;
        ++evaluations;
        const double s = dot(now.g, d);
        if (!std::isfinite(s)) now.f = inf;
        double next;
        if (!std::isfinite(now.f) || now.f > f0 + 1e-4 * a * slope0 + noise) {
            hi = a;                                              // too long: minimum of a parabola
            const double w = a - lo, q = std::isfinite(now.f) ? now.f - flo - slo * w : inf;
            next = q > 0 && q < inf ? lo - slo * w * w / (2 * q) : lo + 0.1 * w;
        } else {
            now.ok = true;
            if (best.x.empty() || now.f <= best.f) best = now;
            if (std::fabs(s) <= c2 * std::fabs(slope0) || (s < 0 && a >= limit)) return now;
            const double secant = s != slo ? a - s * (a - lo) / (s - slo) : inf;
            if (s > 0) {
                hi = a;
                next = secant;
            } else {
                const double grown = a - lo;
                lo = a, flo = now.f, slo = s;
                next = hi < inf ? secant : std::min(std::max(secant > a ? secant : inf, a + grown), a + 9 * grown);
            }
        }
        if (hi < inf) {
            const double w = hi - lo;                            // stay inside the bracket
            if (w <= 1e-15 * hi) break;
            next = std::min(std::max(next, lo + 0.05 * w), hi - 0.05 * w);
        } else if (a > 1e20 * first) {
            best.unbounded = true;
            break;
        }
        a = std::min(next, limit);
    }
    return best;                                                 // best point found; ok = false if none
}
}  // namespace detail

// x0 does not need to be feasible: if it is not, the nearest feasible point is used.
inline FeasibleDirectionResult minimize_linear_constraints(const Objective& fun, const LinearConstraints& constraints,
                                                           const Vector& x0, const FeasibleDirectionOptions& opt = {}) {
    using Status = FeasibleDirectionResult::Status;
    const std::size_t n = x0.size();
    const detail::UnitRows c(constraints, n);
    const std::size_t m = c.A.rows;
    const double inf = std::numeric_limits<double>::infinity();
    FeasibleDirectionResult out;
    out.x = x0;
    out.lambda.assign(m, 0.0);
    Vector& x = out.x;

    // ---- a feasible start ---------------------------------------------------------------------
    double worst = 0;
    for (std::size_t i = 0; i < m; ++i) {
        const double v = c.violation(i, x);
        if (v > 0) worst = std::max(worst, v / (std::fabs(c.b[i]) + detail::max_abs(x)));
    }
    if (worst > 1e-12) {
        const QpResult start = find_feasible_point(constraints, x0);
        if (!start.ok()) {
            out.status = start.status == QpResult::Status::Infeasible ? Status::Infeasible : Status::NoStart;
            return out;
        }
        x = start.x;
    }

    // The largest coordinate met on the way: rounding errors of the slacks are proportional to it.
    double reach = detail::max_abs(x);

    // ---- the Abaffian of the chosen method, and the rows active at the start --------------------
    std::unique_ptr<detail::HeldRows> rows;
    const bool xia = opt.method == FeasibleDirection::Xia, own_G = xia && opt.G.rows > 0;
    if (own_G && opt.G.rows != n) throw std::invalid_argument("absla::minimize_linear_constraints: size of G");
    if (opt.method == FeasibleDirection::Wolfe)
        rows = std::make_unique<detail::WolfeRows>(n);
    else
        rows = std::make_unique<detail::XiaRows>(own_G ? XiaAbaffian(opt.G) : XiaAbaffian(n), xia && opt.bfgs, !own_G);
    std::vector<std::size_t>& held = out.active;
    std::vector<char> in(m, 0);
    auto hold = [&](std::size_t i) {
        if (!rows->add(c.A.row(i))) return false;
        held.push_back(i);
        in[i] = 1;
        return true;
    };
    for (std::size_t i = 0; i < m; ++i)
        if (i < c.equalities || c.slack(i, x) <= 1e-10 * (std::fabs(c.b[i]) + reach)) hold(i);   // dependent: skipped

    Vector g(n), lambda, y(n);
    out.f = fun(x, g);
    ++out.evaluations;
    if (!std::isfinite(out.f) || !std::isfinite(detail::max_abs(g)) || !std::isfinite(norm(g))) {
        out.status = Status::Undefined;
        return out;
    }
    double f_max = std::fabs(out.f), g_max = detail::max_abs(g);   // the largest met: they measure the rounding errors
    double last_decrease = 0;           // alpha * slope of the last step, to guess the next alpha
    std::size_t zero_steps = 0;
    int flat = 0;                       // consecutive steps that did not decrease f

    for (;; ++out.iterations) {
        // ---- multipliers and Kuhn-Tucker test ----------------------------------------------------
        lambda = rows->multipliers(g);
        Vector rest(g);                                          // g - A^T lambda
        for (std::size_t j = 0; j < held.size(); ++j)
            for (std::size_t t = 0; t < n; ++t) rest[t] -= lambda[j] * c.A(held[j], t);
        out.kkt_residual = detail::max_abs(rest);
        const double accept = opt.tol * (detail::max_abs(g) + (xia ? 0 : 1));
        // The row to remove: the most negative multiplier; after many steps of length zero (a
        // degenerate vertex) the first negative one instead, Bland's rule against cycling.
        std::size_t out_row = held.size();
        double low = -accept;
        for (std::size_t j = 0; j < held.size(); ++j) {
            if (held[j] < c.equalities || lambda[j] >= low) continue;
            if (zero_steps > n && out_row < held.size() && held[j] > held[out_row]) continue;
            out_row = j;
            if (zero_steps <= n) low = lambda[j];
        }
        const bool removable = out_row < held.size();
        if (out.kkt_residual <= accept && !removable) {
            out.status = Status::Converged;
            break;
        }
        if (out.iterations >= opt.max_iter) break;
        if (removable && out.kkt_residual <= std::max(accept, 0.1 * std::fabs(lambda[out_row]))) {
            rows->remove(out_row, g);
            in[held[out_row]] = 0;
            held.erase(held.begin() + static_cast<std::ptrdiff_t>(out_row));
            ++out.removals;
        }

        // ---- direction, and the longest step allowed by the rows not held ----------------------------
        const Vector d = rows->direction(g);
        const double slope = dot(g, d), length = norm(d);
        // The model is trusted once G has the size of the Hessian, and only if the gradient has become small too.
        const bool newton = xia && (own_G || last_decrease != 0);
        const bool small = newton && out.kkt_residual <= std::sqrt(opt.tol) * g_max;
        if (!(slope < 0) || (small && -slope <= opt.tol * opt.tol * std::fabs(out.f))) {
            out.status = small || slope == 0 ? Status::Converged : Status::Stalled;
            break;
        }
        double limit = inf;
        std::size_t hit = m;
        for (std::size_t i = c.equalities; i < m; ++i) {
            if (in[i]) continue;
            const double rate = dot(c.A.row(i), d.data(), n);
            if (rate >= -1e-11 * length) continue;               // does not get closer
            const double a = std::max(0.0, c.slack(i, x)) / -rate;
            if (a < limit) limit = a, hit = i;
        }

        // ---- step -------------------------------------------------------------------------------------
        bool at_limit = limit * length <= 1e-15 * reach;   // blocked at once
        if (at_limit) {
            ++zero_steps;
        } else {
            zero_steps = 0;
            // Quasi-Newton: the natural step is 1.  Gradient methods: same decrease as last time.
            const double unit = reach > 0 ? std::min(1.0, reach) : 1.0;       // length of the very first step
            const double first = newton ? 1.0 : last_decrease != 0 ? last_decrease / slope : unit / length;
            detail::LineSearch ls = detail::line_search(fun, x, d, out.f, slope, first, limit, xia ? 0.9 : 0.1,
                                                        out.evaluations);
            // A decrease that is a rounding error of the values of f met before, and small for the present one, is no progress: with
            // a gradient not in full agreement with f (differences) such steps could go on for ever.
            const double gain = out.f - ls.f;
            flat = ls.ok && (gain > 1e-16 * f_max || gain > 0.01 * std::fabs(out.f)) ? 0 : flat + 1;
            if (!ls.ok || ls.unbounded || flat == 3) {
                // No decrease found, or three steps without any.  If the one expected is below the rounding errors of f, the minimum
                // is reached.
                const bool finished = xia && -slope <= 1e-13 * f_max;
                out.status = ls.unbounded ? Status::Unbounded : finished ? Status::Converged : Status::Stalled;
                break;
            }
            for (std::size_t j = 0; j < n; ++j) y[j] = ls.g[j] - g[j];
            rows->step_done(ls.alpha, y);                        // before adding rows: A s = 0 holds now
            last_decrease = ls.alpha * slope;
            at_limit = ls.alpha >= limit;
            x = std::move(ls.x);
            g = std::move(ls.g);
            out.f = ls.f;
            f_max = std::max(f_max, std::fabs(out.f));
            g_max = std::max(g_max, detail::max_abs(g));
            reach = std::max(reach, detail::max_abs(x));
        }
        if (at_limit) {
            if (!hold(hit)) {                                    // numerically dependent: give up
                out.status = Status::Stalled;
                break;
            }
            ++out.additions;
        }
    }
    for (std::size_t j = 0; j < held.size() && j < lambda.size(); ++j)
        out.lambda[held[j]] = lambda[j] / c.length[held[j]];
    return out;
}

}  // namespace absla
