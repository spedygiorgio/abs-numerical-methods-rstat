// stochastic.hpp - linear systems whose RIGHT-HAND SIDE IS RANDOM:  A xi = eta  (the ABS-S algorithm).
//
// =============================================================================================
// SOURCES
// =============================================================================================
//   [HXD01] H.-S. Han, Z.-Q. Xia, A. Del Popolo, "An ABS algorithm for a class of systems of
//           stochastic linear equations", arXiv:math/0105168 (2001).
//   [HDX09] The same authors, revised version, arXiv:0901.4036 (2009).
//
// =============================================================================================
// THE PROBLEM
// =============================================================================================
// A is an ordinary m x n matrix, eta is a random vector with the normal law N(v, S).  We look for a
// random vector xi with A xi = eta, and we want its LAW: the mean and the covariance matrix.
// Example: the entries of b are measurements with known errors; how uncertain is the solution?
//
// =============================================================================================
// THE IDEA OF THE PAPER
// =============================================================================================
// The ABS recipe (core.hpp) is run with random vectors in place of x and b:
//        tau_i = a_i^T xi_i - eta_i,    alpha_i = tau_i / (a_i^T p_i),    xi_{i+1} = xi_i - alpha_i p_i.
// H_i and p_i depend on A only, so they are ordinary matrices and vectors.  Hence every tau_i,
// alpha_i, xi_i is a linear function of eta, and linear functions of a normal vector are normal.
// The papers write the covariance of xi_{i+1} as a double sum of the covariances of the alpha_j,
// without saying how to compute those.
//
// =============================================================================================
// WHAT WE COMPUTE  (derived here)
// =============================================================================================
// We carry the linear functions themselves.  Everything is written as
//        xi_i = M_i xi_1 + G_i eta,                       M_1 = I,  G_1 = 0,
//        tau_i = (u^T M_i) xi_1 + (u^T G_i - v_i^T) eta,  u = A^T v_i     (v_i = e_i: u is the row a_i)
//        G_{i+1} = G_i - p_i (u^T G_i - v_i^T) / (u^T p_i),
//        M_{i+1} = M_i - p_i (u^T M_i) / (u^T p_i).
// Then any variance or covariance is a product with S.  At the end
//        xi = xi_1 - G (A xi_1 - eta),     A G A = A,     M = I - G A,
//        E xi = E xi_1 - G (A E xi_1 - v),     Cov xi = M Cov(xi_1) M^T + G S G^T.
// G is a generalised inverse of A, and WHICH one depends on the ABS parameters.  Differences from
// the papers:
//   * S is any covariance matrix, not only the identity;
//   * xi_1 can be random too, independent of eta.  The papers allow it in the algorithm, but their
//     formulas treat it as a constant;
//   * the scaled class (any v_i) is accepted.
//
// =============================================================================================
// THINGS TO KNOW
// =============================================================================================
// (a) REDUNDANT EQUATIONS.  When row i depends on the previous ones the system has a solution only if
//     tau_i = 0 with probability 1: mean AND variance must be zero.  With S = I, the case of the
//     papers, the variance of tau_i is at least 1, because eta_i is independent of the rest: then
//     a rank-deficient system never has a solution.  It can have one when S is singular.
// (b) THE SOLUTION IS NOT UNIQUE when rank(A) < n, and the ABS parameters choose it.  Among all the
//     solutions xi_1 - G (A xi_1 - eta) with fixed xi_1, HUANG'S METHOD HAS THE SMALLEST TOTAL VARIANCE
//     trace(Cov xi), for every S.  Proof (on the range of S, the only part that counts): its G is the
//     pseudoinverse A^+.  Any other choice is A^+ + N with A N = 0, the columns of A^+ are orthogonal to those of N, so
//     the variance is that of A^+ plus trace(N S N^T).  In the same way weighted Huang, H_1 = D,
//     minimises trace(D^-1 Cov xi).
// (c) CONDITIONING.  If xi_1 has law N(mu, C) and weighted Huang is run with H_1 = C, the law of xi is
//     the CONDITIONAL law of xi_1 given A xi_1 = b (take eta = b constant: S = 0).  This is Matheron's
//     rule of geostatistics (see Wilson et al., "Pathwise conditioning of Gaussian processes",
//     arXiv:2011.04026).  For data with errors, A x + e = b with e ~ N(0, R), use the unknowns (x, e).
// (d) THE PARAMETERS MUST NOT LOOK AT x, r OR b.  A method such as conjugate gradients takes p_i from
//     the residual, which here is random: p_i would be random, xi would not be a linear function
//     of eta and its law would not be normal.  Such parameters are rejected.
// (e) OTHER LAWS.  xi = xi_1 - G (A xi_1 - eta) holds for each single outcome, whatever the law of
//     eta.  The formulas for mean and covariance need only finite variances; only the statement
//     "xi is normal" needs a normal eta.  This answers questions 1 and 3 at the end of [HXD01].
//     Question 2, a random A, is really different: xi is not linear in A and its mean may not exist
//     (in one unknown, eta / a with a normal has no mean).
//
// Results and remarks on the papers: docs/STOCHASTIC.md.
// =============================================================================================
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core.hpp"
#include "level2.hpp"

namespace absla {

// A normal law N(mean, cov).  An empty `cov` means zero: a constant vector.  The solver checks that
// `cov` is symmetric with a nonnegative diagonal; that it is positive semidefinite is up to the caller.
struct NormalLaw {
    Vector mean;
    Matrix cov;
};

// The law of the violation tau_i and of the step length alpha_i of one executed step.
struct StochasticStep {
    std::size_t equation = 0;                // index i of the equation (0-based)
    double tau_mean = 0, tau_var = 0;
    double alpha_mean = 0, alpha_var = 0;    // VARIANCE: the standard deviation is its square root
};

struct StochasticOptions {
    Options abs;                 // tolerances and reprojection of the ABS engine
    // A redundant equation is compatible when the standard deviation of its tau is below this,
    // relative to the size of the terms.  A covariance rounded to 16 digits determines a zero standard
    // deviation only to about 8 digits, so smaller values make no sense.
    double sd_tol = 1e-6;
    std::size_t max_steps = 0;   // stop after this many executed steps (0: all the equations)
};

struct StochasticResult {
    NormalLaw law;               // the law of the solution xi
    Matrix G;                    // n x m: xi = xi_1 - G (A xi_1 - eta), for every outcome
    Matrix H;                    // final Abaffian: xi + H^T q is a solution too, for any q, random or not
                                 // (empty when the system has no solution)
    std::vector<StochasticStep> steps;
    Matrix alpha_cov;            // covariance matrix of the step lengths alpha_1 .. alpha_rank

    std::size_t rank = 0;
    std::vector<std::size_t> dependent_steps;   // redundant equations, satisfied with probability 1
    bool compatible = true;
    bool breakdown = false;      // a condition on the parameters failed (see core.hpp)
    std::size_t failed_step = 0;
    std::string message;         // after a failure the other fields describe the steps before it

    // The solution for ONE outcome of eta (and of xi_1): x1 - G (A x1 - eta).  Cost O(m n), no new
    // factorization.  Use it to draw samples, for any law of eta.
    Vector realize(const Matrix& A, const Vector& x1, const Vector& eta) const {
        if (x1.size() != G.rows || eta.size() != G.cols || A.rows != G.cols || A.cols != G.rows)
            throw std::invalid_argument("absla::StochasticResult::realize: wrong sizes");
        Vector r = matvec(A, x1), x = x1;
        for (std::size_t i = 0; i < r.size(); ++i) r[i] -= eta[i];
        for (std::size_t k = 0; k < x.size(); ++k) x[k] -= dot(G.row(k), r.data(), r.size());
        return x;
    }
};

namespace detail {

inline void check_law(const NormalLaw& law, std::size_t size, const char* what) {
    const std::string where = std::string("absla::solve_stochastic: ") + what;
    if (law.mean.size() != size) throw std::invalid_argument(where + ": wrong size of the mean");
    if (law.cov.rows == 0) return;
    if (law.cov.rows != size || law.cov.cols != size) throw std::invalid_argument(where + ": wrong size of the covariance");
    double largest = 0;
    for (double t : law.cov.data) largest = std::max(largest, std::fabs(t));
    for (std::size_t i = 0; i < size; ++i) {
        if (!(law.cov(i, i) >= 0)) throw std::invalid_argument(where + ": negative variance");
        for (std::size_t j = 0; j < i; ++j)
            if (!(std::fabs(law.cov(i, j) - law.cov(j, i)) <= 1e-12 * largest))
                throw std::invalid_argument(where + ": the covariance is not symmetric");
    }
}

// Variance f^T S f of the random number f^T y, where S = Cov y.  Rounding can make it slightly negative.
inline double variance(const Vector& f, const Matrix& S) {
    return S.rows ? std::max(0.0, dot(f, matvec(S, f))) : 0.0;
}
// Size of the terms of f^T y, sum |f_j| sd(y_j): the unit for deciding that a variance is zero.
inline double sd_scale(const Vector& f, const Matrix& S) {
    double t = 0;
    for (std::size_t j = 0; j < S.rows; ++j) t += std::fabs(f[j]) * std::sqrt(S(j, j));
    return t;
}
// F S F^T, made exactly symmetric.  F has one row per component.
inline Matrix sandwich(const Matrix& F, const Matrix& S) {
    Matrix FS(F.rows, S.cols);                               // S is symmetric
    for (std::size_t i = 0; i < F.rows; ++i) add_product(1.0, S.data.data(), S.rows, S.cols, S.cols, F.row(i), FS.row(i));
    Matrix C(F.rows, F.rows);
    for (std::size_t i = 0; i < F.rows; ++i)
        add_product(1.0, F.data.data(), i + 1, F.cols, F.cols, FS.row(i), C.row(i));
    for (std::size_t i = 0; i < F.rows; ++i)
        for (std::size_t j = 0; j < i; ++j) C(j, i) = C(i, j);
    return C;
}

// The parameters `prm`, forced to work without x, r and b (point (d) of the header): these are
// replaced by NaN, so a vector computed from them contains NaN and is refused.  A rule that only
// COMPARES entries of x, r or b would not be caught.  Every scaling vector is recorded in `V`,
// also for the redundant equations, which solve_generic does not return.
inline Parameters blind_parameters(const Parameters& prm, std::size_t m, std::size_t n,
                                   std::shared_ptr<std::vector<Vector>> V) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto hidden_m = std::make_shared<const Vector>(m, nan);
    auto hidden_n = std::make_shared<const Vector>(n, nan);
    auto wrap = [=](ParamFn f) -> ParamFn {
        if (!f) return f;
        return [=](const State& st) {
            Vector out = f(State{st.i, st.executed, st.A, *hidden_m, st.H, *hidden_n, *hidden_m, st.s, st.p});
            for (double t : out)
                if (std::isnan(t))
                    throw std::invalid_argument("absla::solve_stochastic: the parameters of this method depend on x, "
                                                "on the residual or on b, which are random here");
            return out;
        };
    };
    Parameters P = prm;
    P.z = wrap(prm.z);
    P.w = wrap(prm.w);
    const ParamFn v = wrap(prm.v);
    P.v = [v, V, m](const State& st) {
        V->push_back(v ? v(st) : unit(m, st.i));
        return V->back();
    };
    return P;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------
// solve_stochastic: the law of the solution of  A xi = eta.
//   A      m x n matrix, not random
//   eta    law of the right-hand side
//   prm    the ABS method (subclasses.hpp).  params::huang() gives the smallest total variance
//   opt    tolerances; opt.abs.reprojections = 1 is advisable with Huang (needs H_1 = I)
//   start  law of xi_1, independent of eta.  Empty mean: xi_1 = 0
// Cost: that of solve_generic, plus O(n m rank) for G, O(n^2 rank) when xi_1 is random, and the
// products with the covariances, O(n m (m + n)).
// ---------------------------------------------------------------------------------------------
inline StochasticResult solve_stochastic(const Matrix& A, const NormalLaw& eta, const Parameters& prm,
                                         const StochasticOptions& opt = {}, NormalLaw start = {}) {
    const std::size_t m = A.rows, n = A.cols;
    if (!prm.z) throw std::invalid_argument("absla::solve_stochastic: parameter z is required");
    if (start.mean.empty() && start.cov.rows == 0) start.mean.assign(n, 0.0);
    detail::check_law(eta, m, "right-hand side");
    detail::check_law(start, n, "starting point");
    const Matrix& S = eta.cov;          // Cov(eta), empty if constant
    const Matrix& C1 = start.cov;       // Cov(xi_1), empty if constant

    // ---- 1. the ordinary ABS method on the MEANS.  It gives the directions p_i, the scaling vectors
    //         and the final Abaffian, and it checks the mean of tau for the redundant equations.
    auto all_v = std::make_shared<std::vector<Vector>>();
    GenericResult g = solve_generic(A, eta.mean, detail::blind_parameters(prm, m, n, all_v), opt.abs, start.mean,
                                    opt.max_steps);

    // ---- 2. the same steps on the linear functions of (xi_1, eta).
    StochasticResult res;
    res.compatible = g.compatible;
    res.breakdown = g.breakdown;
    res.failed_step = g.failed_step;
    res.message = g.message;
    res.law.mean = start.mean;
    Matrix& G = res.G;
    G = Matrix(n, m);
    Matrix M = C1.rows ? Matrix::identity(n) : Matrix();      // needed only when xi_1 is random
    std::vector<Vector> alpha_eta, alpha_start;               // alpha_i as a linear function of eta and xi_1
    std::size_t next_dependent = 0;
    Vector row_norm(m);                                       // the units of the coefficients of eta
    for (std::size_t j = 0; j < m; ++j) row_norm[j] = norm(A.row(j), n);

    // `step` runs over the equations looked at; the one where solve_generic failed is not included.
    const std::size_t looked_at = g.rank + g.dependent_steps.size();
    for (std::size_t step = 0; step < looked_at; ++step) {
        const Vector& v = (*all_v)[step];
        const Vector u = matTvec(A, v);
        // tau = f_start . xi_1 + f_eta . eta
        Vector uG(m, 0.0);
        detail::add_product_T(1.0, G.data.data(), n, m, m, u.data(), uG.data());
        Vector f_eta = uG, f_start;
        for (std::size_t j = 0; j < m; ++j) f_eta[j] -= v[j];
        if (C1.rows) {
            f_start.assign(n, 0.0);
            detail::add_product_T(1.0, M.data.data(), n, n, n, u.data(), f_start.data());
        }
        const double tau_var = detail::variance(f_eta, S) + detail::variance(f_start, C1);

        if (next_dependent < g.dependent_steps.size() && g.dependent_steps[next_dependent] == step) {
            // Redundant equation.  Its mean is right (checked above); its variance must vanish too.
            ++next_dependent;
            double scale = detail::sd_scale(uG, S) + detail::sd_scale(v, S);
            for (std::size_t j = 0; j < C1.rows; ++j) scale += norm(u) * std::sqrt(C1(j, j));
            // A coefficient of eta that should be zero is a rounding error of the largest ones.  If eta_j is the
            // only random component, that error alone makes both sides of the test below.
            double size = 0, noise = 0;
            for (std::size_t j = 0; j < m; ++j) size = std::max(size, std::max(std::fabs(uG[j]), std::fabs(v[j])) * row_norm[j]);
            for (std::size_t j = 0; j < S.rows; ++j)
                if (row_norm[j] > 0) noise += 1e-13 * size / row_norm[j] * std::sqrt(S(j, j));
            if (std::sqrt(tau_var) > opt.sd_tol * scale + noise) {
                res.compatible = false;
                res.breakdown = false;
                res.failed_step = step;
                res.message = "incompatible system: a redundant equation has a right-hand side that is not "
                              "determined by the others";
                break;
            }
            res.dependent_steps.push_back(step);
            continue;
        }

        const Vector& p = g.P[res.rank];
        const double up = dot(u, p);
        StochasticStep st;
        st.equation = step;
        st.tau_mean = dot(u, res.law.mean) - dot(v, eta.mean);
        st.tau_var = tau_var;
        st.alpha_mean = st.tau_mean / up;
        st.alpha_var = tau_var / (up * up);
        res.steps.push_back(st);

        for (double& t : f_eta) t /= up;                     // from tau to alpha
        for (double& t : f_start) t /= up;
        for (std::size_t k = 0; k < n; ++k) res.law.mean[k] -= st.alpha_mean * p[k];   // xi <- xi - alpha p
        detail::add_outer(-1.0, p.data(), f_eta.data(), G.data.data(), n, m, m);
        if (C1.rows) detail::add_outer(-1.0, p.data(), f_start.data(), M.data.data(), n, n, n);
        alpha_eta.push_back(std::move(f_eta));
        alpha_start.push_back(std::move(f_start));
        ++res.rank;
    }

    // ---- 3. covariances of the solution and of the step lengths.
    res.law.cov = Matrix(n, n);
    res.alpha_cov = Matrix(res.rank, res.rank);
    auto add = [&](const Matrix& F, const std::vector<Vector>& f, const Matrix& cov) {
        const Matrix X = detail::sandwich(F, cov);
        for (std::size_t k = 0; k < X.data.size(); ++k) res.law.cov.data[k] += X.data[k];
        Matrix R(res.rank, cov.rows);
        for (std::size_t i = 0; i < res.rank; ++i) std::copy(f[i].begin(), f[i].end(), R.row(i));
        const Matrix Y = detail::sandwich(R, cov);
        for (std::size_t k = 0; k < Y.data.size(); ++k) res.alpha_cov.data[k] += Y.data[k];
    };
    if (S.rows) add(G, alpha_eta, S);
    if (C1.rows) add(M, alpha_start, C1);
    if (res.compatible && !res.breakdown) res.H = std::move(g.H);
    return res;
}

}  // namespace absla
