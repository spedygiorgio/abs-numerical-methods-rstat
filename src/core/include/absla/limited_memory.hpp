// limited_memory.hpp - the ABS class WITHOUT storing the n x n Abaffian.
//
// THE IDEA (representation "R3" of docs/ROADMAP.md; CEJOR 2010 section 6)
//   With H_1 = I every update of the Abaffian is a rank-one correction:
//        H_{i+1} = H_i - s_i g_i^T ,      g_i = H_i^T w_i / (w_i^T s_i)
//   so after k steps
//        H_{k+1} = I - sum_{j<=k} s_j g_j^T .
//   We keep only the 2k vectors s_j, g_j (each of length n) and apply H and H^T on the fly:
//        H q   = q - sum_j s_j (g_j . q)            cost O(n k)
//        H^T q = q - sum_j g_j (s_j . q)            cost O(n k)
//   Memory: 2 n k numbers instead of n^2.  For m << n (few equations, many unknowns: constrained
//   optimisation, KKT systems with many variables, underdetermined data fitting) this is the only
//   way to run ABS on very large n: n = 10^6 unknowns and 100 equations need 1.6 GB as a dense H,
//   but 1.6 MB here.
//
//   The step itself does not need the residual vector A x - b either: the violation of the scaled
//   equation is  tau = v^T (A x - b) = (A^T v)^T x - v^T b = u^T x - v^T b,  O(n + m).  The full
//   residual is computed only if the parameters read it (Parameters::uses_residual).
//
// WHAT IS PROVIDED
//   * solve_limited_memory(A, b, prm, opt, x0, max_steps)  - same interface and SAME ITERATES as
//     solve_generic (any subclass with H_1 = I), reprojection supported.
//   * LowRankAbaffian - the stored H, to apply H / H^T later (general solution x + H^T q).
//   * StreamingHuang - equations arriving one at a time, minimum-norm solution kept up to date,
//     ONE vector per equation (for Huang the update is a symmetric projection, H = I - Q Q^T).
#pragma once
#include "core.hpp"
#include "level2.hpp"

namespace absla {

// The Abaffian kept as  H = I - sum_j s_j g_j^T.
struct LowRankAbaffian {
    std::size_t n = 0;
    std::vector<Vector> S, G;

    explicit LowRankAbaffian(std::size_t n_ = 0) : n(n_) {}
    // y = H q.  The corrections are applied one after the other to the UPDATED vector (see the
    // note after this struct for why this equals the plain sum and is more accurate).
    Vector apply(const Vector& q) const {
        Vector y = q;
        for (std::size_t j = 0; j < S.size(); ++j) {
            const double c = dot(G[j], y);
            if (c != 0.0)
                for (std::size_t k = 0; k < n; ++k) y[k] -= c * S[j][k];
        }
        return y;
    }
    // y = H^T q, same idea but in REVERSE order (newest correction first).
    Vector apply_transpose(const Vector& q) const {
        Vector y = q;
        for (std::size_t j = S.size(); j-- > 0;) {
            const double c = dot(S[j], y);
            if (c != 0.0)
                for (std::size_t k = 0; k < n; ++k) y[k] -= c * G[j][k];
        }
        return y;
    }
    // The same, and  removed = sum_j weight_j c_j^2  over the coefficients c_j found: see abs_krylov in krylov.hpp.
    Vector apply_transpose(const Vector& q, const std::vector<double>& weight, double& removed) const {
        Vector y = q;
        removed = 0.0;
        for (std::size_t j = S.size(); j-- > 0;) {
            const double c = dot(S[j], y);
            removed += weight[j] * c * c;
            if (c != 0.0)
                for (std::size_t k = 0; k < n; ++k) y[k] -= c * G[j][k];
        }
        return y;
    }
    // Numbers stored (to compare with n * n for the dense form).
    std::size_t memory_doubles() const { return 2 * n * S.size(); }
    // The general solution of A x = b is  x + H^T q  for any q.
    Vector with_null_component(const Vector& x, const Vector& q) const {
        Vector y = apply_transpose(q);
        for (std::size_t k = 0; k < n; ++k) y[k] += x[k];
        return y;
    }
};
// NOTE on the order of the sums.
//   Mathematically  H q = q - sum_j s_j (g_j . q)  uses the ORIGINAL q in every term.  ABS theory
//   (H_1 = I) gives  s_l in span{u_1..u_l}  and  H_j u_l = 0 for l < j,  hence
//        g_j . s_l = 0      for every l < j.
//   Therefore, in `apply`, the vector seen by g_j after the earlier corrections,
//   q - sum_{l<j} s_l c_l, has the same product with g_j as q itself: the sequential form equals
//   the plain sum in exact arithmetic, and in floating point it behaves like MODIFIED Gram-Schmidt
//   (better than the "classical" plain sum).  For H^T q = q - sum_j g_j (s_j . q) the same
//   relation g_j . s_l = 0 (l < j) makes the REVERSE order exact, which is why apply_transpose
//   runs from the newest correction to the oldest.

// ---------------------------------------------------------------------------------------------
// solve_limited_memory: solve_generic with H stored as a LowRankAbaffian.
// ---------------------------------------------------------------------------------------------
struct LimitedMemoryResult {
    Vector x;
    std::size_t rank = 0;
    std::vector<std::size_t> dependent_steps;
    bool compatible = true;
    std::size_t failed_step = 0;
    bool breakdown = false;
    std::string message;
    std::size_t reprojected = 0;      // products repeated by the adaptive rule (Options::reproject_kappa)
    LowRankAbaffian H;                // the final Abaffian, 2 n rank numbers
};

inline LimitedMemoryResult solve_limited_memory(const Matrix& A, const Vector& b, const Parameters& prm,
                                                Options opt = {}, Vector x0 = {}, std::size_t max_steps = 0) {
    const std::size_t m = A.rows, n = A.cols;
    opt.dep_tol = resolve_tol(opt.dep_tol, m, n);
    if (b.size() != m) throw std::invalid_argument("absla::solve_limited_memory: size of b != rows of A");
    if (!prm.z) throw std::invalid_argument("absla::solve_limited_memory: parameter z is required");
    if (prm.H1.rows != 0) throw std::invalid_argument("absla::solve_limited_memory: needs H_1 = I");
    detail::check_kappa(opt.reproject_kappa);
    const bool adaptive = opt.reproject_kappa > 0.0;
    if (adaptive) opt.reprojections = 0;
    if (prm.on_start) prm.on_start();

    LimitedMemoryResult res;
    res.H = LowRankAbaffian(n);
    res.x = x0.empty() ? Vector(n, 0.0) : std::move(x0);
    const std::size_t steps = max_steps ? max_steps : m;
    double largest_x = norm(res.x);              // see equation_holds
    const Matrix noH;                 // the parameters never read State::H in this engine
    const Vector none;
    Vector r, v, u, s, p, z, w;

    const auto square = [](const Vector& y) { return dot(y, y); };
    auto Hmul = [&](const Vector& q) {
        Vector y = res.H.apply(q);
        for (int t = 0; t < opt.reprojections; ++t) y = res.H.apply(y);
        if (adaptive) {
            const auto again = [&](const Vector& in) { return res.H.apply(in); };
            res.reprojected += detail::twice_is_enough(opt.reproject_kappa, dot(q, q), y, again, square, true);
        }
        return y;
    };
    auto HTmul = [&](const Vector& q, const std::function<double(const Vector&)>& mu, bool zero) {   // as in solve_generic
        Vector y = res.H.apply_transpose(q);
        for (int t = 0; t < opt.reprojections; ++t) y = res.H.apply_transpose(y);
        if (adaptive) {
            const auto again = [&](const Vector& in) { return res.H.apply_transpose(in); };
            res.reprojected += detail::twice_is_enough(opt.reproject_kappa, mu(q), y, again, mu, zero);
        }
        return y;
    };

    for (std::size_t step = 0; step < m && res.rank < steps; ++step) {
        if (prm.uses_residual) {      // only if a parameter needs it: O(m n)
            r.assign(m, 0.0);
            for (std::size_t k = 0; k < m; ++k) r[k] = dot(A.row(k), res.x.data(), n) - b[k];
        }
        s.clear(); p.clear();
        if (prm.v_depends_on_p) {
            z = prm.z(State{step, res.rank, A, b, noH, res.x, prm.uses_residual ? r : none, none, none});
            const auto energy = [&](const Vector& y) {      // v(q)^T A q, as in solve_generic
                const Vector vy = prm.v(State{step, res.rank, A, b, noH, res.x, prm.uses_residual ? r : none, none, y});
                return std::fabs(dot(vy, matvec(A, y)));
            };
            p = HTmul(z, energy, true);
            v = prm.v(State{step, res.rank, A, b, noH, res.x, prm.uses_residual ? r : none, none, p});
        } else {
            v = prm.v ? prm.v(State{step, res.rank, A, b, noH, res.x, prm.uses_residual ? r : none, none, none}) : unit(m, step);
        }
        u = matTvec(A, v);                            // u = A^T v (one row of A when v = e_i)
        s = Hmul(u);
        const double tau = dot(u, res.x) - dot(v, b); // v^T (A x - b) without forming A x - b
        const double nu = norm(u), ns = norm(s);
        if (res.rank == n || ns <= opt.dep_tol * std::max(nu, 1e-300)) {
            if (detail::equation_holds(tau, detail::rhs_size(v, b), nu, norm(res.x), opt.res_tol, largest_x)) { res.dependent_steps.push_back(step); continue; }
            res.compatible = false; res.failed_step = step; res.message = "incompatible system"; break;
        }
        if (!prm.v_depends_on_p) {
            z = prm.z(State{step, res.rank, A, b, noH, res.x, prm.uses_residual ? r : none, s, none});
            p = HTmul(z, square, false);
        }
        const double up = dot(u, p);
        if (!detail::usable_denominator(up, nu * norm(p))) {
            res.breakdown = true; res.failed_step = step;
            res.message = "condition v_i^T A p_i != 0 violated (bad choice of z_i)"; break;
        }
        const double alpha = tau / up;
        for (std::size_t c = 0; c < n; ++c) res.x[c] -= alpha * p[c];
        largest_x = std::max(largest_x, norm(res.x));
        w = prm.w ? prm.w(State{step, res.rank, A, b, noH, res.x, prm.uses_residual ? r : none, s, p}) : z;
        Vector g = w == z ? p : HTmul(w, square, false);                          // g = H^T w / (w^T s)
        const double ws = dot(w, s);
        if (!detail::usable_denominator(ws, norm(w) * ns)) {
            res.breakdown = true; res.failed_step = step;
            res.message = "condition w_i^T H_i A^T v_i != 0 violated (bad choice of w_i)"; break;
        }
        for (double& t : g) t /= ws;
        res.H.S.push_back(s);
        res.H.G.push_back(std::move(g));
        ++res.rank;
    }
    return res;
}

// ---------------------------------------------------------------------------------------------
// StreamingHuang: equations a^T x = beta arrive one at a time; after each one x is the solution
// of MINIMUM NORM of all equations received so far.  Huang's Abaffian (H_1 = I) is the orthogonal
// projector onto the complement of the rows seen so far, H = I - sum_j q_j q_j^T with orthonormal
// q_j, so ONE vector per independent equation is enough (n k numbers).  The projection is done
// twice ("twice is enough", the reprojection of Broyden 1985) for full accuracy.
// ---------------------------------------------------------------------------------------------
class StreamingHuang {
public:
    enum class Status { Added, Redundant, Incompatible };
    explicit StreamingHuang(std::size_t n, double dep_tol = 1e-10, double res_tol = 1e-8)
        : n_(n), dep_tol_(resolve_tol(dep_tol, n, n)), res_tol_(res_tol), x_(n, 0.0), Q_(0, n) {}

    Status add_equation(const double* a, double beta) {
        Vector s(a, a + n_);
        const double na = norm(s);
        Vector c(Q_.rows);
        for (int pass = 0; pass < 2; ++pass) {          // s = H a, twice for accuracy
            std::fill(c.begin(), c.end(), 0.0);
            detail::add_product(1.0, Q_.data.data(), Q_.rows, n_, n_, s.data(), c.data());
            detail::add_product_T(-1.0, Q_.data.data(), Q_.rows, n_, n_, c.data(), s.data());
        }
        const double ns = norm(s);
        const double viol = dot(a, x_.data(), n_) - beta;
        // With n equations H = 0, and what is left of s is only rounding noise, whatever dep_tol is.
        if (Q_.rows == n_ || ns <= dep_tol_ * std::max(na, 1e-300)) {
            return detail::equation_holds(viol, beta, na, norm(x_), res_tol_) ? Status::Redundant : Status::Incompatible;
        }
        for (double& t : s) t /= ns;                    // q = H a / ||H a||
        const double aq = dot(a, s.data(), n_);         // a^T q = ||H a||  (up to rounding)
        for (std::size_t k = 0; k < n_; ++k) x_[k] -= (viol / aq) * s[k];
        Q_.data.insert(Q_.data.end(), s.begin(), s.end());
        ++Q_.rows;
        return Status::Added;
    }
    Status add_equation(const Vector& a, double beta) { return add_equation(a.data(), beta); }

    const Vector& x() const { return x_; }
    std::size_t rank() const { return Q_.rows; }
    std::size_t memory_doubles() const { return n_ * Q_.rows; }
    // Orthonormal basis of the row space seen so far (one vector per row); I - Q^T Q projects onto Null(A).
    const Matrix& row_space_basis() const { return Q_; }

private:
    std::size_t n_;
    double dep_tol_, res_tol_;
    Vector x_;
    Matrix Q_;               // grows by one row for each independent equation
};

}  // namespace absla
