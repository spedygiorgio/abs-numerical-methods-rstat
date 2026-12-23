// normal_equations.hpp - NORMAL EQUATIONS OF THE SECOND KIND,  A A^T x = b,  without forming A A^T.
//
// THE PROBLEM
//   A is m x n (usually m <= n), b has m entries, and we want x (m entries) with
//                                 A A^T x = b .
//   These systems are the heart of interior point methods for linear programming: there
//   A = B D^{-1} with B fixed (the constraints of the LP) and D diagonal, changing at every
//   iteration, with some entries that tend to 0 and others that tend to infinity.
//
// WHY NOT JUST BUILD M = A A^T ?
//   cond(A A^T) = cond(A)^2.  With cond(A) = 1e8 the product already has condition number 1e16:
//   small singular values of A are lost in the rounding errors of the product, before any solver
//   starts, and Cholesky may break down.
//
// THE ABS WAY  (Spedicato & Bonomi 2007, key SBD-IPM in papers/LITERATURE.md)
//   Introduce y = A^T x.  Then the problem splits into two systems that only contain A:
//        stage 1:   A y   = b     m equations, n unknowns (underdetermined)
//        stage 2:   A^T x = y     n equations, m unknowns (overdetermined, but consistent)
//   y = A^T x means that y is a combination of the rows of A, and the ONLY solution of A y = b with
//   that property is the one of minimum Euclidean norm.  Huang's method started from zero computes
//   exactly that solution.  Stage 2 can then use any ABS method; redundant equations are skipped.
//
// WHAT WE ADD: STAGE 2 ALMOST FOR FREE  (SecondStage::ReuseFactors, the default)
//   Huang's method on the rows of A builds orthonormal directions q_1, ..., q_r (r = rank) and,
//   as a by-product, the coefficients that express every row in terms of them:
//                                 A = L Q^T ,      L is m x r, "lower triangular".
//   Stage 1 is then  L t = b, y = Q t,  and stage 2 (A^T x = y, i.e. Q L^T x = Q t) becomes
//                                 L^T x = t ,
//   a triangular system: O(m^2) operations instead of a second run of Huang, O(m^2 n).
//
//   Readers who know classical linear algebra will recognise the LQ factorisation: x is also the
//   vector of Lagrange multipliers of  min ||y|| subject to A y = b.  So with this second stage the
//   ABS method is a (re-orthogonalised) Gram-Schmidt LQ solver.
//
// WHAT TO EXPECT ABOUT ACCURACY
//   While cond(A A^T) < 1e16 Cholesky on A A^T is just as accurate and 2-3 times faster.  Beyond that it
//   breaks down, and the ABS method does not: this is its real advantage.
//   The ERROR in x is governed by cond(A)^2 for every method: merely rounding b to double precision
//   changes the exact x by that much.  When cond(A) approaches 1e12 x becomes huge and the residual
//   suffers too; then use a looser dep_tol (for instance 1e-6), which drops the nearly redundant rows and
//   returns a solution of moderate size.
//   Measurements: examples/benchmark_normal_equations.cpp and docs/NORMAL_EQUATIONS.md.
#pragma once
#include "least_squares.hpp"

namespace absla {

// ---------------------------------------------------------------------------------------------
// HuangFactors: the result of running Huang's method on the rows of A, stored as  A = L Q^T.
//
// Row i of A is processed at step i:  s = H a_i = a_i - sum_j (q_j . a_i) q_j  is the part of the row
// that is not a combination of the previous ones (H is the Abaffian, here the orthogonal projector
// I - Q Q^T, which is never formed).
//   * s is not negligible: the row is independent, q = s / ||s|| is a new direction;
//   * s is negligible:     the row is redundant; only its coefficients are stored.
// The projection is done twice ("reprojection", Broyden 1985): that is the MODIFIED Huang method, which
// keeps the q_j orthogonal to machine precision even when A is very ill conditioned.
// ---------------------------------------------------------------------------------------------
struct HuangFactors {
    std::size_t m = 0, n = 0;
    std::vector<Vector> Q;            // the r orthonormal directions, each with n entries
    std::vector<Vector> L;            // L[i] = coefficients of row i: a_i = sum_j L[i][j] q_j
                                      // (L[i] is as long as the number of directions known at step i)
    std::vector<std::size_t> rows;    // rows[t] = index of the independent row that created q_t
    std::vector<double> row_norm;     // ||a_i||, used to scale the compatibility test

    std::size_t rank() const { return Q.size(); }
};

// Factorise A.  A row is dependent when ||H a_i|| <= dep_tol ||a_i|| (auto_tol: see matrix.hpp).
// Cost: about 4 m r n operations (2 m r n for each of the two projections).
inline HuangFactors huang_factor(const Matrix& A, double dep_tol = auto_tol) {
    HuangFactors F;
    F.m = A.rows;
    F.n = A.cols;
    dep_tol = resolve_tol(dep_tol, F.m, F.n);
    for (std::size_t i = 0; i < F.m; ++i) {
        Vector s(A.row(i), A.row(i) + F.n);
        const double na = norm(s);
        Vector c(F.rank(), 0.0);                       // coefficients of a_i along the known q_j
        for (int pass = 0; pass < 2; ++pass)
            for (std::size_t j = 0; j < F.rank(); ++j) {
                const double h = dot(F.Q[j], s);
                c[j] += h;
                for (std::size_t k = 0; k < F.n; ++k) s[k] -= h * F.Q[j][k];
            }
        const double ns = norm(s);
        // rank == n: the q_j already span the whole space, what is left can only be rounding noise.
        if (F.rank() < F.n && ns > dep_tol * na) {
            for (double& v : s) v /= ns;
            c.push_back(ns);                           // the "diagonal" entry of L
            F.rows.push_back(i);
            F.Q.push_back(std::move(s));
        }
        F.L.push_back(std::move(c));
        F.row_norm.push_back(na);
    }
    return F;
}

// ---------------------------------------------------------------------------------------------
// Options and result
// ---------------------------------------------------------------------------------------------
enum class SecondStage {
    ReuseFactors,   // L^T x = t, reusing the factors of stage 1: O(m^2)       (default)
    Huang           // the procedure as printed in the paper: modified Huang on A^T x = y
};

struct NormalEquationsOptions {
    double dep_tol = auto_tol;  // redundant-row test (relative).  The paper also uses a value at the
                                // level of machine precision.  Looser = more regularisation.
    double res_tol = 1e-8;      // a redundant row must be satisfied to this relative accuracy
    SecondStage second_stage = SecondStage::ReuseFactors;
};

struct NormalEquationsResult {
    Vector x;                                 // solution of A A^T x = b (minimum norm if rank < m)
    Vector y;                                 // y = A^T x, the minimum-norm solution of A y = b
    std::size_t rank = 0;                     // numerical rank of A
    std::vector<std::size_t> dependent_rows;  // rows of A that depend on the previous ones
    bool compatible = true;                   // false: b is not in the range of A, no solution exists
};

namespace detail {

// Stage 1.  Solve L t = b by forward substitution on the independent rows, so that y = Q t is the
// minimum-norm solution of A y = b.  (This is Huang's update of x written in the basis q_j: t_j is
// the step along q_j.)  Redundant rows are only checked: `compatible` becomes false if one is violated.
inline Vector huang_steps(const HuangFactors& F, const Vector& b, double res_tol, bool& compatible) {
    Vector t(F.rank(), 0.0);
    for (std::size_t k = 0; k < F.rank(); ++k) {
        const Vector& l = F.L[F.rows[k]];              // k+1 entries, the last one is the pivot
        t[k] = (b[F.rows[k]] - dot(l.data(), t.data(), k)) / l[k];
    }
    compatible = true;
    const double nt = norm(t);                         // = ||y||
    std::size_t next = 0;
    for (std::size_t i = 0; i < F.m; ++i) {
        if (next < F.rows.size() && F.rows[next] == i) { ++next; continue; }   // independent row
        const double viol = dot(F.L[i].data(), t.data(), F.L[i].size()) - b[i];
        if (std::fabs(viol) > res_tol * std::max(std::fabs(b[i]) + F.row_norm[i] * nt, 1e-300))
            compatible = false;
    }
    return t;
}

// The combination  Q t = sum_j t_j q_j.
inline Vector combine(const std::vector<Vector>& Q, const Vector& t, std::size_t n) {
    Vector y(n, 0.0);
    for (std::size_t j = 0; j < Q.size(); ++j)
        for (std::size_t k = 0; k < n; ++k) y[k] += t[j] * Q[j][k];
    return y;
}

// Stage 2 with the factors of stage 1:  L^T x = t  (r equations, m unknowns).
inline Vector solve_transposed_factor(const HuangFactors& F, const Vector& t) {
    const std::size_t r = F.rank();
    if (r == F.m) {                                    // full rank: L is square, back substitution
        Vector x = t;
        for (std::size_t i = r; i-- > 0;) {
            x[i] /= F.L[i][i];
            for (std::size_t j = 0; j < i; ++j) x[j] -= F.L[i][j] * x[i];
        }
        return x;
    }
    // Rank deficient: infinitely many x, Huang picks the one of minimum norm.
    Matrix Lt(r, F.m, 0.0);
    for (std::size_t i = 0; i < F.m; ++i)
        for (std::size_t j = 0; j < F.L[i].size(); ++j) Lt(j, i) = F.L[i][j];
    return huang_min_norm(Lt, t, auto_tol).x;
}

// Stage 1, common to the solvers below: fills y, rank, redundant rows and compatibility; returns t.
inline Vector first_stage(const HuangFactors& F, const Vector& b, double res_tol, NormalEquationsResult& res) {
    Vector t = huang_steps(F, b, res_tol, res.compatible);
    res.rank = F.rank();
    res.y = combine(F.Q, t, F.n);
    std::size_t next = 0;
    for (std::size_t i = 0; i < F.m; ++i)
        if (next < F.rows.size() && F.rows[next] == i) ++next;
        else res.dependent_rows.push_back(i);
    return t;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------
// Solve  A A^T x = b.
//
// Any shape and any rank of A.  If the system is incompatible (possible only when rank < m) then
// `compatible` is false and x solves the equations of the independent rows only.
// ---------------------------------------------------------------------------------------------
inline NormalEquationsResult solve_normal_second_kind(const Matrix& A, const Vector& b,
                                                      const NormalEquationsOptions& opt = {}) {
    if (b.size() != A.rows)
        throw std::invalid_argument("solve_normal_second_kind: size of b != rows of A");
    NormalEquationsResult res;
    const HuangFactors F = huang_factor(A, opt.dep_tol);
    const Vector t = detail::first_stage(F, b, opt.res_tol, res);

    if (opt.second_stage == SecondStage::ReuseFactors) {
        res.x = detail::solve_transposed_factor(F, t);
    } else {
        // The paper's stage 2: the same method, applied to A^T x = y.  Its n - r redundant equations
        // are recognised and skipped.
        const HuangFactors G = huang_factor(transpose(A), opt.dep_tol);
        bool ignored = true;                           // consistent by construction, up to rounding
        res.x = detail::combine(G.Q, detail::huang_steps(G, res.y, opt.res_tol, ignored), A.rows);
    }
    return res;
}

// ---------------------------------------------------------------------------------------------
// ScaledNormalEquations: a SEQUENCE of systems with the interior-point structure
//
//        B S^2 B^T x = b ,      A = B S ,   S = diag(s) ,   s_j > 0  (S = D^{-1} in the paper)
//
// where B stays the same and s (and b) change.  The paper observes that stage 2, S B^T x = y, can be
// written B^T x = S^{-1} y, whose matrix does not change: the search vectors and the choice of the r
// independent equations can be computed ONCE.  Each later stage 2 costs only O(m^2).
// This is solve_fixed_basis().
//
// solve() reuses the factors of stage 1 instead.  Its stage 2 also costs O(m^2), it needs no second
// factorisation at all, and in examples/benchmark_normal_equations.cpp (table 4) its residual is about ten times
// smaller.  So solve() is the recommended one; the other is kept to reproduce the paper.
// ---------------------------------------------------------------------------------------------
class ScaledNormalEquations {
public:
    explicit ScaledNormalEquations(Matrix B, NormalEquationsOptions opt = {})
        : B_(std::move(B)), opt_(opt) {}

    // Recommended: stage 1 on B S, then stage 2 with the factors of stage 1.
    NormalEquationsResult solve(const Vector& s, const Vector& b) const {
        NormalEquationsResult res;
        const HuangFactors F = factor_scaled(s, b);
        const Vector t = detail::first_stage(F, b, opt_.res_tol, res);
        res.x = detail::solve_transposed_factor(F, t);
        return res;
    }

    // The paper's variant: stage 2 on  B^T x = S^{-1} y  with a basis computed once (at the first call).
    NormalEquationsResult solve_fixed_basis(const Vector& s, const Vector& b) {
        NormalEquationsResult res;
        const HuangFactors F = factor_scaled(s, b);
        detail::first_stage(F, b, opt_.res_tol, res);
        if (!have_basis_) {
            basis_ = huang_factor(transpose(B_), opt_.dep_tol);
            have_basis_ = true;
        }
        Vector g(B_.cols);
        for (std::size_t j = 0; j < g.size(); ++j) g[j] = res.y[j] / s[j];       // S^{-1} y
        bool ignored = true;
        res.x = detail::combine(basis_.Q, detail::huang_steps(basis_, g, opt_.res_tol, ignored), B_.rows);
        return res;
    }

private:
    // Stage 1 must be redone for every s, because s rescales the columns: factorise A = B S.
    HuangFactors factor_scaled(const Vector& s, const Vector& b) const {
        if (s.size() != B_.cols || b.size() != B_.rows)
            throw std::invalid_argument("ScaledNormalEquations: wrong size of s or b");
        for (double v : s)
            if (!(v > 0)) throw std::invalid_argument("ScaledNormalEquations: s must be positive");
        Matrix A = B_;
        for (std::size_t i = 0; i < A.rows; ++i)
            for (std::size_t j = 0; j < A.cols; ++j) A(i, j) *= s[j];
        return huang_factor(A, opt_.dep_tol);
    }

    Matrix B_;
    NormalEquationsOptions opt_;
    HuangFactors basis_;            // Huang factors of B^T (only for solve_fixed_basis)
    bool have_basis_ = false;
};

}  // namespace absla
