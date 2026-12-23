// implicit_lx.hpp - the IMPLICIT LU and IMPLICIT LX algorithms in COMPACT form.
//
// BACKGROUND
//   "Implicit LU" is the ABS version of Gaussian elimination: parameters  v_i = e_i,
//   z_i = w_i = e_k  (the k-th unit vector, k = the "pivot column" of step i).
//   "Implicit LX" (Xia) is the same with the pivot k chosen as the column where |H_i a_i| is
//   LARGEST among the columns not used yet.  It needs no condition on A, makes pivoting automatic
//   and, according to the literature, is more accurate than the classic LU factorisation.
//
// WHY A COMPACT FORM?
//   With z_i = w_i = e_k the n x n Abaffian H_i has a very special shape (CEJOR 2010, JCAM 2000):
//     * for every UNUSED column j, column j of H is the unit vector e_j;
//     * for every USED pivot column j, column j of H is zero on all used positions: it is
//       non-zero only on the unused positions.
//   So H is described by an (n-i) x i block "C" (the other entries are known).  We store only
//   that block and update only it: at step i the work is about 2 i (n-i) multiplications, in total
//   n^3/3 for a square system, exactly the cost of Gaussian elimination, but WITHOUT needing the
//   pivoting search of classic LU and with a quarter of the storage.
//
//   Notation used in the code (all 0-based):
//     free   = list of column indices not used as pivots yet (H's unit columns)
//     piv[t] = pivot column chosen at executed step t
//     C(r,t) = entry of H at (row r, column piv[t]) for r in `free`  (the compact block)
//
//   One step, for equation a^T x = b_i:
//     s_r = a_r + sum_t a_{piv[t]} C(r,t)      for r in free      (s = H a; it is zero off `free`)
//     pick the pivot column k in `free`        (k = first free column for LU, argmax|s_r| for LX)
//     search direction  p:  p_k = 1,  p_{piv[t]} = C(k,t)  (= row k of H), zero elsewhere
//     step length   alpha = (a^T x - b_i) / s_k          (because a^T p = s_k)
//     x <- x - alpha p                                    (only the used columns and k change)
//     C(r,t) <- C(r,t) - s_r C(k,t) / s_k   and   new column C(r,end) = - s_r / s_k   (r in free\{k})
//     remove k from `free`, append to `piv`.
//
// BONUS OUTPUTS (optional)
//   * the search-direction matrix P and the lower-triangular L = A_rows P  (an IMPLICIT FACTORISATION
//     of A, from which A^{-1} = P L^{-1} when A is square and nonsingular);
//   * an orthonormal-free BASIS OF THE NULL SPACE of A (columns of Z): A Z = 0, and every solution
//     is x + Z q.
#pragma once
#include "core.hpp"

namespace absla {

enum class Pivoting {
    None,    // implicit LU: pivots in natural order (breaks down on a zero pivot)
    Column   // implicit LX: pivot = column of largest |s_k| among the unused ones
};

struct ImplicitOptions {
    Pivoting pivoting = Pivoting::Column;
    double dep_tol = 1e-10;   // dependency test, same meaning as Options::dep_tol; absla::auto_tol = adaptive
    double res_tol = 1e-8;    // compatibility test, same meaning as Options::res_tol
    bool factors = false;     // also build P and L  (costs n x rank storage, rank^2 n flops)
    bool null_space = false;  // also build a basis Z of Null(A)
};

struct ImplicitResult {
    Vector x;                                  // solution (a "basic" solution when A is underdetermined)
    std::size_t rank = 0;                      // number of independent equations
    std::vector<std::size_t> rows;             // original indices of the executed equations
    std::vector<std::size_t> dependent_rows;   // redundant (and compatible) equations, skipped
    bool compatible = true;                    // false if the system has no solution
    std::size_t failed_row = 0;                // where we stopped if !compatible or breakdown
    bool breakdown = false;                    // zero pivot in Pivoting::None
    std::string message;
    std::vector<std::size_t> pivots;           // pivot column chosen at each executed step
    Matrix P;   // n x rank, column t = search direction p_t        (only if options.factors)
    Matrix L;   // rank x rank lower triangular, L(t,u) = a_{rows[t]}^T p_u   (only if options.factors)
    Matrix Z;   // n x (n-rank), columns span Null(A): A Z = 0       (only if options.null_space)

    // A^{-1} = P L^{-1}, valid when A is square, nonsingular and options.factors was set.
    Matrix inverse() const {
        const std::size_t n = P.rows, r = rank;
        if (P.cols == 0 || r != n) throw std::logic_error("ImplicitResult::inverse: needs a full-rank square system with factors");
        Matrix X(n, r);  // X = P L^{-1}, solved column by column from the last one (L lower triangular)
        for (std::size_t u = r; u-- > 0;) {
            for (std::size_t i = 0; i < n; ++i) {
                double v = P(i, u);
                for (std::size_t w = u + 1; w < r; ++w) v -= X(i, w) * L(w, u);
                X(i, u) = v / L(u, u);
            }
        }
        return X;
    }
};

// Solve A x = b with the compact implicit LU (Pivoting::None) or LX (Pivoting::Column) algorithm.
inline ImplicitResult solve_implicit(const Matrix& A, const Vector& b, ImplicitOptions opt = {},
                                     Vector x0 = {}) {
    const std::size_t m = A.rows, n = A.cols;
    if (b.size() != m) throw std::invalid_argument("absla::solve_implicit: size of b != rows of A");
    ImplicitResult res;
    opt.dep_tol = resolve_tol(opt.dep_tol, m, n);   // negative (auto_tol) -> adaptive value
    res.x = x0.empty() ? Vector(n, 0.0) : std::move(x0);
    if (res.x.size() != n) throw std::invalid_argument("absla::solve_implicit: size of x0 != cols of A");

    double largest_x = norm(res.x);                // see equation_holds
    const std::size_t cap = std::min(m, n);        // at most min(m,n) independent equations
    Matrix C(n, cap);                              // the compact block (row r, step t)
    std::vector<std::size_t> free_cols(n);         // unused columns, kept in increasing order
    for (std::size_t j = 0; j < n; ++j) free_cols[j] = j;
    std::vector<std::size_t>& piv = res.pivots;
    Vector s(n, 0.0);                              // s = H a, meaningful on free_cols only
    Vector pk(cap);                                // row k of C (search direction on used columns)
    if (opt.factors) res.P = Matrix(n, cap);

    for (std::size_t i = 0; i < m; ++i) {
        const double* a = A.row(i);
        const std::size_t T = piv.size();          // steps executed so far
        const double na = norm(a, n);

        // s = H a, only on the unused columns (it is zero on the used ones).
        for (std::size_t r : free_cols) {
            double val = a[r];
            const double* Cr = C.row(r);
            for (std::size_t t = 0; t < T; ++t) val += a[piv[t]] * Cr[t];
            s[r] = val;
        }
        const double ri = dot(a, res.x.data(), n) - b[i];   // violation of equation i

        // Dependent equation (s = 0)?  Redundant if satisfied, otherwise the system is incompatible.
        // Without free columns it is always so: the comparison alone would be false if ||a|| is NaN or infinite.
        if (free_cols.empty() || norm_at(s, free_cols) <= opt.dep_tol * std::max(na, 1e-300)) {
            if (detail::equation_holds(ri, b[i], na, norm(res.x), opt.res_tol, largest_x)) {
                res.dependent_rows.push_back(i);
                continue;
            }
            res.compatible = false;
            res.failed_row = i;
            res.message = "incompatible system";
            break;
        }

        // Choose the pivot column k among the unused ones.
        std::size_t kpos = 0;                       // position of k inside free_cols
        if (opt.pivoting == Pivoting::Column) {
            double best = -1.0;
            for (std::size_t q = 0; q < free_cols.size(); ++q)
                if (std::fabs(s[free_cols[q]]) > best) best = std::fabs(s[free_cols[q]]), kpos = q;
        }                                           // Pivoting::None keeps kpos = 0 (first free column)
        const std::size_t k = free_cols[kpos];
        const double sk = s[k];
        // Without pivoting s_k can vanish although s does not.  With pivoting s_k is the largest entry of s: it may
        // be below dep_tol ||a|| when ||s|| is just above it, but it is a valid pivot.
        if (opt.pivoting == Pivoting::None && std::fabs(sk) <= opt.dep_tol * na) {
            res.breakdown = true;
            res.failed_row = i;
            res.message = "zero pivot in implicit LU: use Pivoting::Column (implicit LX)";
            break;
        }

        // Search direction p: p_k = 1 and p_{piv[t]} = C(k,t).  Move x so that equation i holds.
        const double alpha = ri / sk;               // a^T p = s_k
        for (std::size_t t = 0; t < T; ++t) pk[t] = C(k, t);
        res.x[k] -= alpha;
        for (std::size_t t = 0; t < T; ++t) res.x[piv[t]] -= alpha * pk[t];
        largest_x = std::max(largest_x, norm(res.x));
        if (opt.factors) {
            const std::size_t col = res.rows.size();
            res.P(k, col) = 1.0;
            for (std::size_t t = 0; t < T; ++t) res.P(piv[t], col) = pk[t];
        }

        // Update the compact Abaffian (see the header comment for the formulas).
        for (std::size_t r : free_cols) {
            if (r == k) continue;
            const double f = s[r] / sk;
            double* Cr = C.row(r);
            for (std::size_t t = 0; t < T; ++t) Cr[t] -= f * pk[t];
            Cr[T] = -f;                              // the new column of the compact block
        }
        free_cols.erase(free_cols.begin() + static_cast<std::ptrdiff_t>(kpos));
        piv.push_back(k);
        res.rows.push_back(i);
        ++res.rank;
    }

    if (opt.factors) {
        // L(t,u) = a_{rows[t]}^T p_u  (zero for u > t by theory: the factorisation is triangular).
        res.L = Matrix(res.rank, res.rank);
        for (std::size_t t = 0; t < res.rank; ++t) {
            const double* a = A.row(res.rows[t]);
            for (std::size_t u = 0; u <= t; ++u) {
                double acc = 0.0;
                for (std::size_t j = 0; j < n; ++j) acc += a[j] * res.P(j, u);
                res.L(t, u) = acc;
            }
        }
        // keep only the columns actually used
        Matrix Pc(n, res.rank);
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t u = 0; u < res.rank; ++u) Pc(j, u) = res.P(j, u);
        res.P = std::move(Pc);
    }
    if (opt.null_space) {
        // Null space basis: for each unused column r:  z_r = e_r + sum_t C(r,t) e_{piv[t]}.
        res.Z = Matrix(n, free_cols.size());
        for (std::size_t q = 0; q < free_cols.size(); ++q) {
            const std::size_t r = free_cols[q];
            res.Z(r, q) = 1.0;
            for (std::size_t t = 0; t < piv.size(); ++t) res.Z(piv[t], q) = C(r, t);
        }
    }
    return res;
}

// Convenience: implicit LX (the recommended general-purpose choice).
inline ImplicitResult solve_lx(const Matrix& A, const Vector& b) {
    return solve_implicit(A, b, ImplicitOptions{});
}

}  // namespace absla
