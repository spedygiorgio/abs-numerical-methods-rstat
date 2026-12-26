// iterative_refinement.hpp - solutions accurate to (almost) all the digits of a double, by ITERATIVE
// REFINEMENT that reuses the vectors of an ABS method.
//
// =============================================================================================
// THE IDEA
// =============================================================================================
// A direct method returns x with a relative error of about  eps cond(A),  eps being the precision of its
// arithmetic.  Refinement corrects it:
//        r = b - A x                  computed with MORE precision than the rest
//        solve  A d = r               with the vectors already computed, O(m n) operations
//        x <- x + d
// Every step multiplies the error by about  eps_f cond(A),  eps_f being the precision of the FACTORS.  Hence
//   * it converges as long as cond(A) is smaller than 1/eps_f: about 1e7 for factors in float, 1e15 in double;
//   * the final error depends only on the precision of the residual, no longer on cond(A).
// The Bergamo package Abspack1 (Spedicato-Bodon, report DMSIA 10/2004; for least squares also Bodon, DMSIA
// 3/2002) did it in single precision with a residual in double.  This is an independent implementation for
// data in double: factors in float or in double, residual always in twice the double precision
// (detail::TwofoldSum below, no quadruple type needed).
//
//   factors    memory of the factors    converges up to cond(A) about    final error
//   float      half                     1e6 - 1e7                        1e-16
//   double     as the other methods     1e14 - 1e15                      1e-16
//
// By default the program tries with float and, if the iteration does not converge, starts again with
// double (options `factors` and `fallback`).
//
// BETWEEN THE TWO: GMRES (solve_refined, square systems; Carson and Higham 2017, 2018).  Factors M in float of an
// ill-conditioned A do not solve A d = r, but M^{-1} A is still close to the identity except in a few directions,
// one for each singular value of A below the precision of float.  GMRES on  M^{-1} A d = M^{-1} r  needs about as many
// iterations as those directions.  An iteration costs 3 n^2 operations against n^3/3 of new factors:
//   * few small singular values: about 10-20 iterations in all, much cheaper than factors in double;
//   * singular values spread evenly: hundreds of iterations, much slower.
// The program cannot know which case it is, so it tries within a small limit of iterations (gmres_iterations) and then
// goes on to double.  Carson and Higham's theory is for LU; for the implicit LX the convergence has been measured
// (docs/ITERATIVE_REFINEMENT.md).
//
// WHAT "ACCURATE" MEANS.  x is the solution for the numbers STORED in A and b.  If the data are measures with
// 6 exact digits, the 16 digits of x are not 16 digits of the truth.
//
// =============================================================================================
// HOW THE ABS VECTORS SOLVE A NEW SYSTEM
// =============================================================================================
// solve_refined(), implicit LX.  With v_i = e_i and z_i = w_i = e_k the run gives directions p_t, and pivots
//   s_t = a_t^T p_t.  For a new right-hand side the ABS steps are repeated without computing them again:
//        x <- x - p_t (a_t^T x - b_t) / s_t ,     t = 1 .. rank.
//   p_t has only t nonzeros, on the pivot columns: two triangles, n^2 operations.
//
// least_squares_refined(), implicit QR (implicit_qr.hpp, in the Gram-Schmidt form).  With V = (v_1 .. v_n)
//   orthogonal, P = (p_1 .. p_n) unit upper triangular and D = V^T V diagonal:   A P = V.
//   Refining x alone is not enough: if the residual r = b - A x of the solution is not small, its rounding
//   errors spoil x (they are multiplied by cond(A)^2).  The remedy (Bjorck 1967) is to refine x AND r, the
//   solution of the square system
//        r + A x = b                      f = b - r - A x     }  residuals
//        A^T r   = 0                      g =   - A^T r       }  of the two equations
//   The corrections solve  dr + A dx = f,  A^T dr = g.  Writing dx = P y and multiplying the second equation
//   by P^T they become   dr + V y = f,  V^T dr = P^T g,  whose solution needs no system at all:
//        y = D^{-1} (V^T f - P^T g) ,    dx = P y ,    dr = f - V y .
//   If m < n the solution of minimum norm is  x = A^T t  with  A x = b.  Again x and t must be refined together
//   (refining x alone leaves the errors of V, which take x out of the range of A^T).  With M = A^T the two
//   equations are  x + M (-t) = 0,  M^T x = b :  the same square system, with other right-hand sides and with
//   the roles of the two unknowns exchanged.  One function solves both.
// =============================================================================================
#pragma once
#include <algorithm>
#include <limits>
#include <random>
#include <string>
#include <type_traits>

#include "least_squares.hpp"

namespace absla {

enum class FactorPrecision { Single, Double };

struct RefinedOptions {
    FactorPrecision factors = FactorPrecision::Single;   // precision of the vectors of the ABS method
    bool fallback = true;      // if the iteration fails with Single, start again with Double
    // GMRES with the factors in Single, tried before Double: iterations allowed in all (square systems only).
    // 0 = never.  By default n/40, at least 16, for n >= 200 and never below, where new factors cost less than the attempt.
    std::size_t gmres_iterations = automatic;
    static constexpr std::size_t automatic = static_cast<std::size_t>(-1);
    std::size_t max_iter = 40; // corrections at most, for each precision
    double tol = 1e-15;        // stop when ||d|| <= tol ||x||
    // Dependence test.  The default is the smallest sensible one, because the purpose of refinement is to treat
    // matrices of full rank with a large cond(A).  If noise is taken for an equation, the iteration
    // does not converge and `converged` is false.
    double dep_tol = auto_tol;
    double res_tol = 1e-8;     // a dependent equation is satisfied (solve_refined only)
};

struct RefinedResult {
    Vector x;
    std::size_t rank = 0;
    bool converged = false;      // false: x is the best available, with the accuracy of an ordinary method
    bool compatible = true;      // solve_refined: false if a dependent equation is not satisfied
    std::size_t iterations = 0;  // corrections computed, all precisions together
    FactorPrecision factors = FactorPrecision::Single;   // precision that produced x
    std::size_t gmres_iterations = 0;                    // iterations of GMRES, also if they were not enough
    bool gmres = false;                                  // x was obtained with GMRES
    // Relative size of each correction (detail::relative_change), for the precision that produced x.  corrections[0] is a good ESTIMATE OF
    // THE ERROR of the solution before refinement; their ratio estimates eps_f cond(A).
    Vector corrections;
    std::vector<std::size_t> dependent_rows;             // solve_refined: equations not used
    std::string message;
};

namespace detail {

// ---------------------------------------------------------------------------------------------
// Sum of products in twice the working precision (Ogita, Rump, Oishi 2005, "Dot2").  Every sum and every
// product is split without error in its rounded value and the rounding error; the errors are added apart.
// std::fma gives the exact error of a product.  Do not compile with -ffast-math: it cancels the errors.
// ---------------------------------------------------------------------------------------------
struct TwofoldSum {
    double value = 0, error = 0;
    void add(double t) {
        const double s = value + t, u = s - value;
        error += (value - (s - u)) + (t - u);
        value = s;
    }
    void add_product(double a, double b) {
        const double p = a * b;
        error += std::fma(a, b, -p);
        add(p);
    }
    double result() const { return value + error; }
};

// ---------------------------------------------------------------------------------------------
// Least squares with columns of very different sizes.  In the scaled problem an unknown can be 1e-35 when the others are 1.
// Two things then go wrong, and both leave a wrong unknown with corrections that tend to zero, that is a false success:
//   - the large unknowns are rounded to 1e-16, and what is missing leaves a residual that no correction can remove.  Q is
//     orthogonal only up to rounding, so a small part of that residual reaches the small unknown.  Remedy: the unknowns are
//     stored in two parts (TwoParts), as in Demmel, Hida, Riedy, Li 2009, "Extra-precise iterative refinement for
//     overdetermined least squares problems";
//   - the residual itself has an error, that the correction cannot see.  Remedy: it is computed with one more level, which
//     brings that error from 1e-32 to 1e-48 of its terms, and what remains is measured (MeasuredSum), carried to each
//     unknown (HiddenError) and counted as part of the correction.  If it is too large the iteration does not converge.
// All this is used only if hidden_unknowns() is true: ordinary problems do not pay for it.
// ---------------------------------------------------------------------------------------------
inline bool hidden_unknowns(const Vector& units) {
    if (units.empty()) return false;
    const auto ends = std::minmax_element(units.begin(), units.end());
    return *ends.first < 1e-10 * *ends.second;            // closer than this, the errors above are far below 1e-16
}

// The number  high + low,  with |low| at most half a unit in the last place of high.
struct TwoParts {
    static void add(double& high, double& low, double d) {
        d += low;
        const double s = high + d, u = s - high;
        low = (high - (s - u)) + (d - u);
        high = s;
    }
};

// A TwofoldSum with one more level (about three times the working precision), that also bounds its own error.  The only
// operations that are not exact are the sums into `rest`: the bound is zero if the first two levels hold everything, for
// example with integers.
struct MeasuredSum {
    double value = 0, error = 0, rest = 0;                // rest: the rounding errors of the sums into `error`
    double size = 0;                                      // sum of the partial results of `rest`
    void add(double t) { add_error(exact_add(value, t)); }
    void add_product(double a, double b) {
        const double p = a * b;
        add_error(std::fma(a, b, -p));
        add(p);
    }
    double result() const {                               // the levels can overlap: they are summed without losing digits
        double v = value;
        const double low = exact_add(v, error);
        return v + (low + rest);
    }
    double bound() const { return std::numeric_limits<double>::epsilon() * size; }
private:
    static double exact_add(double& sum, double t) {      // adds t and returns the rounding error
        const double s = sum + t, u = s - sum, e = (sum - (s - u)) + (t - u);
        sum = s;
        return e;
    }
    void add_error(double e) {
        rest += exact_add(error, e);
        size += std::fabs(rest);
    }
};

// How large the error of each correction dx can be.  With M = Q R:
//   dx = W f - R^{-1} R^{-T} g ,   W = R^{-1} Q^T ,
// so the errors ef, eg of the two residuals give at most |W| ef + w (w . eg), with w_j = ||row j of R^{-1}|| = ||row j of W||,
// and the rounding errors of the solution itself, `unit` relative to its vectors, give at most  unit w_j (||f|| + w . |g|).
class HiddenError {
public:
    // W by rows, n x m
    HiddenError(std::size_t n, std::size_t m, Vector W, double unit) : m_(m), unit_(unit), W_(std::move(W)), w_(n) {
        for (std::size_t j = 0; j < n; ++j) w_[j] = norm(W_.data() + j * m_, m_);
    }
    Vector operator()(const Vector& f, const Vector& ef, const Vector& g, const Vector& eg) const {
        double from_g = 0, solving = norm(f);
        for (std::size_t j = 0; j < g.size(); ++j) from_g += w_[j] * eg[j], solving += w_[j] * std::fabs(g[j]);
        Vector e(w_.size());
        for (std::size_t j = 0; j < e.size(); ++j) {
            double t = 0;
            for (std::size_t i = 0; i < m_; ++i) t += std::fabs(W_[i + j * m_]) * ef[i];
            e[j] = t + w_[j] * (from_g + unit_ * solving);
        }
        return e;
    }
private:
    std::size_t m_;
    double unit_;
    Vector W_, w_;
};

// The rows of M (tall or not) as the columns of an implicit QR in the arithmetic Real, Gram-Schmidt form:
// v_t = (M^T e_t) made orthogonal to the previous ones (twice), and the same operations on e_t give p_t.
// The rows are taken in the order given, and the factorisation stops at the first dependent one.
template <class Real>
class RowQr {
public:
    std::size_t rank = 0;

    RowQr(const Matrix& M, double dep_tol) : q_(M.rows), p_(M.cols), V_(M.rows * M.cols), P_(M.rows * (M.rows + 1) / 2) {
        dep_tol = precision_tol(dep_tol, std::max(q_, p_));
        delta_.reserve(q_);
        for (std::size_t k = 0; k < q_; ++k) {
            Real* v = V_.data() + k * p_;
            Real* p = direction(k);
            for (std::size_t j = 0; j < p_; ++j) v[j] = static_cast<Real>(M(k, j));
            p[k] = 1;
            const double size = std::sqrt(static_cast<double>(inner(v, v, p_)));
            for (int pass = 0; pass < 2; ++pass)
                for (std::size_t t = 0; t < k; ++t) {
                    const Real c = inner(V_.data() + t * p_, v, p_) / delta_[t];
                    subtract(c, V_.data() + t * p_, v, p_);
                    subtract(c, direction(t), p, t + 1);
                }
            const Real d = inner(v, v, p_);
            if (!(std::sqrt(static_cast<double>(d)) > dep_tol * size)) return;   // dependent (or NaN)
            delta_.push_back(d);
            ++rank;
        }
    }
    static double precision_tol(double tol, std::size_t size) {
        return tol >= 0 ? tol : 10.0 * std::numeric_limits<Real>::epsilon() * std::sqrt(static_cast<double>(size));
    }

    // Full rank, M = A^T:  dr + A dx = f,  A^T dr = g  (the formulas of the header comment).
    void augmented(const Vector& f, const Vector& g, Vector& dx, Vector& dr) const {
        const double size = std::max(norm(f), norm(g));
        dx.assign(q_, 0.0);
        dr.assign(p_, 0.0);
        if (!(size > 0)) return;
        std::vector<Real> rf(p_), rg(q_), x(q_, Real(0));      // scaled: a small residual must not vanish in float
        for (std::size_t j = 0; j < p_; ++j) rf[j] = static_cast<Real>(f[j] / size);
        for (std::size_t j = 0; j < q_; ++j) rg[j] = static_cast<Real>(g[j] / size);
        for (std::size_t t = 0; t < q_; ++t) {
            const Real* v = V_.data() + t * p_;
            // V^T f: f may be updated while the products are computed (modified Gram-Schmidt).
            const Real w = inner(v, rf.data(), p_) / delta_[t], h = inner(direction(t), rg.data(), t + 1) / delta_[t];
            const Real y = w - h;
            subtract(y, v, rf.data(), p_);
            subtract(-y, direction(t), x.data(), t + 1);
        }
        for (std::size_t j = 0; j < q_; ++j) dx[j] = size * x[j];
        for (std::size_t j = 0; j < p_; ++j) dr[j] = size * rf[j];
    }

    // The matrix  R^{-1} Q^T  of HiddenError, by rows: the sum over t of  p_t v_t^T / delta_t.
    Vector pseudoinverse() const {
        Vector W(q_ * p_, 0.0);
        for (std::size_t t = 0; t < q_; ++t) {
            const Real *v = V_.data() + t * p_, *p = direction(t);
            for (std::size_t j = 0; j <= t; ++j) {
                const double c = static_cast<double>(p[j]) / static_cast<double>(delta_[t]);
                for (std::size_t i = 0; i < p_; ++i) W[i + j * p_] += c * static_cast<double>(v[i]);
            }
        }
        return W;
    }

private:
    std::size_t q_, p_;
    std::vector<Real> V_, P_, delta_;    // V_: q x p, v_t = row t.  P_: p_t has t+1 elements, one after the other
    Real* direction(std::size_t t) { return P_.data() + t * (t + 1) / 2; }
    const Real* direction(std::size_t t) const { return P_.data() + t * (t + 1) / 2; }
    static Real inner(const Real* a, const Real* b, std::size_t n) {
        Real s = 0;
        for (std::size_t k = 0; k < n; ++k) s += a[k] * b[k];
        return s;
    }
    static void subtract(Real c, const Real* a, Real* b, std::size_t n) {
        for (std::size_t k = 0; k < n; ++k) b[k] -= c * a[k];
    }
};

// Compact implicit LX (implicit_lx.hpp explains the algorithm) in the arithmetic Real, keeping what is needed
// to repeat the steps for other right-hand sides.
template <class Real>
class LxFactors {
public:
    std::vector<std::size_t> rows, dependent_rows, pivots;
    bool doubtful = false;     // an equation that fails the dependence test has been used all the same

    // use_doubtful: an equation is left out only if its new part is exactly zero.  The factors are then good only as
    // a preconditioner.
    LxFactors(const Matrix& A, double dep_tol, bool use_doubtful = false) : n_(A.cols) {
        const std::size_t m = A.rows, n = A.cols, cap = std::min(m, n);
        dep_tol = RowQr<Real>::precision_tol(dep_tol, std::max(m, n));
        std::vector<Real> C(n * cap, Real(0)), s(n), a(n), used(cap);   // C: the compact Abaffian
        std::vector<std::size_t> free_cols(n);
        for (std::size_t j = 0; j < n; ++j) free_cols[j] = j;
        for (std::size_t i = 0; i < m; ++i) {
            const std::size_t T = pivots.size();
            for (std::size_t j = 0; j < n; ++j) a[j] = static_cast<Real>(A(i, j));
            for (std::size_t t = 0; t < T; ++t) used[t] = a[pivots[t]];
            double size = 0, largest = -1;
            std::size_t at = 0;                             // position of the pivot in free_cols
            for (std::size_t q = 0; q < free_cols.size(); ++q) {
                const std::size_t r = free_cols[q];
                Real v = a[r];
                const Real* Cr = C.data() + r * cap;
                for (std::size_t t = 0; t < T; ++t) v += used[t] * Cr[t];
                s[r] = v;
                size += static_cast<double>(v) * v;
                if (std::fabs(static_cast<double>(v)) > largest) largest = std::fabs(static_cast<double>(v)), at = q;
            }
            if (!(std::sqrt(size) > dep_tol * norm(A.row(i), n))) {
                if (!use_doubtful || !(largest > 0) || !std::isfinite(size)) {
                    dependent_rows.push_back(i);
                    continue;
                }
                doubtful = true;
            }
            const std::size_t k = free_cols[at];
            const Real* pk = C.data() + k * cap;            // direction: p_k = 1, p_{pivots[t]} = pk[t]
            const Real sk = s[k];
            a_.insert(a_.end(), used.begin(), used.begin() + static_cast<std::ptrdiff_t>(T));
            p_.insert(p_.end(), pk, pk + T);
            s_.push_back(sk);
            for (std::size_t r : free_cols) {
                if (r == k) continue;
                const Real f = s[r] / sk;
                Real* Cr = C.data() + r * cap;
                for (std::size_t t = 0; t < T; ++t) Cr[t] -= f * pk[t];
                Cr[T] = -f;
            }
            free_cols.erase(free_cols.begin() + static_cast<std::ptrdiff_t>(at));
            pivots.push_back(k);
            rows.push_back(i);
        }
    }
    // The basic solution of the independent equations; b is indexed as the rows of A.  Work: the arithmetic of the
    // operations, which can be more precise than the one of the factors.
    template <class Work = Real>
    Vector solve(const Vector& b) const {
        Vector out(n_, 0.0);
        double size = 0;
        for (std::size_t i : rows) size = std::max(size, std::fabs(b[i]));
        if (!(size > 0)) return out;
        std::vector<Work> x(rows.size());
        const Real *a = a_.data(), *p = p_.data();
        for (std::size_t t = 0; t < rows.size(); a += t, p += t, ++t) {
            Work v = -static_cast<Work>(b[rows[t]] / size);
            for (std::size_t u = 0; u < t; ++u) v += a[u] * x[u];
            v /= s_[t];
            for (std::size_t u = 0; u < t; ++u) x[u] -= v * p[u];
            x[t] = -v;
        }
        for (std::size_t t = 0; t < rows.size(); ++t) out[pivots[t]] = size * x[t];
        return out;
    }

private:
    std::size_t n_;
    std::vector<Real> a_, p_, s_;      // step t: t elements of the equation and of p_t on the pivots; s_t
};

// Size of a correction d of x, relative to x.
//   When the columns of A have been scaled, x is not the vector that the user receives: that one is x_j units_j.  An unknown
// negligible in the first can be the largest in the second, and with ||d|| / ||x|| alone nobody would see that it
// is still wrong.  Hence two sizes: one for the vector of the computations, one for that of the user.
struct RelativeChange {
    double scaled = 0, given = 0;     // ||d|| / ||x|| with the scaled unknowns and with those of the user
    double given_size = 0;            // the numerator of `given`, apart from a constant factor
    double largest() const { return std::max(scaled, given); }
};
inline RelativeChange relative_change(const Vector& d, const Vector& x, const Vector& units = {}, const Vector& hidden = {}) {
    const auto ratio = [](double nd, double nx) { return nd == 0.0 ? 0.0 : nd / nx; };
    RelativeChange out;
    out.given_size = norm(d);
    out.scaled = out.given = ratio(out.given_size, norm(x));
    if (!units.empty()) {
        const double largest = *std::max_element(units.begin(), units.end());     // divided by it, nothing can overflow
        Vector du(d.size()), xu(x.size());
        for (std::size_t j = 0; j < d.size(); ++j) {
            const double u = units[j] / largest;
            du[j] = (hidden.empty() ? d[j] : std::fabs(d[j]) + hidden[j]) * u;
            xu[j] = x[j] * u;
        }
        out.given_size = norm(du);
        out.given = ratio(out.given_size, norm(xu));
    }
    return out;
}

// The iteration common to all the cases.  correction() computes the correction d of the present x and returns its relative
// size; apply() adds d to x.  Returns true if it converged.
template <class Correction, class Apply>
bool refine_loop(const RefinedOptions& opt, Vector& history, std::size_t& iterations, Correction&& correction, Apply&& apply) {
    // The corrections must decrease quickly.  If not, cond(A) is too large for these factors, unless they are already at the
    // level of rounding: then the last x is as good as it can be.
    //   `scaled` is the one that tells if the method works.  An unknown hidden by the scaling can be wrong in all its digits as
    // long as the others are not settled, because it depends on their last digits: only then must `given` decrease too.
    // Its numerator is compared, not the ratio, because meanwhile x can change completely.
    constexpr double rounding = 1e-14;
    RelativeChange previous{1.0, 1.0, std::numeric_limits<double>::infinity()};
    for (std::size_t k = 0; k < opt.max_iter; ++k) {
        const RelativeChange now = correction();
        ++iterations;
        if (now.largest() == 0.0) { history.push_back(0.0); return true; }
        if (!std::isfinite(now.given)) return false;
        if (!(now.scaled <= 0.5 * previous.scaled)) {
            if (k == 0 || !(previous.scaled <= rounding)) return false;
            if (!(now.given_size <= 0.5 * previous.given_size)) return previous.given <= rounding;
            if (!(now.scaled <= rounding)) return false;
        }
        history.push_back(now.largest());
        apply();
        if (now.largest() <= opt.tol) return true;
        previous = now;
    }
    return false;
}
inline void check_refined(const Matrix& A, const Vector& b, const char* name) {
    if (b.size() != A.rows) throw std::invalid_argument(std::string(name) + ": size of b != rows of A");
    for (const Vector* v : {&A.data, &b})
        for (double t : *v)
            if (!std::isfinite(t)) throw std::invalid_argument(std::string(name) + ": NaN or infinity in the data");
}
// Multiplies each row of A by a power of 2 that brings its norm close to 1 (no rounding): the entries then
// fit in a float.  Returns the factors.
inline Vector scale_rows(Matrix& A) {
    Vector f(A.rows);
    for (std::size_t i = 0; i < A.rows; ++i) {
        f[i] = scale_to_one(norm(A.row(i), A.cols));
        for (std::size_t j = 0; j < A.cols; ++j) A(i, j) *= f[i];
    }
    return f;
}

// GMRES for  M^{-1} A d = M^{-1} r,  M = the factors f, all in double.  Stops when the norm of the residual of this
// system is tol times the initial one; `left` is the number of iterations still allowed, and is decreased.
// Returns false if they are not enough.
template <class Real>
bool preconditioned_gmres(const Matrix& A, const LxFactors<Real>& f, const Vector& r, double tol, std::size_t& left, Vector& d) {
    const std::size_t n = A.cols;
    d.assign(n, 0.0);
    std::vector<Vector> V{f.template solve<double>(r)};      // orthonormal basis of the Krylov space
    const double beta = norm(V[0]);
    if (beta == 0.0) return true;
    if (!std::isfinite(beta)) return false;
    for (double& t : V[0]) t /= beta;
    std::vector<Vector> H;                                  // H[k]: column k of the triangle, after the rotations
    Vector c, s, g{beta};                                   // rotations and right-hand side of the small problem
    for (bool done = false; !done;) {
        const std::size_t k = H.size();
        if (left == 0) return false;
        --left;
        Vector w = f.template solve<double>(matvec(A, V[k])), h(k + 2, 0.0);
        for (int pass = 0; pass < 2; ++pass)                // twice: the basis stays orthogonal
            for (std::size_t j = 0; j <= k; ++j) {
                const double q = dot(V[j], w);
                h[j] += q;
                for (std::size_t i = 0; i < n; ++i) w[i] -= q * V[j][i];
            }
        const double next = h[k + 1] = norm(w);
        for (std::size_t j = 0; j < k; ++j) {
            const double t = c[j] * h[j] + s[j] * h[j + 1];
            h[j + 1] = c[j] * h[j + 1] - s[j] * h[j];
            h[j] = t;
        }
        const double q = std::hypot(h[k], h[k + 1]);
        if (!(q > 0) || !std::isfinite(q)) return false;    // the system is singular
        c.push_back(h[k] / q);
        s.push_back(h[k + 1] / q);
        h[k] = q;
        g.push_back(-s[k] * g[k]);
        g[k] *= c[k];
        H.push_back(std::move(h));
        done = std::fabs(g[k + 1]) <= tol * beta || next == 0.0;
        if (!done && k + 1 == n) return false;
        for (double& t : w) t /= next;
        V.push_back(std::move(w));
    }
    for (std::size_t k = H.size(); k-- > 0;) {              // H y = g; y takes the place of g
        for (std::size_t j = k + 1; j < H.size(); ++j) g[k] -= H[j][k] * g[j];
        g[k] /= H[k][k];
        for (std::size_t i = 0; i < n; ++i) d[i] += g[k] * V[k][i];
    }
    return true;
}

// True if A seems to be far from singular: cond(A) < 1e12, estimated from the solution of A y = v with v random.
// Needed because GMRES also solves compatible singular systems, and gives no sign that the solution is not unique.
inline Vector random_vector(std::size_t n, unsigned which = 0) {       // always the same ones: the results can be repeated
    std::mt19937 gen(20261223 + which);
    std::normal_distribution<double> normal;
    Vector v(n);
    for (double& t : v) t = normal(gen);
    return v;
}
inline double condition_estimate(const Matrix& A, const Vector& y, const Vector& v) {   // A y = v
    return norm(A.data) * norm(y) / norm(v);
}
//   One random v can be almost in the range of a singular A by chance (about 1 matrix out of 30000): hence two of them.  The
// iterations for the second are not taken from the limit, which is meant to stop the hopeless cases.
template <class Real>
bool safely_regular(const Matrix& A, const LxFactors<Real>& f, std::size_t& left) {
    for (unsigned which = 0; which < 2; ++which) {
        const Vector v = random_vector(A.rows, which);
        Vector y;
        std::size_t own = A.rows;
        if (!preconditioned_gmres(A, f, v, 1e-4, which == 0 ? left : own, y) || !(condition_estimate(A, y, v) < 1e12)) return false;
    }
    return true;
}

template <class Real>
RefinedResult solve_refined_with(const Matrix& A, const Vector& b, const RefinedOptions& opt, std::size_t gmres_limit = 0) {
    RefinedResult out;
    // A tolerance chosen by the user decides which equations are used: then no doubtful one.
    const LxFactors<Real> f(A, opt.dep_tol, gmres_limit > 0 && opt.dep_tol < 0);
    out.rank = f.rows.size();
    out.dependent_rows = f.dependent_rows;
    out.x = f.solve(b);
    Vector r(A.rows, 0.0), d;
    const auto residual = [&](const Vector& rhs, const Vector& x) {
        for (std::size_t i : f.rows) {
            TwofoldSum s;
            s.add(rhs[i]);
            for (std::size_t j : f.pivots) s.add_product(-A(i, j), x[j]);         // x is zero elsewhere
            r[i] = s.result();
        }
    };
    const auto refine = [&](const RefinedOptions& how, const Vector& rhs, Vector& x, Vector& history, std::size_t& iterations) {
        return refine_loop(how, history, iterations, [&] {
            residual(rhs, x);
            d = f.solve(r);
            return relative_change(d, x);
        }, [&] { for (std::size_t j = 0; j < d.size(); ++j) x[j] += d[j]; });
    };
    if (!f.doubtful) out.converged = refine(opt, b, out.x, out.corrections, out.iterations);
    if (out.converged && opt.dep_tol < 0 && out.rank > 0) {
        // Rounding errors can make a dependent equation look independent, and if the system is compatible the iteration
        // converges all the same.  With a random right-hand side the equations are not compatible, and it cannot
        // converge.  The test is needed only if the factors do not show clearly that the equations are independent.
        //   One random v can be almost compatible by chance: it happened in about 1 singular matrix out of 30000.  Three
        // independent ones cost three solutions more, little compared with the factors.
        const double clearly = std::is_same<Real, double>::value ? 1e10 : 1e4;
        RefinedOptions rough = opt;
        rough.tol = 1e-3;                                   // enough to see that the corrections decrease
        const auto passes = [&](unsigned which) {
            const Vector v = random_vector(A.rows, which);
            Vector y = f.solve(v), history;
            std::size_t iterations = 0;
            return condition_estimate(A, y, v) < clearly || refine(rough, v, y, history, iterations);
        };
        if (!passes(0) || !passes(1) || !passes(2)) {
            out.converged = false;
            if (std::is_same<Real, double>::value) {        // again, with the tolerance of the other methods
                RefinedOptions wider = opt;
                for (double tol : {1e-11, 1e-9}) {          // rarely the rounding errors are larger than 1e-11
                    wider.dep_tol = tol;
                    const RefinedResult again = solve_refined_with<Real>(A, b, wider);
                    if (again.rank < out.rank) return again;
                }
            }
            return out;
        }
    }
    if (out.converged || gmres_limit == 0 || out.rank < A.cols) return out;

    // The same iteration, with the corrections computed by GMRES.
    constexpr double infinite = std::numeric_limits<double>::infinity();      // correction not found: the iteration stops
    std::size_t left = gmres_limit;
    if (safely_regular(A, f, left)) {
        out.corrections.clear();
        // The solution with the factors alone can be wrong in all its digits: the first x also comes from GMRES.
        out.gmres = preconditioned_gmres(A, f, b, 1e-6, left, out.x) && refine_loop(opt, out.corrections, out.iterations, [&] {
            residual(b, out.x);
            return preconditioned_gmres(A, f, r, 1e-6, left, d) ? relative_change(d, out.x)
                                                                   : RelativeChange{infinite, infinite, infinite};
        }, [&] { for (std::size_t j = 0; j < d.size(); ++j) out.x[j] += d[j]; });
        out.converged = out.gmres;
    }
    out.gmres_iterations = gmres_limit - left;
    return out;
}

// Refines the solution (r, x) of   r + M x = b,   M^T r = c,   where the rows of B are the columns of M.
//   tall (m >= n):  M = A,    c = 0:  x is the least-squares solution and r its residual;
//   otherwise       M = A^T,  b = 0:  r is the solution of minimum norm.
// `rhs` is the one of b, c that is not zero.  units: the scaling of the unknowns, see relative_change (tall only).
template <class Real>
RefinedResult least_squares_refined_with(const Matrix& B, const Vector& rhs, bool tall, const Vector& units, const RefinedOptions& opt) {
    RefinedResult out;
    const RowQr<Real> qr(B, opt.dep_tol);
    out.rank = qr.rank;
    if (qr.rank < B.rows) return out;
    const std::size_t n = B.rows, m = B.cols;
    const Vector zero_b(tall ? 0 : m, 0.0), zero_c(tall ? n : 0, 0.0);
    const Vector &b = tall ? rhs : zero_b, &c = tall ? zero_c : rhs;
    Vector x, r, f(m), g(n), dx, dr;
    qr.augmented(b, c, x, r);
    Vector& wanted = tall ? x : r;
    // Columns of very different sizes: see the comment before hidden_unknowns.  xl, rl are the second parts of x, r.
    const bool careful = tall && hidden_unknowns(units);
    Vector xl(n, 0.0), rl(m, 0.0), ef(m), eg(n);
    const HiddenError error(careful ? n : 0, m, careful ? qr.pseudoinverse() : Vector(),
                            static_cast<double>(n + 10) * static_cast<double>(std::numeric_limits<Real>::epsilon()));
    const auto residuals = [&](auto sum) {                 // f = b - r - M x,   g = c - M^T r,   in the arithmetic of `sum`
        using Sum = decltype(sum);
        constexpr bool measured = std::is_same<Sum, MeasuredSum>::value;
        std::vector<Sum> s(m);
        for (std::size_t i = 0; i < m; ++i) {
            s[i].add(b[i]), s[i].add(-r[i]);
            if constexpr (measured) s[i].add(-rl[i]);
        }
        for (std::size_t j = 0; j < n; ++j) {
            Sum t;
            t.add(c[j]);
            const double* a = B.row(j);                    // column j of M
            for (std::size_t i = 0; i < m; ++i) {
                s[i].add_product(-a[i], x[j]);
                t.add_product(-a[i], r[i]);
                if constexpr (measured) s[i].add_product(-a[i], xl[j]), t.add_product(-a[i], rl[i]);
            }
            g[j] = t.result();
            if constexpr (measured) eg[j] = t.bound();
        }
        for (std::size_t i = 0; i < m; ++i) {
            f[i] = s[i].result();
            if constexpr (measured) ef[i] = s[i].bound();
        }
    };
    out.converged = refine_loop(opt, out.corrections, out.iterations, [&] {
        if (careful) residuals(MeasuredSum()); else residuals(TwofoldSum());
        qr.augmented(f, g, dx, dr);
        if (careful) return relative_change(dx, x, units, error(f, ef, g, eg));
        return tall ? relative_change(dx, x, units) : relative_change(dr, r);
    }, [&] {
        if (careful) {
            for (std::size_t j = 0; j < n; ++j) TwoParts::add(x[j], xl[j], dx[j]);
            for (std::size_t i = 0; i < m; ++i) TwoParts::add(r[i], rl[i], dr[i]);
            return;
        }
        for (std::size_t j = 0; j < n; ++j) x[j] += dx[j];
        for (std::size_t i = 0; i < m; ++i) r[i] += dr[i];
    });
    out.x = std::move(wanted);
    return out;
}

// Runs `with(precision)` with the precision asked and, if needed, with double.
template <class Run>
RefinedResult with_fallback(const RefinedOptions& opt, Run&& with) {
    RefinedResult out = with(opt.factors);
    out.factors = opt.factors;
    if (!out.converged && opt.fallback && opt.factors == FactorPrecision::Single) {
        const std::size_t before = out.iterations, gmres = out.gmres_iterations;
        out = with(FactorPrecision::Double);
        out.factors = FactorPrecision::Double;
        out.iterations += before;
        out.gmres_iterations = gmres;
    }
    return out;
}
}  // namespace detail

// ---------------------------------------------------------------------------------------------
// A x = b, any shape, by implicit LX with refinement.  If the solution is not unique x is a "basic" one, as
// for solve_implicit.
// ---------------------------------------------------------------------------------------------
inline RefinedResult solve_refined(const Matrix& A, const Vector& b, RefinedOptions opt = {}) {
    detail::check_refined(A, b, "absla::solve_refined");
    Matrix S = A;
    Vector c = b;
    const Vector f = detail::scale_rows(S);
    for (std::size_t i = 0; i < c.size(); ++i) c[i] *= f[i];
    const std::size_t n = A.cols;
    std::size_t limit = opt.gmres_iterations;
    if (limit == RefinedOptions::automatic) limit = n >= 200 ? std::max<std::size_t>(16, n / 40) : 0;
    if (A.rows != n) limit = 0;
    RefinedResult out = detail::with_fallback(opt, [&](FactorPrecision p) {
        RefinedResult r = p == FactorPrecision::Single ? detail::solve_refined_with<float>(S, c, opt, limit)
                                                       : detail::solve_refined_with<double>(S, c, opt);
        // Rows dependent in float but not in double are not a property of the matrix: use double.
        if (p == FactorPrecision::Single && r.rank < std::min(A.rows, A.cols)) r.converged = false;
        return r;
    });
    const double nx = norm(out.x);
    for (std::size_t i : out.dependent_rows) {
        const double violation = dot(S.row(i), out.x.data(), S.cols) - c[i];
        if (!detail::equation_holds(violation, c[i], norm(S.row(i), S.cols), nx, opt.res_tol)) out.compatible = false;
    }
    if (!out.compatible) out.message = "incompatible system";
    else if (!out.converged) out.message = "no convergence: cond(A) is too large, or A is singular";
    return out;
}

// ---------------------------------------------------------------------------------------------
// min || A x - b ||, by implicit QR with refinement of x and of the residual; if m < n, the solution of
// A x = b of minimum norm.  Needs FULL RANK, min(m, n): the solution of a rank-deficient problem changes
// abruptly with the last digits of A, and refining it has no meaning.  In that case the result is the one of
// least_squares_min_norm(), with converged = false.
// ---------------------------------------------------------------------------------------------
inline RefinedResult least_squares_refined(const Matrix& A, const Vector& b, RefinedOptions opt = {}) {
    detail::check_refined(A, b, "absla::least_squares_refined");
    const bool tall = A.rows >= A.cols;
    // Scaling by columns (m >= n: x_j is scaled back) or by equations (m < n) does not change the solution.
    Matrix B = tall ? transpose(A) : A;
    const Vector f = detail::scale_rows(B);
    Vector c = b;
    const double g = tall ? detail::scale_to_one(norm(b)) : 1.0;
    for (std::size_t i = 0; i < c.size(); ++i) c[i] *= tall ? g : f[i];
    RefinedResult out = detail::with_fallback(opt, [&](FactorPrecision p) {
        return p == FactorPrecision::Single ? detail::least_squares_refined_with<float>(B, c, tall, f, opt)
                                            : detail::least_squares_refined_with<double>(B, c, tall, f, opt);
    });
    if (tall && !out.x.empty())
        for (std::size_t j = 0; j < out.x.size(); ++j) out.x[j] = out.x[j] * f[j] / g;
    if (out.rank < std::min(A.rows, A.cols)) {
        const LeastSquaresResult r = least_squares_min_norm(A, b);
        out.x = r.x;
        out.rank = r.rank;
        out.message = "A has not full rank: solution of minimum norm, not refined";
    } else if (!out.converged) {
        out.message = "no convergence: cond(A) is too large";
    }
    return out;
}

}  // namespace absla
