// kernels.cpp - see kernels.hpp.
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>

#include "absla/iterative_refinement.hpp"
#include "absla/level2.hpp"

namespace abspack {
namespace {

constexpr Int kBlock = 32;   // equations processed together
// The certificate of implicit LX is computed if it costs at most this share of the elimination, or this many flops.
constexpr double kCertificateShare = 0.5, kCertificateFlops = 3e7;

// Number of elements r*c as a size, refusing products that overflow.
std::size_t count(Int r, Int c) {
    if (r > 0 && c > std::numeric_limits<Int>::max() / 8 / r) throw std::length_error("matrix too large");
    return static_cast<std::size_t>(r * c);
}

// As absla::norm: when the squares overflow or vanish the sum is repeated on scaled numbers.
double norm(const double* a, Int n) {
    const double s = dot(a, a, n);
    if (s > 1e-280 && s < 1e+300) return std::sqrt(s);
    double big = 0, scaled = 0;
    for (Int i = 0; i < n; ++i) big = std::max(big, std::fabs(a[i]));
    if (big == 0 || !std::isfinite(big)) return big;
    for (Int i = 0; i < n; ++i) scaled += (a[i] / big) * (a[i] / big);
    return big * std::sqrt(scaled);
}
// Single precision: the squares are summed in double precision and cannot overflow.
double norm(const float* a, Int n) {
    double s[8] = {}, rest = 0;
    Int j = 0;
    for (; j + 8 <= n; j += 8)
        for (Int l = 0; l < 8; ++l) s[l] += square(a[j + l]);
    for (; j < n; ++j) rest += square(a[j]);
    for (double t : s) rest += t;
    return std::sqrt(rest);
}
template <class R> double norm(const std::complex<R>* a, Int n) { return norm(reinterpret_cast<const R*>(a), 2 * n); }

// The norms of the rows of A (m x n), reading A by columns.
template <class T> Array row_norms(Int m, Int n, const T* A, Int lda) {
    Array v(static_cast<std::size_t>(m), 0.0);
    std::vector<T> row(static_cast<std::size_t>(n));
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) v[i] += square(A[i + j * lda]);
    for (Int i = 0; i < m; ++i) {
        if (v[i] > 1e-280 && v[i] < 1e+300) {
            v[i] = std::sqrt(v[i]);
        } else {
            for (Int j = 0; j < n; ++j) row[j] = A[i + j * lda];
            v[i] = norm(row.data(), n);
        }
    }
    return v;
}

}  // namespace

// The new part of an equation that depends on the previous ones is not zero but rounding noise, and the
// noise is much larger than eps: it is amplified by the previous equations whose own new part was small.
// Accepting noise as an equation is the worse mistake: the solution becomes of the order of 1e+11 or more.
// The price of 1e-11 is that matrices with a condition number above about 1e12 may be declared rank deficient.
//   Single precision has the same problem with an eps 5e8 times larger: its tolerances (scalar.hpp) come from
// measures of the same kind, docs/ROBUSTNESS.md.

// THE ORDER OF THE EQUATIONS.  A tolerance alone is not enough.  If an accepted equation had a new part of
// 1e-5, the noise of the following ones is about eps / 1e-5 = 2e-11, above the tolerance; in the order given,
// it happens in a few random matrices of deficient rank out of 1000.  But a small new part is often an accident
// of the order: the equation is almost a combination of those before it, and another equation, still to come,
// contains the same information in a much larger amount.
// Hence an equation (for Huang, a column) whose relative new part is above dep_tol but below a first threshold
// is not used at once.  It waits until all the others have been processed, and is then examined again with the
// next, smaller threshold.
//   For Huang the new part can only decrease, because the projection is orthogonal.  For implicit LX it is an
// oblique projection and the new part can also GROW; since the pivot is the largest entry, each entry changes by at
// most the entry eliminated.  Nothing here assumes that it decreases: an equation is discarded or accepted only by
// comparing the part it has at that moment.  What helps is that the equations with a large new part come first, and
// so the noise that reaches the doubtful ones is small.  That this is enough is a measure, not a theorem.
//   Equations below dep_tol are dependent and never come back, so the additional work is only that for the few
// which had to wait.
// Implicit LX needs a higher first threshold because it has no reprojection to remove the noise.
// Measures: docs/ROBUSTNESS.md.
// The thresholds and the tolerances are in scalar.hpp (Precision).

// A SECOND OPINION (implicit LX, double precision, only when the caller leaves the tolerance to us).
// dep_tol compares the new part of an equation with the norm of the whole row, and so it depends on the units of the
// unknowns.  In the rows
//     (1e+12, 0) and (1e+12, 1)
// the second leaves the new part 1, which is 1e-12 of its norm, and yet is exact: measure the first unknown in units
// 1e+12 times larger, and the rows are (1, 0) and (1, 1).  Matrices of this kind are common, for example in the interior
// point methods.  So, before discarding an equation, the comparison is repeated with the unknowns in units that make the
// nonzero coefficients of comparable size (class Units).  Three conditions, all needed, decide that the equation is kept.
//   1. Its new part is above data_noise times the norm of the row, in the units of the caller.  This is for coefficients
//      that should be zero and are the rounding error of the computation that produced the matrix: a column made only of
//      them would look like a good column in very small units.  The price is that a true new part below 1e-15 of its row
//      is not recognised.
//   2. Its new part is above dep_tol times the norm of the row, in the new units.
//   3. In 2. an entry of the new part counts only if it is above the rounding errors of its own computation.  Entry q is
//          s_q = a_q + sum_t a_t W(t,q) - sum_l coef_l F(l,q) ,
//      and its error is proportional to eps times  terms_q = |a_q| + sum_t |a_t W(t,q)| + sum_l |coef_l F(l,q)| .  It counts
//      if |s_q| > rounding_tol terms_q.  The factor 1e+6 between rounding_tol and eps is for the errors already present in
//      W and F.  Alone this test is not enough: when the exact W(t,q) are zero and the computed ones are noise, s_q and
//      terms_q are both noise, of the same size.  Condition 2 stops these cases.
//   The rule can only keep equations that dep_tol alone would discard, never the opposite.  Its numbers are measures, not
// theorems: docs/ROBUSTNESS.md, which also tells which simpler rules failed.

// A CERTIFICATE (same conditions of use).  The rule above judges the new part while it is computed, with the table W as it
// is at that moment, errors included.  When the computation is over, the doubtful equations can be judged better.  For an
// equation a, y solves  y^T P = a  on the r pivot unknowns (P: the accepted equations).  For a free unknown q, with
// z_q = e_q + sum_t W(t,q) e_{pivot t}  the null vector of the table,
//     S_q = (a - y^T P) z_q     and its rounding error  is about  u (|a| + |y|^T |P|) |z_q|  =  u bound_q ,  u = 1.1e-16 .
// S_q is the new part again, but the errors of W cancel to first order: an error dW in W changes it by (a - y^T P) dW on the
// pivot unknowns, where a - y^T P is zero up to rounding.  The test  |S_q| > certificate_tol bound_q  is therefore a test
// against the rounding errors of this one formula, and needs no margin for the history of the computation.  Measured with
// the same elimination in quadruple precision (docs/ROBUSTNESS.md): for dependent equations |S_q| stayed below 7 u bound_q,
// for true ones the largest entry was above 60 u bound_q.  certificate_tol = 2e-15 is 18 u, between the two.
//   Which equations are doubtful: those discarded by dep_tol whose new part could be more than rounding error (possible()),
// and those above dep_tol but below certain_lx, which the last pass would otherwise accept.  Among them the certificate
// takes the one with the largest ratio, eliminates it from the others (in S and in bound), and repeats.  The chosen
// equations are then added to the table with the pivots it chose, and the rest is certified again.
//   The certificate costs a factorization of the accepted equations.  When that is too much compared with the work already
// done, the doubtful equations are judged by the second opinion, as they would have been without the certificate.

template <class T>
std::vector<T> transposed(Int m, Int n, const T* A, Int lda) {
    std::vector<T> C(count(n, m));
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) C[j + i * n] = conjugate(A[i + j * lda]);
    return C;
}

// =============================================================================================
// Implicit LX
// =============================================================================================
namespace {

// Units for the equations and for the unknowns, as powers of 2:  |a_iq| 2^(row_i + col_q)  is as close to 1 as possible
// for the nonzero entries, in the sense of the least squares of the logarithms (scaling by geometric means, Curtis and
// Reid 1972).  Each sweep sets the row units, then the column units, to minus the mean of the exponents.  The largest
// entry of a row or column would be a cheaper guide, but on sparse matrices it recovers the units badly.
//   The last sweeps ignore the entries that turn out below 2^kNegligible: they are probably rounding errors in the place
// of a zero, and would spoil the means.  Only the exponents of the entries are used, so a sweep costs about as much as reading A.
class Units {
public:
    Units(Int m, Int n, const double* A, Int lda) : row_(count(m, 1), 0.0f), col_(count(n, 1), 0.0f) {
        std::vector<float> e(count(m, n)), sum(row_.size()), number(row_.size()), old;
        for (Int q = 0; q < n; ++q)
            for (Int i = 0; i < m; ++i) e[i + q * m] = exponent(A[i + q * lda]);
        for (int sweep = 0; sweep < kSweeps + kCleanSweeps; ++sweep) {
            const float least = sweep < kSweeps ? kZero / 2 : kNegligible;
            std::fill(sum.begin(), sum.end(), 0.0f), std::fill(number.begin(), number.end(), 0.0f);
            old = row_;                                // the entries to ignore are chosen with the units of the last sweep
            for (Int q = 0; q < n; ++q) {
                const float* x = &e[q * m];
                const float c = col_[q];
                for (Int i = 0; i < m; ++i) {
                    const bool used = x[i] + c + old[i] > least;
                    sum[i] += used ? x[i] + c : 0.0f;
                    number[i] += used ? 1.0f : 0.0f;
                }
            }
            for (Int i = 0; i < m; ++i)
                if (number[i] > 0) row_[i] = -sum[i] / number[i];
            for (Int q = 0; q < n; ++q) {
                const float* x = &e[q * m];
                const float c = col_[q];
                float t[8] = {}, k[8] = {};            // partial sums, as in norm()
                for (Int i = 0; i < m; i += 8)
                    for (Int l = 0; l < std::min<Int>(8, m - i); ++l) {
                        const bool used = x[i + l] + c + old[i + l] > least;
                        t[l] += used ? x[i + l] + row_[i + l] : 0.0f;
                        k[l] += used ? 1.0f : 0.0f;
                    }
                const float total = std::accumulate(t, t + 8, 0.0f), entries = std::accumulate(k, k + 8, 0.0f);
                if (entries > 0) col_[q] = -total / entries;
            }
        }
        for (float u : row_) row_factor_.push_back(std::exp2(double(u)));
        for (float u : col_) col_factor_.push_back(std::exp2(double(u)));
        norm_.assign(count(m, 1), 0.0);
        for (Int q = 0; q < n; ++q)
            for (Int i = 0; i < m; ++i) norm_[i] += square((*this)(i, q, A[i + q * lda]));
        for (double& t : norm_) t = std::sqrt(t);
    }
    // a, coefficient (or entry of the new part) of equation i on the unknown q, in the new units.  In the order written the
    // partial product is about 1 / col_factor, so that neither factor overflows alone.
    double operator()(Int i, Int q, double a) const { return a * row_factor_[i] * col_factor_[q]; }
    // The norm of equation i in the new units.
    double row_norm(Int i) const { return norm_[i]; }

private:
    static constexpr int kSweeps = 4, kCleanSweeps = 3;
    static constexpr float kNegligible = -26;
    static constexpr float kZero = -1e+6f;             // stands for the exponent of zero and of the subnormal numbers
    static float exponent(double a) {
        std::uint64_t bits;
        std::memcpy(&bits, &a, sizeof bits);
        const int field = static_cast<int>((bits >> 52) & 0x7ff);
        return field == 0 ? kZero : static_cast<float>(field - 1023);
    }
    std::vector<float> row_, col_;                  // logarithms in base 2
    std::vector<double> row_factor_, col_factor_, norm_;
};

// sum |a_i b_i|, with eight partial sums as in norm().
double abs_dot(const double* a, const double* b, Int n) {
    double s[8] = {}, rest = 0;
    Int j = 0;
    for (; j + 8 <= n; j += 8)
        for (Int l = 0; l < 8; ++l) s[l] += std::fabs(a[j + l] * b[j + l]);
    for (; j < n; ++j) rest += std::fabs(a[j] * b[j]);
    for (double t : s) rest += t;
    return rest;
}

// sum |a_i b_i| is above.
// The certificate of "A CERTIFICATE" above.  rows: the r accepted equations; order: the unknowns, the r pivots first; W: the
// table, whose columns r ... n-1 hold the pivot part of the null vectors z_q; list: the c equations to examine.
// On exit, for equation k of the list and free unknown q,  S(k,q) = (a - y^T P) z_q  and  bound(k,q) = (|a| + |y|^T |P|) |z_q|,
// where P are the accepted equations and y solves  y^T P = a  on the pivot unknowns.  valid is false if that block is singular.
struct Certificate {
    bool valid = false;
    std::vector<double> S, bound;
};
Certificate certify(Int n, const double* A, Int lda, const std::vector<Int>& rows, const std::vector<Int>& order,
                    const double* W, Int ldw, const std::vector<Int>& list) {
    const Int r = Int(rows.size()), c = Int(list.size()), nfree = n - r;
    Certificate g;
    std::vector<double> C(count(c, n));                // the equations, unknowns in the given order
    for (Int q = 0; q < n; ++q)
        for (Int k = 0; k < c; ++k) C[k + q * c] = A[list[k] + order[q] * lda];
    std::vector<double> D(C);
    for (double& t : D) t = std::fabs(t);
    if (r > 0) {
        std::vector<double> P(count(r, n)), Pt(count(r, r)), rhs(count(r, c)), Y(count(r, c));
        for (Int q = 0; q < n; ++q)
            for (Int l = 0; l < r; ++l) P[l + q * r] = A[rows[l] + order[q] * lda];
        for (Int t = 0; t < r; ++t)
            for (Int l = 0; l < r; ++l) Pt[t + l * r] = P[l + t * r];
        for (Int t = 0; t < r; ++t)
            for (Int k = 0; k < c; ++k) rhs[t + k * r] = C[k + t * c];
        const LxOf<double> f = implicit_lx<double>(r, r, c, Pt.data(), r, rhs.data(), r, 0.0);
        if (f.rank < r) return g;
        f.solution(Y.data(), r);
        gemm(true, c, n, r, -1.0, Y.data(), r, P.data(), r, 1.0, C.data(), c);
        for (double& t : Y) t = std::fabs(t);
        for (double& t : P) t = std::fabs(t);
        gemm(true, c, n, r, 1.0, Y.data(), r, P.data(), r, 1.0, D.data(), c);
    }
    g.S.assign(C.begin() + r * c, C.end());
    g.bound.assign(D.begin() + r * c, D.end());
    if (r > 0 && nfree > 0) {
        std::vector<double> Z(count(r, nfree));
        for (Int q = 0; q < nfree; ++q) std::copy_n(W + (r + q) * ldw, r, &Z[q * r]);
        gemm(false, c, nfree, r, 1.0, C.data(), c, Z.data(), r, 1.0, g.S.data(), c);
        for (double& t : Z) t = std::fabs(t);
        gemm(false, c, nfree, r, 1.0, D.data(), c, Z.data(), r, 1.0, g.bound.data(), c);
    }
    g.valid = true;
    return g;
}

}  // namespace

// One panel handles the equations i0 .. i0+nb-1.  r0 is the number of pivots found before it.
//   1. S = (panel of A and -B on the free columns) + (panel of A on the pivots) W        [product]
//      S(j,q) = a_j^r0 z_q  is the vector s = H a of all the equations of the panel, for the Abaffian
//      at the BEGINNING of the panel.
//   2. The equations are processed one by one inside S.  The e steps done so far in the panel replace
//      every null vector z_q by  z_q - sum_l F(l,q) z_{pivot l}, where F (e x free columns) is built
//      here with the usual ABS update.  Hence the true s of equation j is S(j,q) - sum_l S(j,l) F(l,q).
//   3. The replacement is applied to the whole W at once                                   [product]
//        W(0:r0, free) -= W(0:r0, new pivots) F ,    W(r0:r0+e, free) = -F .
// A column chosen as pivot is swapped to the front of the free ones, so all blocks are contiguous.
template <class T>
LxOf<T> implicit_lx(Int m, Int n, Int nrhs, const T* A, Int lda, const Same<T>* B, Int ldb, double dep_tol,
                    const double* noise, bool adaptive) {
    LxOf<T> r;
    r.m = m, r.n = n, r.nrhs = nrhs;
    const Int cap = std::min(m, n), ncol = n + nrhs;
    r.ldw = std::max<Int>(1, cap);
    r.W.assign(count(r.ldw, ncol), T());
    r.order.resize(static_cast<std::size_t>(n));
    std::iota(r.order.begin(), r.order.end(), Int(0));
    T* W = r.W.data();
    const Int ldw = r.ldw;

    const Array row_norm = row_norms(m, n, A, lda);

    const Int nbmax = std::min(kBlock, std::max<Int>(m, 1));
    std::vector<T> S(count(nbmax, ncol)), F(count(nbmax, ncol)), Ap(count(nbmax, r.ldw));
    std::vector<T> s(static_cast<std::size_t>(ncol));
    // The second opinion and the certificate ("A SECOND OPINION", "A CERTIFICATE" above): only for double precision, and
    // only when the caller leaves the tolerance to us.
    const bool judge = adaptive && std::is_same_v<T, double>;
    std::unique_ptr<Units> units;              // computed only if an equation needs the second opinion
    std::vector<Int> doubtful;                 // the equations left to the certificate
    // How each equation is judged in eliminate():
    enum class Mode {
        usual,       // dep_tol and the waiting thresholds; with judge, the doubtful equations are put aside
        inline_rule, // the same, but the doubtful equations are judged at once by the second opinion
        forced       // every equation is accepted, with the pivot unknown given in `forced` (chosen by the certificate)
    };
    std::vector<Int> forced;

    // Could the new part of equation i, at position j of the panel, be more than rounding error?  terms_q bounds the error of
    // s_q while it is computed, and is at least |a_q|.  It must cost little, as it is asked for every dependent equation; with
    // many candidate entries the answer is "maybe", and the certificate decides.
    [[maybe_unused]] const auto possible = [&](Int i, Int j, Int r0, Int e, Int nfree, const std::vector<T>& coef) {
        if constexpr (std::is_same_v<T, double>) {
            constexpr double tol = Precision<double>::rounding_tol;
            std::vector<Int> entries;
            for (Int q = e; q < nfree; ++q)
                if (std::fabs(s[q]) > tol * std::fabs(A[i + r.order[r0 + q] * lda])) entries.push_back(q);
            if (entries.size() > 16) return true;
            std::vector<double> old(static_cast<std::size_t>(r0));
            for (Int t = 0; t < r0; ++t) old[t] = Ap[j + t * nbmax];
            for (Int q : entries) {
                const double terms = std::fabs(A[i + r.order[r0 + q] * lda]) + abs_dot(old.data(), W + (r0 + q) * ldw, r0) +
                                     abs_dot(coef.data(), &F[q * nbmax], e);
                if (std::fabs(s[q]) > tol * terms) return true;
            }
        }
        return false;
    };

    // Conditions 2 and 3 of the second opinion for equation i, at position j of the panel: keep it?  The panel found e pivots
    // after the r0 of the previous ones.  Condition 3 costs as much as computing the new part again and condition 2 needs the
    // units, so the order of the tests matters: nearly all the dependent equations must stop at a cheap one.
    [[maybe_unused]] const auto second_opinion = [&](Int i, Int j, Int r0, Int e, Int nfree, const std::vector<T>& coef) {
        if constexpr (std::is_same_v<T, double>) {
            constexpr double tol = Precision<double>::rounding_tol;
            // terms_q is at least |a_q|: only the entries that pass this test can satisfy condition 3.
            std::vector<Int> entries;
            for (Int q = e; q < nfree; ++q)
                if (std::fabs(s[q]) > tol * std::fabs(A[i + r.order[r0 + q] * lda])) entries.push_back(q);
            const auto apply_condition_3 = [&] {
                std::vector<double> old(static_cast<std::size_t>(r0));
                for (Int t = 0; t < r0; ++t) old[t] = Ap[j + t * nbmax];
                const auto rounding = [&](Int q) {
                    const double terms = std::fabs(A[i + r.order[r0 + q] * lda]) + abs_dot(old.data(), W + (r0 + q) * ldw, r0) +
                                         abs_dot(coef.data(), &F[q * nbmax], e);
                    return !(std::fabs(s[q]) > tol * terms);
                };
                entries.erase(std::remove_if(entries.begin(), entries.end(), rounding), entries.end());
            };
            // Written so that NaN and infinity mean "discard".
            const auto condition_2 = [&] {
                std::vector<double> left;
                for (Int q : entries) left.push_back((*units)(i, r.order[r0 + q], s[q]));
                const double new_part = norm(left.data(), Int(left.size()));
                return std::isfinite(new_part) && new_part > dep_tol * units->row_norm(i);
            };
            // On matrices without zeros few entries are left here, or none, and usually the units are never computed.
            const bool few = entries.size() <= 16;
            if (few) apply_condition_3();
            if (entries.empty()) return false;
            if (!units) units = std::make_unique<Units>(m, n, A, lda);
            if (!condition_2()) return false;
            if (few) return true;
            apply_condition_3();
            return condition_2();
        } else {
            return false;
        }
    };

    std::vector<Int> todo(static_cast<std::size_t>(m)), waiting;
    std::iota(todo.begin(), todo.end(), Int(0));
    // One pass over the equations of `todo`; those that must wait for the next threshold end up in `todo` again.
    const auto eliminate = [&](double defer, Mode mode) {
        for (Int i0 = 0; i0 < Int(todo.size()); i0 += nbmax) {
            const Int nb = std::min(nbmax, Int(todo.size()) - i0), r0 = r.rank;
            const Int* eq = &todo[i0];                  // the equations of this panel
            if (r0 == n) {                               // every other equation is dependent
                r.dependent_rows.insert(r.dependent_rows.end(), todo.begin() + i0, todo.end());
                break;
            }
            const Int nfree = n - r0, nact = ncol - r0;   // active columns: free unknowns, then right-hand sides

            // ---- 1. the vectors s of the whole panel ----
            for (Int t = 0; t < r0; ++t)
                for (Int j = 0; j < nb; ++j) Ap[j + t * nbmax] = A[eq[j] + r.order[t] * lda];
            for (Int q = 0; q < nfree; ++q)
                for (Int j = 0; j < nb; ++j) S[j + q * nbmax] = A[eq[j] + r.order[r0 + q] * lda];
            for (Int c = 0; c < nrhs; ++c)
                for (Int j = 0; j < nb; ++j) S[j + (nfree + c) * nbmax] = -B[eq[j] + c * ldb];
            gemm(false, nb, nact, r0, 1.0, Ap.data(), nbmax, W + r0 * ldw, ldw, 1.0, S.data(), nbmax);

            // ---- 2. the equations one at a time ----
            Int e = 0;                                  // pivots found in this panel
            for (Int j = 0; j < nb; ++j) {
                std::vector<T> coef(static_cast<std::size_t>(e));
                for (Int l = 0; l < e; ++l) coef[l] = S[j + l * nbmax];
                double largest = -1;
                Int k = e;
                for (Int q = e; q < nact; ++q) {
                    s[q] = S[j + q * nbmax] - dot(coef.data(), &F[q * nbmax], e);
                    if (q >= nfree) continue;           // a right-hand side is never a pivot
                    const double size = size1(s[q]);
                    if (size > largest) largest = size, k = q;
                }
                // Whether the dependent equations are satisfied is checked at the end (compatible()).
                const double part = e == nfree ? 0.0 : norm(&s[e], nfree - e), whole = std::max(row_norm[eq[j]], Precision<Real<T>>::tiny);
                bool dependent = e == nfree || part <= dep_tol * whole;
                if (mode == Mode::forced) {
                    dependent = false;
                    for (k = e; r.order[r0 + k] != forced[i0 + j]; ++k) {}
                } else if (judge && dependent && part > Precision<double>::data_noise * whole) {
                    if (mode == Mode::inline_rule) {
                        dependent = !second_opinion(eq[j], j, r0, e, nfree, coef);
                    } else if (possible(eq[j], j, r0, e, nfree, coef)) {
                        doubtful.push_back(eq[j]);
                        continue;
                    }
                }
                if (dependent || (noise && part <= noise[eq[j]])) {
                    r.dependent_rows.push_back(eq[j]);
                    continue;
                }
                if (mode != Mode::forced && part <= defer * whole) {
                    waiting.push_back(eq[j]);
                    continue;
                }
                if (k != e) {                           // bring the pivot column to position e
                    std::swap_ranges(&S[k * nbmax], &S[k * nbmax] + nb, &S[e * nbmax]);
                    std::swap_ranges(&F[k * nbmax], &F[k * nbmax] + e, &F[e * nbmax]);
                    std::swap_ranges(W + (r0 + k) * ldw, W + (r0 + k) * ldw + r0, W + (r0 + e) * ldw);
                    std::swap(s[k], s[e]);
                    std::swap(r.order[r0 + k], r.order[r0 + e]);
                }
                const T* pivot_column = &F[e * nbmax];
                for (Int q = e + 1; q < nact; ++q) {
                    const T f = s[q] / s[e];
                    T* Fq = &F[q * nbmax];
                    for (Int l = 0; l < e; ++l) Fq[l] -= mul(pivot_column[l], f);
                    Fq[e] = f;
                }
                r.rows.push_back(eq[j]);
                ++e;
            }

            // ---- 3. apply the steps of the panel to the compact Abaffian and to the solutions ----
            gemm(false, r0, nact - e, e, -1.0, W + r0 * ldw, ldw, F.data() + e * nbmax, nbmax, 1.0,
                 W + (r0 + e) * ldw, ldw);
            for (Int q = e; q < nact; ++q)
                for (Int l = 0; l < e; ++l) W[r0 + l + (r0 + q) * ldw] = -F[l + q * nbmax];
            r.rank += e;
        }
        todo.swap(waiting);
        waiting.clear();
    };
    for (double defer : Precision<Real<T>>::defer_lx)       // with judge the last pass accepts only the certain equations
        eliminate(judge && defer == 0 ? Precision<double>::certain_lx : defer, Mode::usual);

    if constexpr (std::is_same_v<T, double>) {
        doubtful.insert(doubtful.end(), todo.begin(), todo.end());
        todo.clear();
        while (!doubtful.empty()) {
            const Int nfree = n - r.rank, c = Int(doubtful.size());
            if (nfree == 0) {
                r.dependent_rows.insert(r.dependent_rows.end(), doubtful.begin(), doubtful.end());
                break;
            }
            // Flops of the certificate (a factorization and four products) against those of the elimination.
            const double rank = double(r.rank), work = 2.0 * double(m) * double(n) * rank,
                         cost = rank * rank * rank + 4.0 * double(c) * rank * double(n + nfree);
            Certificate g;
            if (cost <= std::max(kCertificateShare * work, kCertificateFlops))
                g = certify(n, A, lda, r.rows, r.order, W, ldw, doubtful);
            if (!g.valid) {                    // too dear, or the accepted equations are numerically singular
                todo.swap(doubtful);
                eliminate(0.0, Mode::inline_rule);
                break;
            }
            // Choose the equations one at a time, the most certain first, as an elimination inside S.
            constexpr double tol = Precision<double>::certificate_tol;
            std::vector<char> state(static_cast<std::size_t>(c), 1), gone(static_cast<std::size_t>(nfree), 0);
            std::vector<double> best(static_cast<std::size_t>(c), 0.0);      // the largest |S| / bound of each equation
            for (Int k = 0; k < c; ++k) {
                double size = 0;
                for (Int q = 0; q < nfree; ++q) {
                    size += square(g.S[k + q * c]);
                    const double v = std::fabs(g.S[k + q * c]);
                    if (v > best[k] * g.bound[k + q * c]) best[k] = v / g.bound[k + q * c];
                }
                // Condition 1 of the second opinion holds here too: a part below data_noise may be noise of the data.
                if (!(best[k] > tol) || !(std::sqrt(size) > Precision<double>::data_noise * row_norm[doubtful[k]])) state[k] = 0;
            }
            std::vector<Int> chosen, column, next;
            for (;;) {
                Int p = -1;
                for (Int k = 0; k < c; ++k)
                    if (state[k] == 1 && best[k] > tol && (p < 0 || best[k] > best[p])) p = k;
                if (p < 0) break;
                Int u = -1;                    // the pivot: the largest entry among the certain ones
                double largest = 0;
                for (Int q = 0; q < nfree; ++q) {
                    const double v = std::fabs(g.S[p + q * c]);
                    if (!gone[q] && v > tol * g.bound[p + q * c] && v > largest) largest = v, u = q;
                }
                state[p] = 2, gone[u] = 1;
                chosen.push_back(doubtful[p]), column.push_back(r.order[r.rank + u]);
                // Eliminate unknown u from the other candidates; the bound grows as the error of the update can.
                std::vector<double> f(static_cast<std::size_t>(c), 0.0), h(static_cast<std::size_t>(c), 0.0);
                const double pivot = g.S[p + u * c];
                for (Int k = 0; k < c; ++k)
                    if (state[k] == 1) {
                        f[k] = g.S[k + u * c] / pivot, h[k] = g.bound[k + u * c] + std::fabs(f[k]) * g.bound[p + u * c];
                        best[k] = 0;
                    }
                for (Int q = 0; q < nfree; ++q) {
                    if (gone[q]) continue;
                    const double sp = g.S[p + q * c], bp = g.bound[p + q * c], z = std::fabs(sp / pivot);
                    double *Sq = &g.S[q * c], *Bq = &g.bound[q * c];
                    for (Int k = 0; k < c; ++k) {
                        if (state[k] != 1) continue;
                        Sq[k] -= f[k] * sp;
                        Bq[k] += std::fabs(f[k]) * bp + z * h[k];
                        if (std::fabs(Sq[k]) > best[k] * Bq[k]) best[k] = std::fabs(Sq[k]) / Bq[k];
                    }
                }
            }
            for (Int k = 0; k < c; ++k) {
                if (state[k] == 0) r.dependent_rows.push_back(doubtful[k]);
                if (state[k] == 1) next.push_back(doubtful[k]);
            }
            if (chosen.empty()) {
                r.dependent_rows.insert(r.dependent_rows.end(), next.begin(), next.end());
                break;
            }
            // Add the chosen equations to the table, then certify the others again with the new one.
            todo = chosen, forced = column;
            eliminate(0.0, Mode::forced);
            forced.clear(), todo.clear();
            doubtful = next;
        }
    }
    std::sort(r.dependent_rows.begin(), r.dependent_rows.end());
    return r;
}

template <class T>
void LxOf<T>::solution(T* X, Int ldx) const {
    for (Int c = 0; c < nrhs; ++c) {
        std::fill(X + c * ldx, X + c * ldx + n, T());
        for (Int t = 0; t < rank; ++t) X[order[t] + c * ldx] = W[t + (n + c) * ldw];
    }
}

template <class T>
void LxOf<T>::null_space(T* Z, Int ldz) const {
    std::vector<Int> position(static_cast<std::size_t>(n - rank));
    std::iota(position.begin(), position.end(), rank);
    std::sort(position.begin(), position.end(), [&](Int a, Int b) { return order[a] < order[b]; });
    for (Int c = 0; c < n - rank; ++c) {
        const Int q = position[c];
        std::fill(Z + c * ldz, Z + c * ldz + n, T());
        Z[order[q] + c * ldz] = T(1);
        for (Int t = 0; t < rank; ++t) Z[order[t] + c * ldz] = W[t + q * ldw];
    }
}

// =============================================================================================
// Modified Huang
// =============================================================================================
// WHEN IS THE SECOND PROJECTION NEEDED?
// One projection leaves along Q an error of about eps ||v||, plus what comes from the vectors of Q not being exactly
// orthogonal.  The usual rule repeats it when what remains is much shorter than v.  Alone it is not enough: when every
// column loses a little less than the limit the errors build up from one column to the next (in a test with 400 columns
// the loss of orthogonality reached 3e-10).  So the loss is also measured.  The exact ||Q^T y|| would cost as much as half
// a projection.  Instead we keep a few sums  z = +-q_1 +-q_2 ...  with random signs:  y^T z = sum +-(q_t^T y)  has the
// size of ||Q^T y||, and costs one inner product.  One sum can be small by chance, four together hardly ever.
constexpr double kShorter = 0.5;
template <class T>
class Probe {
public:
    explicit Probe(Int p) : p_(p), z_(count(p, kSums), T()) {}
    void add(const T* q) {
        for (Int s = 0; s < kSums; ++s) {
            state_ = state_ * 6364136223846793005u + 1442695040888963407u;   // Knuth's generator: the same signs every time
            T* z = z_.data() + s * p_;
            if (state_ >> 63) for (Int i = 0; i < p_; ++i) z[i] += q[i];
            else for (Int i = 0; i < p_; ++i) z[i] -= q[i];
        }
        ++k_;
    }
    // Is y, of norm ny, orthogonal enough?  The second term is the rounding error of the test itself.
    bool orthogonal(const T* y, double ny) const {
        const double limit = (Precision<Real<T>>::loss + Precision<Real<T>>::unit * std::sqrt(double(k_))) * ny;
        for (Int s = 0; s < kSums; ++s)
            if (!(std::abs(inner(z_.data() + s * p_, y, p_)) <= limit)) return false;
        return true;
    }

private:
    static constexpr Int kSums = 4;
    Int p_, k_ = 0;
    std::uint64_t state_ = 1;
    std::vector<T> z_;
};

// The columns of V are taken in their order, except those that wait (see defer_huang).  With wait = false none waits: for an
// order that was already chosen, where a column that waited would let the columns after it be judged before the basis is whole.
template <class T>
static HuangOf<T> huang_in_order(Int p, Int q, const T* V, Int ldv, double dep_tol, bool wait = true) {
    HuangOf<T> f;
    f.p = p, f.q = q;
    const Int cap = std::min(p, q);
    f.ldr = std::max<Int>(1, cap);
    f.Q.resize(count(p, cap));
    f.R.assign(count(f.ldr, q), T());
    const Int ldq = std::max<Int>(1, p);
    T* Q = f.Q.data();
    std::vector<T> Y(count(p, std::min(kBlock, q))), Y2(Y.size()), c, G(count(f.ldr, std::min(kBlock, q)));

    Probe<T> probe(p);
    std::vector<Int> todo(static_cast<std::size_t>(q)), waiting;
    std::iota(todo.begin(), todo.end(), Int(0));
    for (double defer : Precision<Real<T>>::defer_huang) {
        if (!wait) defer = 0;
        for (Int first = 0; first < Int(todo.size()); first += kBlock) {
            const Int nb = std::min(kBlock, Int(todo.size()) - first), r0 = f.rank;
            const Int* col = &todo[first];              // the columns of this block
            for (Int j = 0; j < nb; ++j) {
                std::copy_n(V + col[j] * ldv, p, Y.data() + j * p);
                std::fill_n(f.R.data() + col[j] * f.ldr, f.ldr, T());   // it may have waited: start again
            }

            // The Abaffian I - Q Q^T of the previous blocks, a second time (reprojection) only where it is needed.
            std::vector<Int> again(static_cast<std::size_t>(r0 > 0 ? nb : 0));
            std::iota(again.begin(), again.end(), Int(0));
            for (int pass = 0; pass < 2 && !again.empty(); ++pass) {
                const Int na = Int(again.size());
                T* Z = Y.data();                   // the columns to project, contiguous
                if (na < nb) {
                    Z = Y2.data();
                    for (Int a = 0; a < na; ++a) std::copy_n(Y.data() + again[a] * p, p, Z + a * p);
                }
                gemm(true, r0, na, p, 1.0, Q, ldq, Z, ldq, 0.0, G.data(), f.ldr);
                gemm(false, p, na, r0, -1.0, Q, ldq, G.data(), f.ldr, 1.0, Z, ldq);
                std::vector<Int> shorter;
                for (Int a = 0; a < na; ++a) {
                    const Int j = again[a];
                    if (na < nb) std::copy_n(Z + a * p, p, Y.data() + j * p);
                    T* R = f.R.data() + col[j] * f.ldr;
                    for (Int t = 0; t < r0; ++t) R[t] += G[t + a * f.ldr];
                    if (pass > 0) continue;
                    const double nz = norm(Z + a * p, p);
                    if (nz < kShorter * norm(V + col[j] * ldv, p) || !probe.orthogonal(Z + a * p, nz)) shorter.push_back(j);
                }
                again.swap(shorter);
            }
            // Inside the block, one vector at a time.
            for (Int j = 0; j < nb; ++j) {
                T* y = Y.data() + j * p;
                T* R = f.R.data() + col[j] * f.ldr;
                const double nv = norm(V + col[j] * ldv, p);
                double before = norm(y, p);
                auto project = [&](Int from) {          // classical Gram-Schmidt: two matrix-vector products
                    const Int k = f.rank - from;
                    c.assign(static_cast<std::size_t>(k), T());
                    project_coefficients(Q + from * ldq, p, k, ldq, y, c.data());
                    project_subtract(Q + from * ldq, p, k, ldq, c.data(), y);
                    for (Int t = 0; t < k; ++t) R[from + t] += c[t];
                };
                project(r0);
                double ny = norm(y, p);
                // If the vector became much shorter, its rounding errors became relatively larger, also along
                // the vectors of the previous blocks: repeat with all of them until the length settles.
                for (int pass = 0; pass < 3 && ny > dep_tol * nv && (ny < 0.5 * before || !probe.orthogonal(y, ny)); ++pass) {
                    before = ny;
                    project(0);
                    ny = norm(y, p);
                }
                if (f.rank == p || ny <= dep_tol * std::max(nv, Precision<Real<T>>::tiny)) {
                    f.dependent.push_back(col[j]);
                    continue;
                }
                if (ny <= defer * nv) {
                    waiting.push_back(col[j]);
                    continue;
                }
                R[f.rank] = T(static_cast<Real<T>>(ny));
                for (Int i = 0; i < p; ++i) Q[i + f.rank * ldq] = divide(y[i], ny);
                probe.add(Q + f.rank * ldq);
                f.columns.push_back(col[j]);
                ++f.rank;
            }
        }
        todo.swap(waiting);
        waiting.clear();
    }
    std::sort(f.dependent.begin(), f.dependent.end());
    return f;
}

// WHEN IS THE CHOICE OF THE BASIS BAD?
// Each vector can have a good part orthogonal to the previous ones and yet all together be almost dependent (Kahan's
// matrix is the classical example; the first rows of a staircase are a common one).  When other vectors are combinations
// of the chosen ones, such a basis spoils them: a solution of minimum norm computed from it can be far from right or be
// refused as incompatible, and rounding errors can pass for a new direction.
//
// An estimate from above of the smallest singular value of the triangle of the chosen columns, scaled to norm 1: one step
// of inverse iteration, from a right-hand side of modulus 1 chosen so that the solution of T^H u = s grows.
template <class T>
static double basis_margin(const HuangOf<T>& f, const T* V, Int ldv) {
    const Int r = f.rank;
    if (r == 0) return 1.0;
    std::vector<double> size(static_cast<std::size_t>(r));
    for (Int t = 0; t < r; ++t) size[t] = norm(V + f.columns[t] * ldv, f.p);
    std::vector<T> u(static_cast<std::size_t>(r));
    const auto column = [&](Int t) { return f.R.data() + f.columns[t] * f.ldr; };
    for (Int t = 0; t < r; ++t) {                       // T^H u = s, with s of modulus 1
        const T* R = column(t);
        const T sum = divide(inner(R, u.data(), t), size[t]);
        const double a = std::sqrt(square(sum));
        const T s = a > 0 ? divide(sum, a) : T(1);       // the phase of the sum
        u[t] = divide(-(sum + s), std::abs(R[t]) / size[t]);
        if (!(std::sqrt(square(u[t])) < 1e30)) return 0;
    }
    const double nu = norm(u.data(), r);
    for (Int t = r; t-- > 0;) {                          // T v = u, in the place of u
        T w = u[t];
        for (Int k = t + 1; k < r; ++k) w -= mul(column(k)[t], divide(u[k], size[k]));
        u[t] = divide(w, std::abs(column(t)[t]) / size[t]);
        if (!(std::sqrt(square(u[t])) < 1e30)) return 0;
    }
    return nu / norm(u.data(), r);
}

// The order of Gram-Schmidt with column pivoting: each time the column with the largest part, relative to its length,
// orthogonal to those already taken.  Columns that are left with nothing (<= dep_tol) keep their order, at the end.
// The lengths are updated from the coefficients, and computed again when the subtraction has cancelled most of their
// digits (as in the pivoted QR of LAPACK).  O(p q rank) operations.
template <class T>
static std::vector<Int> pivoted_order(Int p, Int q, const T* V, Int ldv, double dep_tol) {
    std::vector<T> W(count(p, q));
    std::vector<double> length(static_cast<std::size_t>(q)), computed(static_cast<std::size_t>(q));
    for (Int j = 0; j < q; ++j) {
        const double nv = norm(V + j * ldv, p);
        for (Int i = 0; i < p; ++i) W[i + j * p] = nv > 0 ? divide(V[i + j * ldv], nv) : T();
        length[j] = computed[j] = nv > 0 ? 1.0 : 0.0;
    }
    std::vector<Int> order(static_cast<std::size_t>(q));
    std::iota(order.begin(), order.end(), Int(0));
    const double doubtful = std::sqrt(double(std::numeric_limits<Real<T>>::epsilon()));
    Int taken = 0;
    for (; taken < std::min(p, q); ++taken) {
        const Int best = Int(std::max_element(length.begin() + taken, length.end()) - length.begin());
        if (best != taken) {
            std::swap(order[taken], order[best]);
            std::swap(length[taken], length[best]);
            std::swap(computed[taken], computed[best]);
            std::swap_ranges(W.data() + taken * p, W.data() + (taken + 1) * p, W.data() + best * p);
        }
        T* y = W.data() + taken * p;
        const double ny = norm(y, p);
        if (!(ny > dep_tol)) break;
        for (Int i = 0; i < p; ++i) y[i] = divide(y[i], ny);
        for (Int col = taken + 1; col < q; ++col) {            // the columns not yet taken lose their part along y
            T* z = W.data() + col * p;
            const T c = inner(y, z, p);
            for (Int i = 0; i < p; ++i) z[i] -= mul(y[i], c);
            if (length[col] == 0) continue;
            const double part = square(c) / (length[col] * length[col]);
            double left = length[col] * std::sqrt(std::max(0.0, 1.0 - part));
            if (left <= doubtful * computed[col]) left = computed[col] = norm(z, p);
            length[col] = left;
        }
    }
    std::sort(order.begin() + taken, order.end());
    return order;
}

// The factorization in the natural order, which costs least and is nearly always good; when its basis is suspect, once
// more in the pivoted order.  Numbers of columns in the result are those of V.
template <class T>
HuangOf<T> huang_factor(Int p, Int q, const T* V, Int ldv, double dep_tol) {
    HuangOf<T> f = huang_in_order(p, q, V, ldv, dep_tol);
    const double limit = f.dependent.empty() ? Precision<Real<T>>::suspect_full : Precision<Real<T>>::suspect_dependent;
    if (q < 2 || basis_margin(f, V, ldv) >= limit) return f;

    const std::vector<Int> order = pivoted_order(p, q, V, ldv, dep_tol);
    std::vector<T> W(count(p, q));
    for (Int j = 0; j < q; ++j) std::copy_n(V + order[j] * ldv, p, W.data() + j * p);
    const HuangOf<T> g = huang_in_order(p, q, W.data(), std::max<Int>(1, p), dep_tol, false);
    f.rank = g.rank, f.ldr = g.ldr, f.Q = g.Q;
    for (Int j = 0; j < q; ++j) std::copy_n(g.R.data() + j * g.ldr, g.ldr, f.R.data() + order[j] * f.ldr);
    f.columns.clear(), f.dependent.clear();
    for (Int j : g.columns) f.columns.push_back(order[j]);
    for (Int j : g.dependent) f.dependent.push_back(order[j]);
    std::sort(f.dependent.begin(), f.dependent.end());
    return f;
}

// A = V^H = R^H Q^H, so A x = b becomes  L t = b  with L = R^H lower triangular on the independent
// equations, and the minimum-norm solution is x = Q t.  t_k is the step length of Huang's method.
template <class T>
void huang_min_norm(const HuangOf<T>& f, Int nrhs, const T* B, Int ldb, T* X, Int ldx) {
    const Int ldt = std::max<Int>(1, f.rank);
    std::vector<T> t(count(ldt, nrhs));
    for (Int c = 0; c < nrhs; ++c)
        for (Int k = 0; k < f.rank; ++k) {
            const T* l = f.R.data() + f.columns[k] * f.ldr;
            t[k + c * ldt] = (B[f.columns[k] + c * ldb] - inner(l, t.data() + c * ldt, k)) / l[k];
        }
    gemm(false, f.p, nrhs, f.rank, 1.0, f.Q.data(), std::max<Int>(1, f.p), t.data(), ldt, 0.0, X, ldx);
}

template <class T>
Int least_squares(Int m, Int n, Int nrhs, const T* A, Int lda, const T* B, Int ldb,
                  double dep_tol, T* X, Int ldx) {
    const HuangOf<T> f = huang_factor(m, n, A, lda, dep_tol);
    const Int r = f.rank, ldc = std::max<Int>(1, r);
    std::vector<T> c(count(ldc, nrhs));                      // Q^H B: the coordinates of the projection of B
    gemm(true, r, nrhs, m, 1.0, f.Q.data(), std::max<Int>(1, m), B, ldb, 0.0, c.data(), ldc);
    // Once more on what remains of B: it removes the effect of the small loss of orthogonality of Q.
    std::vector<T> rest(count(m, nrhs));
    for (Int k = 0; k < nrhs; ++k) std::copy_n(B + k * ldb, m, rest.data() + k * m);
    gemm(false, m, nrhs, r, -1.0, f.Q.data(), std::max<Int>(1, m), c.data(), ldc, 1.0, rest.data(), std::max<Int>(1, m));
    gemm(true, r, nrhs, m, 1.0, f.Q.data(), std::max<Int>(1, m), rest.data(), std::max<Int>(1, m), 1.0, c.data(), ldc);
    if (r == n) {          // R, with its columns in the order of f.columns, is square and triangular
        for (Int k = 0; k < nrhs; ++k) {
            T* y = c.data() + k * ldc;
            for (Int j = n; j-- > 0;) {             // back substitution, by columns
                const T* Rj = f.R.data() + f.columns[j] * f.ldr;
                y[j] /= Rj[j];
                for (Int i = 0; i < j; ++i) y[i] -= mul(Rj[i], y[j]);
                X[f.columns[j] + k * ldx] = y[j];
            }
        }
        return r;
    }
    // R x = c has full row rank and infinitely many solutions: take the one of minimum norm.  The rank
    // has already been decided, hence the tolerance 0.
    const std::vector<T> Rt = transposed(r, n, f.R.data(), f.ldr);
    huang_min_norm(huang_factor(n, r, Rt.data(), std::max<Int>(1, n), 0.0), nrhs, c.data(), ldc, X, ldx);
    return r;
}

// With M = A (m >= n) or M = A^T (m < n), M = Q R, both problems are the square system
//        r + M x = b ,   M^T r = c            (m >= n: c = 0, x is wanted;  m < n: b = 0, r is wanted)
// and its corrections, for the residuals f and g of the two equations, are
//        h = R^{-T} g ,  y = Q^T f - h ,  dx = R^{-1} y ,  dr = f - Q y .
Refined least_squares_refined(Int m, Int n, Int nrhs, const double* A, Int lda, const double* B, Int ldb,
                              double dep_tol, double* X, Int ldx) {
    const bool tall = m >= n;
    const Int p = std::max(m, n), q = std::min(m, n);
    Array M = tall ? Array(count(m, n)) : transposed(m, n, A, lda);
    if (tall)
        for (Int j = 0; j < n; ++j) std::copy_n(A + j * lda, m, M.data() + j * m);
    // The columns of M (unknowns if m >= n, equations otherwise) are multiplied by powers of 2.
    Array scale(static_cast<std::size_t>(q));
    for (Int j = 0; j < q; ++j) {
        scale[j] = absla::detail::scale_to_one(norm(M.data() + j * p, p));
        for (Int i = 0; i < p; ++i) M[i + j * p] *= scale[j];
    }
    const double tol = dep_tol >= 0 ? dep_tol : absla::resolve_tol(absla::auto_tol, p, q);
    const Huang F = huang_factor(p, q, M.data(), std::max<Int>(1, p), tol);
    Refined out;
    out.rank = F.rank;
    if (F.rank < q) return out;
    out.converged.assign(static_cast<std::size_t>(nrhs), 1);
    out.change.assign(static_cast<std::size_t>(nrhs), 0.0);

    const auto column = [&](Int t) { return F.R.data() + F.columns[t] * F.ldr; };   // t-th column of the triangle
    absla::Vector b(p), c(q), x(q), r(p), f(p), g(q), dx(q), dr(p), h(q), y(q);
    const auto solve = [&](const absla::Vector& f0, const absla::Vector& g0) {
        for (Int t = 0; t < q; ++t) h[t] = (g0[F.columns[t]] - dot(column(t), h.data(), t)) / column(t)[t];
        dr = f0;
        gemm(true, q, 1, p, 1.0, F.Q.data(), std::max<Int>(1, p), dr.data(), std::max<Int>(1, p), 0.0, y.data(),
             std::max<Int>(1, q));
        for (Int t = 0; t < q; ++t) y[t] -= h[t];
        gemm(false, p, 1, q, -1.0, F.Q.data(), std::max<Int>(1, p), y.data(), std::max<Int>(1, q), 1.0, dr.data(),
             std::max<Int>(1, p));
        for (Int t = q; t-- > 0;) {
            const double d = y[t] / column(t)[t];
            for (Int i = 0; i < t; ++i) y[i] -= column(t)[i] * d;
            dx[F.columns[t]] = d;
        }
    };
    std::vector<absla::detail::TwofoldSum> s(static_cast<std::size_t>(p));
    const absla::RefinedOptions opt;

    // Columns of very different sizes: see "Least squares with columns of very different sizes" in iterative_refinement.hpp.
    // xl, rl are the second parts of x, r; `error` bounds the error of dx.
    const bool careful = tall && absla::detail::hidden_unknowns(scale);
    std::vector<absla::detail::MeasuredSum> sc(careful ? static_cast<std::size_t>(p) : 0);
    absla::Vector xl, rl, ef, eg;
    const absla::detail::HiddenError error = [&] {
        absla::Vector W(careful ? count(p, q) : 0);        // the rows of R^{-1} Q^T, by back substitution
        for (Int t = careful ? q : 0; t-- > 0;) {
            double* w = W.data() + F.columns[t] * p;
            std::copy_n(F.Q.data() + t * p, p, w);
            for (Int k = t + 1; k < q; ++k) {
                const double* later = W.data() + F.columns[k] * p;
                const double c = column(k)[t];
                for (Int i = 0; i < p; ++i) w[i] -= c * later[i];
            }
            for (Int i = 0; i < p; ++i) w[i] /= column(t)[t];
        }
        return absla::detail::HiddenError(careful ? q : 0, p, std::move(W), (q + 10) * std::numeric_limits<double>::epsilon());
    }();
    const auto careful_residuals = [&] {                   // f, g and the bounds ef, eg of their errors
        for (Int i = 0; i < p; ++i) sc[i] = {}, sc[i].add(b[i]), sc[i].add(-r[i]), sc[i].add(-rl[i]);
        for (Int j = 0; j < q; ++j) {
            absla::detail::MeasuredSum t;
            const double* a = M.data() + j * p;
            for (Int i = 0; i < p; ++i) {
                sc[i].add_product(-a[i], x[j]), sc[i].add_product(-a[i], xl[j]);
                t.add_product(-a[i], r[i]), t.add_product(-a[i], rl[i]);
            }
            g[j] = t.result(), eg[j] = t.bound();
        }
        for (Int i = 0; i < p; ++i) f[i] = sc[i].result(), ef[i] = sc[i].bound();
    };
    for (Int k = 0; k < nrhs; ++k) {
        const double* bk = B + k * ldb;
        const double unit = tall ? absla::detail::scale_to_one(norm(bk, m)) : 1.0;
        if (tall) for (Int i = 0; i < p; ++i) b[i] = bk[i] * unit;
        else for (Int j = 0; j < q; ++j) c[j] = bk[j] * scale[j];
        solve(b, c);
        x = dx, r = dr;
        if (careful) xl.assign(q, 0.0), rl.assign(p, 0.0), ef.assign(p, 0.0), eg.assign(q, 0.0);
        absla::Vector changes;
        std::size_t iterations = 0;
        out.converged[k] = absla::detail::refine_loop(opt, changes, iterations, [&] {
            if (careful) {
                careful_residuals();
                solve(f, g);
                return absla::detail::relative_change(dx, x, scale, error(f, ef, g, eg));
            }
            for (Int i = 0; i < p; ++i) s[i] = {}, s[i].add(b[i]), s[i].add(-r[i]);
            for (Int j = 0; j < q; ++j) {
                absla::detail::TwofoldSum t;
                t.add(c[j]);
                const double* a = M.data() + j * p;
                for (Int i = 0; i < p; ++i) s[i].add_product(-a[i], x[j]), t.add_product(-a[i], r[i]);
                g[j] = t.result();
            }
            for (Int i = 0; i < p; ++i) f[i] = s[i].result();
            solve(f, g);
            return tall ? absla::detail::relative_change(dx, x, scale) : absla::detail::relative_change(dr, r);
        }, [&] {
            if (careful) {
                for (Int j = 0; j < q; ++j) absla::detail::TwoParts::add(x[j], xl[j], dx[j]);
                for (Int i = 0; i < p; ++i) absla::detail::TwoParts::add(r[i], rl[i], dr[i]);
                return;
            }
            for (Int j = 0; j < q; ++j) x[j] += dx[j];
            for (Int i = 0; i < p; ++i) r[i] += dr[i];
        });
        out.change[k] = changes.empty() ? 1.0 : changes[0];
        for (Int j = 0; j < n; ++j) X[j + k * ldx] = tall ? x[j] * scale[j] / unit : r[j];
    }
    return out;
}

template <class T>
bool compatible(const std::vector<Int>& rows, Int n, Int nrhs, const T* A, Int lda, const T* B,
                Int ldb, const T* X, Int ldx, double res_tol) {
    if (rows.empty() || nrhs == 0) return true;
    const Int k = Int(rows.size());
    std::vector<T> Ar(count(k, n)), E(count(k, nrhs));
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < k; ++i) Ar[i + j * k] = A[rows[i] + j * lda];
    // Each equation is divided by its norm, so that ||a_i|| ||x|| cannot overflow by itself.
    Array an = row_norms(k, n, Ar.data(), k);
    for (double& v : an) v = v > 0 ? v : 1.0;
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < k; ++i) Ar[i + j * k] = divide(Ar[i + j * k], an[i]);
    for (Int c = 0; c < nrhs; ++c)
        for (Int i = 0; i < k; ++i) E[i + c * k] = divide(B[rows[i] + c * ldb], an[i]);
    gemm(false, k, nrhs, n, 1.0, Ar.data(), k, X, ldx, -1.0, E.data(), k);
    for (Int c = 0; c < nrhs; ++c) {
        const double nx = norm(X + c * ldx, n);
        for (Int i = 0; i < k; ++i) {
            // A size that overflows would make every violation look small: such equations do not count as satisfied.
            const double size = std::abs(B[rows[i] + c * ldb]) / an[i] + nx;
            if (!std::isfinite(size) || !(std::abs(E[i + c * k]) <= res_tol * size)) return false;
        }
    }
    return true;
}

// The four versions.
#define ABSPACK_INSTANTIATE(T)                                                                                          \
    template struct LxOf<T>;                                                                                            \
    template std::vector<T> transposed(Int, Int, const T*, Int);                                                        \
    template LxOf<T> implicit_lx(Int, Int, Int, const T*, Int, const Same<T>*, Int, double, const double*, bool);       \
    template HuangOf<T> huang_factor(Int, Int, const T*, Int, double);                                                  \
    template void huang_min_norm(const HuangOf<T>&, Int, const T*, Int, T*, Int);                                       \
    template Int least_squares(Int, Int, Int, const T*, Int, const T*, Int, double, T*, Int);                           \
    template bool compatible(const std::vector<Int>&, Int, Int, const T*, Int, const T*, Int, const T*, Int, double);
ABSPACK_INSTANTIATE(float)
ABSPACK_INSTANTIATE(double)
ABSPACK_INSTANTIATE(std::complex<float>)
ABSPACK_INSTANTIATE(std::complex<double>)
#undef ABSPACK_INSTANTIATE

}  // namespace abspack
