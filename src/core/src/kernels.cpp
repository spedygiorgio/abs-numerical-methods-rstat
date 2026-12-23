// kernels.cpp - see kernels.hpp.
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "absla/iterative_refinement.hpp"
#include "absla/level2.hpp"

namespace abspack {
namespace {

constexpr Int kBlock = 32;   // equations processed together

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
                    const double* noise) {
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

    std::vector<Int> todo(static_cast<std::size_t>(m)), waiting;
    std::iota(todo.begin(), todo.end(), Int(0));
    for (double defer : Precision<Real<T>>::defer_lx) {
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
                if (e == nfree || part <= dep_tol * whole || (noise && part <= noise[eq[j]])) {
                    r.dependent_rows.push_back(eq[j]);
                    continue;
                }
                if (part <= defer * whole) {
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

template <class T>
HuangOf<T> huang_factor(Int p, Int q, const T* V, Int ldv, double dep_tol) {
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
    for (Int k = 0; k < nrhs; ++k) {
        const double* bk = B + k * ldb;
        const double unit = tall ? absla::detail::scale_to_one(norm(bk, m)) : 1.0;
        if (tall) for (Int i = 0; i < p; ++i) b[i] = bk[i] * unit;
        else for (Int j = 0; j < q; ++j) c[j] = bk[j] * scale[j];
        solve(b, c);
        x = dx, r = dr;
        const absla::Vector& wanted = tall ? x : r;
        absla::Vector changes;
        std::size_t iterations = 0;
        out.converged[k] = absla::detail::refine_loop(opt, wanted, changes, iterations, [&] {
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
            return absla::norm(tall ? dx : dr);
        }, [&] {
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
    template LxOf<T> implicit_lx(Int, Int, Int, const T*, Int, const Same<T>*, Int, double, const double*);             \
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
