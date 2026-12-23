// kernels.cpp - see kernels.hpp.
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "absla/iterative_refinement.hpp"

namespace abspack {
namespace {

constexpr Int kBlock = 32;   // equations processed together

// Number of elements r*c as a size, refusing products that overflow.
std::size_t count(Int r, Int c) {
    if (r > 0 && c > std::numeric_limits<Int>::max() / 8 / r) throw std::length_error("matrix too large");
    return static_cast<std::size_t>(r * c);
}

double dot(const double* a, const double* b, Int n) {
    double s = 0;
    for (Int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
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
// The norms of the rows of A (m x n), reading A by columns.
Array row_norms(Int m, Int n, const double* A, Int lda) {
    Array v(static_cast<std::size_t>(m), 0.0), row(static_cast<std::size_t>(n));
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) v[i] += A[i + j * lda] * A[i + j * lda];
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
double default_dep_tol(double tol) { return tol >= 0 ? tol : 1e-11; }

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
constexpr double kDeferLx[] = {0.3, 0.1, 1e-2, 1e-4, 1e-6, 0.0};   // 0: the last time only dep_tol counts
constexpr double kDeferHuang[] = {1e-2, 1e-4, 1e-6, 0.0};
double default_res_tol(double tol) { return tol >= 0 ? tol : 1e-8; }

Array transposed(Int m, Int n, const double* A, Int lda) {
    Array T(count(n, m));
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < m; ++i) T[j + i * n] = A[i + j * lda];
    return T;
}

// =============================================================================================
// Implicit LX
// =============================================================================================
// One panel handles the equations i0 .. i0+nb-1.  T is the number of pivots found before it.
//   1. S = (panel of A and -B on the free columns) + (panel of A on the pivots) W        [product]
//      S(j,q) = a_j^T z_q  is the vector s = H a of all the equations of the panel, for the Abaffian
//      at the BEGINNING of the panel.
//   2. The equations are processed one by one inside S.  The e steps done so far in the panel replace
//      every null vector z_q by  z_q - sum_l F(l,q) z_{pivot l}, where F (e x free columns) is built
//      here with the usual ABS update.  Hence the true s of equation j is S(j,q) - sum_l S(j,l) F(l,q).
//   3. The replacement is applied to the whole W at once                                   [product]
//        W(0:T, free) -= W(0:T, new pivots) F ,    W(T:T+e, free) = -F .
// A column chosen as pivot is swapped to the front of the free ones, so all blocks are contiguous.
Lx implicit_lx(Int m, Int n, Int nrhs, const double* A, Int lda, const double* B, Int ldb, double dep_tol,
               const double* noise) {
    Lx r;
    r.m = m, r.n = n, r.nrhs = nrhs;
    const Int cap = std::min(m, n), ncol = n + nrhs;
    r.ldw = std::max<Int>(1, cap);
    r.W.assign(count(r.ldw, ncol), 0.0);
    r.order.resize(static_cast<std::size_t>(n));
    std::iota(r.order.begin(), r.order.end(), Int(0));
    double* W = r.W.data();
    const Int ldw = r.ldw;

    const Array row_norm = row_norms(m, n, A, lda);

    const Int nbmax = std::min(kBlock, std::max<Int>(m, 1));
    Array S(count(nbmax, ncol)), F(count(nbmax, ncol)), Ap(count(nbmax, r.ldw));
    Array s(static_cast<std::size_t>(ncol));

    std::vector<Int> todo(static_cast<std::size_t>(m)), waiting;
    std::iota(todo.begin(), todo.end(), Int(0));
    for (double defer : kDeferLx) {
        for (Int i0 = 0; i0 < Int(todo.size()); i0 += nbmax) {
            const Int nb = std::min(nbmax, Int(todo.size()) - i0), T = r.rank;
            const Int* eq = &todo[i0];                  // the equations of this panel
            if (T == n) {                               // every other equation is dependent
                r.dependent_rows.insert(r.dependent_rows.end(), todo.begin() + i0, todo.end());
                break;
            }
            const Int nfree = n - T, nact = ncol - T;   // active columns: free unknowns, then right-hand sides

            // ---- 1. the vectors s of the whole panel ----
            for (Int t = 0; t < T; ++t)
                for (Int j = 0; j < nb; ++j) Ap[j + t * nbmax] = A[eq[j] + r.order[t] * lda];
            for (Int q = 0; q < nfree; ++q)
                for (Int j = 0; j < nb; ++j) S[j + q * nbmax] = A[eq[j] + r.order[T + q] * lda];
            for (Int c = 0; c < nrhs; ++c)
                for (Int j = 0; j < nb; ++j) S[j + (nfree + c) * nbmax] = -B[eq[j] + c * ldb];
            gemm(false, nb, nact, T, 1.0, Ap.data(), nbmax, W + T * ldw, ldw, 1.0, S.data(), nbmax);

            // ---- 2. the equations one at a time ----
            Int e = 0;                                  // pivots found in this panel
            for (Int j = 0; j < nb; ++j) {
                Array coef(static_cast<std::size_t>(e));
                for (Int l = 0; l < e; ++l) coef[l] = S[j + l * nbmax];
                double largest = -1;
                Int k = e;
                for (Int q = e; q < nact; ++q) {
                    s[q] = S[j + q * nbmax] - dot(coef.data(), &F[q * nbmax], e);
                    if (q >= nfree) continue;           // a right-hand side is never a pivot
                    if (std::fabs(s[q]) > largest) largest = std::fabs(s[q]), k = q;
                }
                // Whether the dependent equations are satisfied is checked at the end (compatible()).
                const double part = e == nfree ? 0.0 : norm(&s[e], nfree - e), whole = std::max(row_norm[eq[j]], 1e-300);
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
                    std::swap_ranges(W + (T + k) * ldw, W + (T + k) * ldw + T, W + (T + e) * ldw);
                    std::swap(s[k], s[e]);
                    std::swap(r.order[T + k], r.order[T + e]);
                }
                const double* pivot_column = &F[e * nbmax];
                for (Int q = e + 1; q < nact; ++q) {
                    const double f = s[q] / s[e];
                    double* Fq = &F[q * nbmax];
                    for (Int l = 0; l < e; ++l) Fq[l] -= pivot_column[l] * f;
                    Fq[e] = f;
                }
                r.rows.push_back(eq[j]);
                ++e;
            }

            // ---- 3. apply the steps of the panel to the compact Abaffian and to the solutions ----
            gemm(false, T, nact - e, e, -1.0, W + T * ldw, ldw, F.data() + e * nbmax, nbmax, 1.0,
                 W + (T + e) * ldw, ldw);
            for (Int q = e; q < nact; ++q)
                for (Int l = 0; l < e; ++l) W[T + l + (T + q) * ldw] = -F[l + q * nbmax];
            r.rank += e;
        }
        todo.swap(waiting);
        waiting.clear();
    }
    std::sort(r.dependent_rows.begin(), r.dependent_rows.end());
    return r;
}

void Lx::solution(double* X, Int ldx) const {
    for (Int c = 0; c < nrhs; ++c) {
        std::fill(X + c * ldx, X + c * ldx + n, 0.0);
        for (Int t = 0; t < rank; ++t) X[order[t] + c * ldx] = W[t + (n + c) * ldw];
    }
}

void Lx::null_space(double* Z, Int ldz) const {
    std::vector<Int> position(static_cast<std::size_t>(n - rank));
    std::iota(position.begin(), position.end(), rank);
    std::sort(position.begin(), position.end(), [&](Int a, Int b) { return order[a] < order[b]; });
    for (Int c = 0; c < n - rank; ++c) {
        const Int q = position[c];
        std::fill(Z + c * ldz, Z + c * ldz + n, 0.0);
        Z[order[q] + c * ldz] = 1.0;
        for (Int t = 0; t < rank; ++t) Z[order[t] + c * ldz] = W[t + q * ldw];
    }
}

// =============================================================================================
// Modified Huang
// =============================================================================================
Huang huang_factor(Int p, Int q, const double* V, Int ldv, double dep_tol) {
    Huang f;
    f.p = p, f.q = q;
    const Int cap = std::min(p, q);
    f.ldr = std::max<Int>(1, cap);
    f.Q.resize(count(p, cap));
    f.R.assign(count(f.ldr, q), 0.0);
    const Int ldq = std::max<Int>(1, p);
    double* Q = f.Q.data();
    Array Y(count(p, std::min(kBlock, q))), G(count(f.ldr, std::min(kBlock, q)));

    std::vector<Int> todo(static_cast<std::size_t>(q)), waiting;
    std::iota(todo.begin(), todo.end(), Int(0));
    for (double defer : kDeferHuang) {
        for (Int first = 0; first < Int(todo.size()); first += kBlock) {
            const Int nb = std::min(kBlock, Int(todo.size()) - first), r0 = f.rank;
            const Int* col = &todo[first];              // the columns of this block
            for (Int j = 0; j < nb; ++j) {
                std::copy_n(V + col[j] * ldv, p, Y.data() + j * p);
                std::fill_n(f.R.data() + col[j] * f.ldr, f.ldr, 0.0);   // it may have waited: start again
            }

            // The Abaffian I - Q Q^T of the previous blocks, applied twice (reprojection).
            for (int pass = 0; pass < 2 && r0 > 0; ++pass) {
                gemm(true, r0, nb, p, 1.0, Q, ldq, Y.data(), ldq, 0.0, G.data(), f.ldr);
                gemm(false, p, nb, r0, -1.0, Q, ldq, G.data(), f.ldr, 1.0, Y.data(), ldq);
                for (Int j = 0; j < nb; ++j)
                    for (Int t = 0; t < r0; ++t) f.R[t + col[j] * f.ldr] += G[t + j * f.ldr];
            }
            // Inside the block, one vector at a time.
            for (Int j = 0; j < nb; ++j) {
                double* y = Y.data() + j * p;
                double* R = f.R.data() + col[j] * f.ldr;
                const double nv = norm(V + col[j] * ldv, p);
                double before = norm(y, p);
                auto project = [&](Int from) {
                    for (Int t = from; t < f.rank; ++t) {
                        const double c = dot(Q + t * ldq, y, p);
                        R[t] += c;
                        for (Int i = 0; i < p; ++i) y[i] -= c * Q[i + t * ldq];
                    }
                };
                project(r0);
                double ny = norm(y, p);
                // If the vector became much shorter, its rounding errors became relatively larger, also along
                // the vectors of the previous blocks: repeat with all of them until the length settles.
                for (int pass = 0; pass < 3 && ny < 0.5 * before && ny > dep_tol * nv; ++pass) {
                    before = ny;
                    project(0);
                    ny = norm(y, p);
                }
                if (f.rank == p || ny <= dep_tol * std::max(nv, 1e-300)) {
                    f.dependent.push_back(col[j]);
                    continue;
                }
                if (ny <= defer * nv) {
                    waiting.push_back(col[j]);
                    continue;
                }
                R[f.rank] = ny;
                for (Int i = 0; i < p; ++i) Q[i + f.rank * ldq] = y[i] / ny;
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

// A = V^T = R^T Q^T, so A x = b becomes  L t = b  with L = R^T lower triangular on the independent
// equations, and the minimum-norm solution is x = Q t.  t_k is the step length of Huang's method.
void huang_min_norm(const Huang& f, Int nrhs, const double* B, Int ldb, double* X, Int ldx) {
    const Int ldt = std::max<Int>(1, f.rank);
    Array t(count(ldt, nrhs));
    for (Int c = 0; c < nrhs; ++c)
        for (Int k = 0; k < f.rank; ++k) {
            const double* l = f.R.data() + f.columns[k] * f.ldr;
            t[k + c * ldt] = (B[f.columns[k] + c * ldb] - dot(l, t.data() + c * ldt, k)) / l[k];
        }
    gemm(false, f.p, nrhs, f.rank, 1.0, f.Q.data(), std::max<Int>(1, f.p), t.data(), ldt, 0.0, X, ldx);
}

Int least_squares(Int m, Int n, Int nrhs, const double* A, Int lda, const double* B, Int ldb,
                  double dep_tol, double* X, Int ldx) {
    const Huang f = huang_factor(m, n, A, lda, dep_tol);
    const Int r = f.rank, ldc = std::max<Int>(1, r);
    Array c(count(ldc, nrhs));                      // Q^T B: the coordinates of the projection of B
    gemm(true, r, nrhs, m, 1.0, f.Q.data(), std::max<Int>(1, m), B, ldb, 0.0, c.data(), ldc);
    if (r == n) {          // R, with its columns in the order of f.columns, is square and triangular
        for (Int k = 0; k < nrhs; ++k) {
            double* y = c.data() + k * ldc;
            for (Int j = n; j-- > 0;) {             // back substitution, by columns
                const double* Rj = f.R.data() + f.columns[j] * f.ldr;
                y[j] /= Rj[j];
                for (Int i = 0; i < j; ++i) y[i] -= Rj[i] * y[j];
                X[f.columns[j] + k * ldx] = y[j];
            }
        }
        return r;
    }
    // R x = c has full row rank and infinitely many solutions: take the one of minimum norm.  The rank
    // has already been decided, hence the tolerance 0.
    const Array Rt = transposed(r, n, f.R.data(), f.ldr);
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

bool compatible(const std::vector<Int>& rows, Int n, Int nrhs, const double* A, Int lda, const double* B,
                Int ldb, const double* X, Int ldx, double res_tol) {
    if (rows.empty() || nrhs == 0) return true;
    const Int k = Int(rows.size());
    Array Ar(count(k, n)), E(count(k, nrhs));
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < k; ++i) Ar[i + j * k] = A[rows[i] + j * lda];
    // Each equation is divided by its norm, so that ||a_i|| ||x|| cannot overflow by itself.
    Array an = row_norms(k, n, Ar.data(), k);
    for (double& v : an) v = v > 0 ? v : 1.0;
    for (Int j = 0; j < n; ++j)
        for (Int i = 0; i < k; ++i) Ar[i + j * k] /= an[i];
    for (Int c = 0; c < nrhs; ++c)
        for (Int i = 0; i < k; ++i) E[i + c * k] = B[rows[i] + c * ldb] / an[i];
    gemm(false, k, nrhs, n, 1.0, Ar.data(), k, X, ldx, -1.0, E.data(), k);
    for (Int c = 0; c < nrhs; ++c) {
        const double nx = norm(X + c * ldx, n);
        for (Int i = 0; i < k; ++i) {
            // A size that overflows would make every violation look small: such equations do not count as satisfied.
            const double size = std::fabs(B[rows[i] + c * ldb] / an[i]) + nx;
            if (!std::isfinite(size) || !(std::fabs(E[i + c * k]) <= res_tol * size)) return false;
        }
    }
    return true;
}

}  // namespace abspack
