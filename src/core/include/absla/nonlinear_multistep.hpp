// nonlinear_multistep.hpp - cheaper variants of the nonlinear ABS methods for F(x) = 0:
// MULTISTEP (block) methods and QUASI-NEWTON methods.
//
// Source: A. Galantai, E. Spedicato, "ABS methods for nonlinear systems of algebraic equations",
// University of Bergamo working paper 2007 (https://hdl.handle.net/10446/329), sections 5.1 and
// 5.3.  "N3", "N8" ... below are the algorithm numbers of that paper.
//
// ------------------------------------------------------------------------------------------------
// WHY
// ------------------------------------------------------------------------------------------------
// One sweep of the plain nonlinear ABS method (nonlinear.hpp) computes a whole Jacobian, row by
// row, and about n^3 multiplications of linear algebra.  Two classical ideas save most of that.
//
// 1) MULTISTEP (Shamanskii's idea, N3).  Do one ordinary sweep and REMEMBER the search
//    directions.  Then do t more sweeps with the same directions: they need only the values of
//    f_i (no derivatives) and O(n^2) work each.  Locally the order of convergence rises from 2
//    to t+2 per major iteration.  The equations may also be processed in BLOCKS of b at a time
//    (b = 1: one by one; b = n: one block, i.e. Newton for the first sweep).
//
//        sweep, for each block k:   P_k = H_k^T Z_k,  D_k = A_k(y_k) P_k
//                                   y_{k+1} = y_k - P_k D_k^{-1} f_k(y_k)
//                                   H_{k+1} = H_k - H_k A_k^T D_k^{-T} P_k^T
//        t times more:              y_{k+1} = y_k - P_k D_k^{-1} f_k(y_k)      (P_k, D_k kept)
//
//    Z_k selects the method: Z_k = A_k^T is Huang, Z_k = unit vectors chosen by pivoting is
//    implicit LU (Brown).
//
// 2) QUASI-NEWTON (N7, N8, N9 and their multistep forms N10, N11).  The Jacobian is computed only
//    ONCE, at x_0, and then corrected after every major iteration with Broyden's rank-one update
//        A_new = A + (Y - A s) s^T / (s^T s),      s = x_new - x,  Y = F(x_new) - F(x).
//    The ABS sweep uses the rows of A as they are, but evaluates f_i at the moving point y_i.
//      N8 (inverse form):  P = A^{-1}, kept up to date by Sherman-Morrison in O(n^2);
//                          y_{k+1} = y_k - f_k(y_k) p_k.
//      N9 (QR form):       A^T = Q R, updated in O(n^2) by Givens rotations;
//                          y_{k+1} = y_k - f_k(y_k) q_k / r_kk.   This is the Huang method.
//      N10 / N11:          the same with `sweeps` > 1 passes before each update.
//    N7 is the general form (a full ABS sweep with the fixed rows of A, O(n^3) per iteration);
//    with the Huang choice it gives exactly the iterates of N9, which the tests use as a check.
//    Setting QuasiNewtonOptions::moving = false evaluates every f_k at the same point, which
//    turns N8 / N9 into the classical Broyden method (inverse / QR form): the reference.
//
// Typos of the paper, read here as: N3 "u_k = sum_{j=1}^m" means j up to k; we use the Seidel
// choice u_k = y_k (every block differentiated at the current point) throughout.
// V (the scaling matrix) is the identity everywhere, as needed for the O(n^2) quasi-Newton forms.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <vector>

#include "matrix.hpp"
#include "nonlinear.hpp"

namespace absla {

// How the multistep method chooses Z_k.
enum class BlockChoice { Huang, ImplicitLU };

struct MultistepOptions {
    BlockChoice choice = BlockChoice::ImplicitLU;
    std::size_t block = 1;   // equations per block (b); clipped to n
    int extra_steps = 1;     // t: additional sweeps with frozen directions (0 = plain ABS)
};

// Which form of the quasi-Newton method.
enum class QuasiNewtonForm {
    InverseN8,   // N8 (sweeps = 1) / N10 (sweeps > 1)
    QRN9,        // N9 (sweeps = 1) / N11 (sweeps > 1)
    GeneralN7    // N7 with the Huang choice, full sweep, O(n^3): for checking
};

struct QuasiNewtonOptions {
    QuasiNewtonForm form = QuasiNewtonForm::InverseN8;
    int sweeps = 1;                  // passes over the equations before each Broyden update
    bool moving = true;              // false = all f_k at one point = classical Broyden
    bool restart_on_increase = false;  // not in the paper: recompute the Jacobian if ||F|| grows
};

namespace detail_nl {

// ---- dense LU with partial pivoting, for the small block systems and the initial inverse ----
struct DenseLu {
    Matrix M;
    std::vector<std::size_t> perm;
    bool factor(const Matrix& A, NonlinearStats& st) {
        M = A;
        const std::size_t n = M.rows;
        perm.resize(n);
        for (std::size_t i = 0; i < n; ++i) perm[i] = i;
        double scale = 0.0;
        for (double v : M.data) scale = std::max(scale, std::fabs(v));
        for (std::size_t k = 0; k < n; ++k) {
            std::size_t p = k;
            for (std::size_t r = k + 1; r < n; ++r)
                if (std::fabs(M(r, k)) > std::fabs(M(p, k))) p = r;
            if (!(std::fabs(M(p, k)) > 1e-15 * scale)) return false;
            if (p != k) {
                for (std::size_t c = 0; c < n; ++c) std::swap(M(k, c), M(p, c));
                std::swap(perm[k], perm[p]);
            }
            for (std::size_t r = k + 1; r < n; ++r) {
                M(r, k) /= M(k, k);
                for (std::size_t c = k + 1; c < n; ++c) M(r, c) -= M(r, k) * M(k, c);
            }
            st.multiplications += static_cast<long long>((n - k - 1) * (n - k));
        }
        return true;
    }
    Vector solve(const Vector& b, NonlinearStats& st) const {
        const std::size_t n = M.rows;
        Vector x(n);
        for (std::size_t i = 0; i < n; ++i) {
            double s = b[perm[i]];
            for (std::size_t j = 0; j < i; ++j) s -= M(i, j) * x[j];
            x[i] = s;
        }
        for (std::size_t i = n; i-- > 0;) {
            double s = x[i];
            for (std::size_t j = i + 1; j < n; ++j) s -= M(i, j) * x[j];
            x[i] = s / M(i, i);
        }
        st.multiplications += static_cast<long long>(n * n);
        return x;
    }
};

// ---- the common major-iteration driver (same stopping rules as solve_nonlinear) ------------
// step(x, Fx) advances x in place; Fx is F at the incoming x.  It returns false on breakdown.
// after(xold, Fold, x, Fx) lets the quasi-Newton methods update their matrix.
template <class Step, class After>
NonlinearResult drive(Evaluator& ev, Vector x, const NonlinearOptions& opt, bool keep, Step step, After after) {
    NonlinearResult res;
    auto t0 = std::chrono::steady_clock::now();
    Vector Fx = ev.F(x);
    double fn = inf_norm(Fx);
    res.history.push_back(fn);
    if (keep) res.iterates.push_back(x);
    res.x = x;
    res.fnorm = fn;
    int since_best = 0;
    auto finish = [&](NonlinearStop s) {
        res.stop = s;
        res.converged = (s == NonlinearStop::Residual);
        res.stats = ev.st;
        res.stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    };
    if (fn <= opt.eps_f) return finish(NonlinearStop::Residual);
    for (int it = 1; it <= opt.max_iter; ++it) {
        Vector xold = x, Fold = Fx;
        bool ok = step(x, Fx);
        ev.st.iterations = it;
        if (!ok) return finish(NonlinearStop::Breakdown);
        Fx = ev.F(x);
        double fnew = inf_norm(Fx);
        if (opt.line_search) {
            for (int h = 0; h < opt.max_halvings && !(fnew < fn); ++h) {
                for (std::size_t k = 0; k < x.size(); ++k) x[k] = 0.5 * (xold[k] + x[k]);
                Fx = ev.F(x);
                fnew = inf_norm(Fx);
                ++ev.st.halvings;
            }
        }
        if (!std::isfinite(fnew)) return finish(NonlinearStop::Breakdown);
        res.history.push_back(fnew);
        if (keep) res.iterates.push_back(x);
        if (fnew < res.fnorm) {
            res.fnorm = fnew;
            res.x = x;
            res.best_iteration = it;
            since_best = 0;
        } else {
            ++since_best;
        }
        if (fnew <= opt.eps_f) return finish(NonlinearStop::Residual);
        double dx = 0.0;
        for (std::size_t k = 0; k < x.size(); ++k) dx = std::max(dx, std::fabs(x[k] - xold[k]));
        if (dx <= opt.xtol * inf_norm(xold)) return finish(NonlinearStop::SmallStep);
        if (since_best >= opt.no_progress) return finish(NonlinearStop::NoProgress);
        after(xold, Fold, x, Fx);
        fn = fnew;
    }
    return finish(NonlinearStop::MaxIterations);
}

// ---- one block of the multistep method, as remembered for the frozen sweeps ----------------
struct StoredBlock {
    std::vector<std::size_t> rows;  // equations kept in the block (dependent ones removed)
    std::vector<Vector> P;          // one direction (length n) per kept equation
    std::vector<std::size_t> support;  // coordinates where the directions can be nonzero
    DenseLu D;                      // factorisation of D = A_k P_k
};

// y <- y - P D^{-1} r
inline void apply_block(const StoredBlock& B, const Vector& r, Vector& y, NonlinearStats& st) {
    Vector c = B.D.solve(r, st);
    for (std::size_t j = 0; j < B.P.size(); ++j)
        for (std::size_t q : B.support) y[q] -= c[j] * B.P[j][q];
    st.multiplications += static_cast<long long>(B.P.size() * B.support.size());
}

// The first (ordinary) sweep of N3: moves y and records the blocks.
inline bool block_sweep(Evaluator& ev, Vector& y, const MultistepOptions& mo, std::vector<StoredBlock>& blocks) {
    const std::size_t n = y.size(), b = std::max<std::size_t>(1, std::min(mo.block, n));
    NonlinearStats& st = ev.st;
    Matrix H = Matrix::identity(n);
    // For implicit LU, H stays very sparse and we exploit it (this gives the n^3/3 count of the
    // compact storage in nonlinear.hpp): the rows already used as pivots are zero, and a free
    // row r is nonzero only in column r and in the pivot columns.  For Huang, H is full.
    const bool lu = mo.choice == BlockChoice::ImplicitLU;
    std::vector<std::size_t> pivcols, all(n);
    std::vector<bool> done(n, false);  // rows of H known to be zero
    for (std::size_t i = 0; i < n; ++i) all[i] = i;
    // H(r,:)^T a
    auto apply_row = [&](std::size_t r, const Vector& a) {
        if (!lu) {
            st.multiplications += static_cast<long long>(n);
            return dot(H.row(r), a.data(), n);
        }
        if (done[r]) return 0.0;
        double v = a[r];  // H(r,r) = 1 for a free row
        for (std::size_t c : pivcols) v += H(r, c) * a[c];
        st.multiplications += static_cast<long long>(pivcols.size());
        return v;
    };
    blocks.clear();
    for (std::size_t first = 0; first < n; first += b) {
        const std::size_t m = std::min(b, n - first);
        // rows of the block at the current point u_k = y_k
        std::vector<double> fval(m);
        std::vector<Vector> A(m, Vector(n)), HA(m, Vector(n, 0.0));
        for (std::size_t j = 0; j < m; ++j) {
            fval[j] = ev.f(first + j, y);
            ev.gradient(first + j, y, fval[j], A[j].data());
            for (std::size_t r = 0; r < n; ++r) HA[j][r] = apply_row(r, A[j]);
        }
        // Gaussian elimination on the columns H a_j: finds which equations of the block are
        // independent of everything before (and, for implicit LU, the pivot unit vectors).
        std::vector<Vector> G = HA;
        std::vector<std::size_t> kept, pivot;
        std::vector<bool> used(n, false);
        for (std::size_t j = 0; j < m; ++j) {
            std::size_t p = n;
            double big = 0.0;
            for (std::size_t r = 0; r < n; ++r)
                if (!used[r] && std::fabs(G[j][r]) > big) { big = std::fabs(G[j][r]); p = r; }
            if (p == n || big <= ev.opt.dep_tol * norm(A[j])) { ++st.dependent_rows; continue; }
            used[p] = true;
            kept.push_back(j);
            pivot.push_back(p);
            for (std::size_t l = j + 1; l < m; ++l) {
                double mu = G[l][p] / G[j][p];
                for (std::size_t r = 0; r < n; ++r) G[l][r] -= mu * G[j][r];
                st.multiplications += static_cast<long long>(n - first);
            }
        }
        if (kept.empty()) continue;
        const std::size_t k = kept.size();
        StoredBlock B;
        for (std::size_t j = 0; j < k; ++j) {
            B.rows.push_back(first + kept[j]);
            if (mo.choice == BlockChoice::Huang) {
                // Z = A^T, reprojected once: p = H (H a) (the "modified" Huang direction)
                Vector p(n);
                for (std::size_t r = 0; r < n; ++r) p[r] = dot(H.row(r), HA[kept[j]].data(), n);
                st.multiplications += static_cast<long long>(n * n);
                B.P.push_back(std::move(p));
            } else {
                // Z = e_pivot: p = H^T e_pivot = row `pivot` of H
                B.P.emplace_back(H.row(pivot[j]), H.row(pivot[j]) + n);
            }
        }
        // where the new directions can be nonzero
        if (lu) {
            B.support = pivcols;
            B.support.insert(B.support.end(), pivot.begin(), pivot.end());
        } else {
            B.support = all;
        }
        Matrix D(k, k);
        Vector r(k);
        for (std::size_t i = 0; i < k; ++i) {
            r[i] = fval[kept[i]];
            for (std::size_t j = 0; j < k; ++j) D(i, j) = dot(A[kept[i]], B.P[j]);
        }
        st.multiplications += static_cast<long long>(k * k * B.support.size());
        if (!B.D.factor(D, st)) return false;
        apply_block(B, r, y, st);
        // H <- H - (H A^T) D^{-T} P^T, i.e. H - sum_i (H a_i) w_i^T with W = P D^{-1}.
        // Column q of W^T solves D^T w = (row q of P).
        Matrix DT = transpose(D);
        DenseLu DTlu;
        if (!DTlu.factor(DT, st)) return false;
        // w[i][q] = i-th component of D^{-1} P(q,:)^T ... solved for every coordinate q
        std::vector<Vector> W(k, Vector(n));
        Vector rhs(k);
        for (std::size_t q : B.support) {
            for (std::size_t j = 0; j < k; ++j) rhs[j] = B.P[j][q];
            Vector w = DTlu.solve(rhs, st);
            for (std::size_t i = 0; i < k; ++i) W[i][q] = w[i];
        }
        for (std::size_t row = 0; row < n; ++row)
            for (std::size_t i = 0; i < k; ++i) {
                const double h = HA[kept[i]][row];
                if (done[row]) continue;  // dense count, as for Newton (no zero-skipping)
                for (std::size_t q : B.support) H(row, q) -= h * W[i][q];
                st.multiplications += static_cast<long long>(B.support.size());
            }
        if (lu)
            for (std::size_t p : pivot) {  // the pivot rows are now zero (exactly, not to round-off)
                for (std::size_t q = 0; q < n; ++q) H(p, q) = 0.0;
                done[p] = true;
                pivcols.push_back(p);
            }
        blocks.push_back(std::move(B));
    }
    return true;
}

// A later sweep of N3 (or N6-style): only function values, directions unchanged.
inline void frozen_sweep(Evaluator& ev, Vector& y, const std::vector<StoredBlock>& blocks) {
    for (const StoredBlock& B : blocks) {
        Vector r(B.rows.size());
        for (std::size_t i = 0; i < r.size(); ++i) r[i] = ev.f(B.rows[i], y);
        apply_block(B, r, y, ev.st);
    }
}

// ---- Givens rotation [c s; -s c] mapping (a, b) to (r, 0) ----------------------------------
inline void givens(double a, double b, double& c, double& s) {
    double r = std::hypot(a, b);
    if (r == 0.0) { c = 1.0; s = 0.0; } else { c = a / r; s = b / r; }
}

// A square QR factorisation M = Q R that can be updated by a rank-one term in O(n^2).
// Here M = A^T, the transposed Jacobian approximation.
struct UpdatableQr {
    Matrix Q, R;
    void factor(const Matrix& M, NonlinearStats& st) {
        const std::size_t n = M.rows;
        R = M;
        Q = Matrix::identity(n);
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = n - 1; i > j; --i) rotate(i - 1, i, j, R(i - 1, j), R(i, j), st);
    }
    // Rotate rows (p, q) of R (columns >= from) and columns (p, q) of Q.
    void rotate(std::size_t p, std::size_t q, std::size_t from, double a, double b, NonlinearStats& st) {
        if (b == 0.0) return;
        double c, s;
        givens(a, b, c, s);
        const std::size_t n = R.rows;
        for (std::size_t k = from; k < n; ++k) {
            double u = R(p, k), v = R(q, k);
            R(p, k) = c * u + s * v;
            R(q, k) = -s * u + c * v;
        }
        for (std::size_t k = 0; k < n; ++k) {
            double u = Q(k, p), v = Q(k, q);
            Q(k, p) = c * u + s * v;
            Q(k, q) = -s * u + c * v;
        }
        st.multiplications += static_cast<long long>(4 * (n - from) + 4 * n);
    }
    // Q R <- Q R + u v^T   (Golub & Van Loan, Matrix Computations, section 12.5)
    void rank_one(const Vector& u, const Vector& v, NonlinearStats& st) {
        const std::size_t n = R.rows;
        Vector w = matTvec(Q, u);
        st.multiplications += static_cast<long long>(n * n);
        // reduce w to a multiple of e_0 from the bottom; R becomes upper Hessenberg
        for (std::size_t i = n - 1; i > 0; --i) {
            const double a = w[i - 1], b = w[i];
            if (b == 0.0) continue;
            w[i - 1] = std::hypot(a, b);
            w[i] = 0.0;
            rotate(i - 1, i, i - 1, a, b, st);
        }
        for (std::size_t k = 0; k < n; ++k) R(0, k) += w[0] * v[k];
        st.multiplications += static_cast<long long>(n);
        // back to triangular form
        for (std::size_t i = 0; i + 1 < n; ++i) {
            rotate(i, i + 1, i, R(i, i), R(i + 1, i), st);
            R(i + 1, i) = 0.0;
        }
    }
};

// ---- the matrix of a quasi-Newton method, in the form each method needs ---------------------
class QuasiNewtonMatrix {
public:
    QuasiNewtonMatrix(std::size_t n_, QuasiNewtonForm form_) : A(n_, n_), n(n_), form(form_), B(n_, n_) {}

    // Compute the Jacobian at x and factorise it.  False if it is singular (N8 only).
    // Afterwards A is the Jacobian at x; the later updates change A only for N7.
    bool start(Evaluator& ev, const Vector& x, const Vector& Fx) {
        NonlinearStats& st = ev.st;
        for (std::size_t i = 0; i < n; ++i) ev.gradient(i, x, Fx[i], A.row(i));
        if (form == QuasiNewtonForm::InverseN8) {
            DenseLu lu;
            if (!lu.factor(A, st)) return false;
            for (std::size_t c = 0; c < n; ++c) {
                Vector col = lu.solve(unit(n, c), st);
                for (std::size_t r = 0; r < n; ++r) B(r, c) = col[r];
            }
        } else if (form == QuasiNewtonForm::QRN9) {
            qr.factor(transpose(A), st);
        }
        return true;
    }

    // One pass over the equations, moving y; F0 = F at the incoming y, used only if not moving.
    bool sweep(Evaluator& ev, Vector& y, const Vector& F0, bool moving) const {
        NonlinearStats& st = ev.st;
        const Vector y1 = y;
        if (form == QuasiNewtonForm::GeneralN7) {
            // Full Huang sweep with the fixed rows of A, modified (reprojected) directions.
            Matrix H = Matrix::identity(n);
            Vector s(n), p(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double fi = moving ? ev.f(i, y) : F0[i] + dot(A.row(i), y.data(), n) - dot(A.row(i), y1.data(), n);
                for (std::size_t r = 0; r < n; ++r) s[r] = dot(H.row(r), A.row(i), n);
                for (std::size_t r = 0; r < n; ++r) p[r] = dot(H.row(r), s.data(), n);
                const double d = dot(p.data(), A.row(i), n), pp = dot(p, p);
                if (!(pp > 0.0) || d == 0.0) return false;
                for (std::size_t q = 0; q < n; ++q) y[q] -= fi / d * p[q];
                for (std::size_t r = 0; r < n; ++r)
                    for (std::size_t c = 0; c < n; ++c) H(r, c) -= p[r] * p[c] / pp;
                st.multiplications += static_cast<long long>(3 * n * n);
            }
            return true;
        }
        const bool inv = form == QuasiNewtonForm::InverseN8;
        const Matrix& P = inv ? B : qr.Q;
        // Classical (frozen) QR form only: c solves R^T c = F by forward substitution.  The
        // moving form does this implicitly, because f_i(y_i) contains the earlier corrections.
        Vector c(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double alpha = moving ? ev.f(i, y) : F0[i];
            if (!inv) {
                if (qr.R(i, i) == 0.0) return false;
                if (!moving) {
                    for (std::size_t j = 0; j < i; ++j) alpha -= qr.R(j, i) * c[j];
                    st.multiplications += static_cast<long long>(i);
                }
                alpha /= qr.R(i, i);
                c[i] = alpha;
            }
            for (std::size_t q = 0; q < n; ++q) y[q] -= alpha * P(q, i);
            st.multiplications += static_cast<long long>(n);
        }
        return true;
    }

    // Broyden's update for the step from xold to x.
    void update(const Vector& xold, const Vector& Fold, const Vector& x, const Vector& Fx, NonlinearStats& st) {
        Vector s(n), Y(n);
        for (std::size_t i = 0; i < n; ++i) { s[i] = x[i] - xold[i]; Y[i] = Fx[i] - Fold[i]; }
        const double ss = dot(s, s);
        if (!(ss > 0.0)) return;
        if (form == QuasiNewtonForm::InverseN8) {
            // Sherman-Morrison: B <- B + (s - B Y) (s^T B) / (s^T B Y)
            Vector BY = matvec(B, Y), sB = matTvec(B, s);
            const double den = dot(s, BY);
            st.multiplications += static_cast<long long>(3 * n * n + n);
            if (std::fabs(den) <= 1e-14 * norm(s) * norm(BY)) return;  // update undefined: skip
            for (std::size_t r = 0; r < n; ++r) {
                const double m = (s[r] - BY[r]) / den;
                for (std::size_t c = 0; c < n; ++c) B(r, c) += m * sB[c];
            }
            return;
        }
        // u = (Y - A s) / (s^T s).  For QR, A s = R^T (Q^T s).
        Vector As;
        if (form == QuasiNewtonForm::QRN9) {
            As = matTvec(qr.R, matTvec(qr.Q, s));
        } else {
            As = matvec(A, s);
        }
        st.multiplications += static_cast<long long>(2 * n * n);
        Vector u(n);
        for (std::size_t i = 0; i < n; ++i) u[i] = (Y[i] - As[i]) / ss;
        if (form == QuasiNewtonForm::QRN9) {
            qr.rank_one(s, u, st);  // A^T + s u^T
        } else {
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c) A(r, c) += u[r] * s[c];
        }
    }

    Matrix A;          // the Jacobian computed by start(); for N7 the approximation in use

private:
    std::size_t n;
    QuasiNewtonForm form;
    Matrix B;          // N8: the inverse
    UpdatableQr qr;    // N9: QR of the transpose
};

}  // namespace detail_nl

// ------------------------------------------------------------------------------------------------
// N3: multistep block ABS.
// ------------------------------------------------------------------------------------------------
inline NonlinearResult solve_multistep(const NonlinearSystem& sys, Vector x0, MultistepOptions mo = {},
                                       NonlinearOptions opt = {}, bool keep_iterates = false) {
    using namespace detail_nl;
    if (sys.n == 0 || x0.size() != sys.n || !sys.f)
        throw std::invalid_argument("solve_multistep: inconsistent system / starting point");
    if (opt.derivatives == Derivatives::ReducedFiniteDifference) opt.derivatives = Derivatives::FiniteDifference;
    NonlinearStats st;
    Evaluator ev(sys, opt, st);
    std::vector<StoredBlock> blocks;
    return drive(
        ev, std::move(x0), opt, keep_iterates,
        [&](Vector& x, const Vector&) {
            if (!block_sweep(ev, x, mo, blocks)) return false;
            for (int j = 0; j < mo.extra_steps; ++j) frozen_sweep(ev, x, blocks);
            return true;
        },
        [](const Vector&, const Vector&, const Vector&, const Vector&) {});
}

// ------------------------------------------------------------------------------------------------
// N7 - N11: quasi-Newton ABS (and, with moving = false, classical Broyden).
// ------------------------------------------------------------------------------------------------
inline NonlinearResult solve_quasi_newton(const NonlinearSystem& sys, Vector x0, QuasiNewtonOptions qo = {},
                                          NonlinearOptions opt = {}, bool keep_iterates = false) {
    using namespace detail_nl;
    if (sys.n == 0 || x0.size() != sys.n || !sys.f)
        throw std::invalid_argument("solve_quasi_newton: inconsistent system / starting point");
    if (opt.derivatives == Derivatives::ReducedFiniteDifference) opt.derivatives = Derivatives::FiniteDifference;
    NonlinearStats st;
    Evaluator ev(sys, opt, st);
    QuasiNewtonMatrix M(sys.n, qo.form);
    bool ready = false;
    double last_fn = 0.0;

    return drive(
        ev, std::move(x0), opt, keep_iterates,
        [&](Vector& x, const Vector& Fx) {
            if (!ready && !M.start(ev, x, Fx)) return false;
            ready = true;
            last_fn = inf_norm(Fx);
            for (int j = 0; j < std::max(1, qo.sweeps); ++j) {
                Vector F0;
                if (!qo.moving) F0 = (j == 0) ? Fx : ev.F(x);
                if (!M.sweep(ev, x, F0, qo.moving)) return false;
            }
            return true;
        },
        [&](const Vector& xold, const Vector& Fold, const Vector& x, const Vector& Fx) {
            if (qo.restart_on_increase && inf_norm(Fx) > last_fn) ready = false;
            else M.update(xold, Fold, x, Fx, st);
        });
}

}  // namespace absla
