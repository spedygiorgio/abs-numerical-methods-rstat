// xia.hpp - the SYMMETRIC ABS ALGORITHM OF XIA, with rows that can be added AND removed.
//
// WHAT IT IS
//   Xia's algorithm is the Huang method (z_i = w_i = a_i) started from
//            H_1 = G^{-1},      G symmetric positive definite,
//   instead of H_1 = I.  When G is the Hessian of a quadratic function, or an approximation of the
//   Hessian of a general one, the final Abaffian of the rows of A is
//            H = G^{-1} - G^{-1} A^T (A G^{-1} A^T)^{-1} A G^{-1}                    (8.7), (9.5)
//   and  d = -H g  is the Newton step that stays on the constraints A x = b.  This is why it is the
//   key ABS algorithm for quadratic programming.  Three facts, all checked in tests/test_xia.cpp:
//     * the search vectors p_i = H_i a_i are G-conjugate:  p_i^T G p_j = 0 for i != j       (9.9)
//     * from x_1 = 0 it gives the solution of A x = b of smallest norm  sqrt(x^T G x)
//     * G = I is the Huang method, and H is then the orthogonal projector on Null(A)
//
// HOW IT IS STORED HERE
//   Scale the search vectors so that p_i^T G p_i = 1 and complete them, with vectors P*, to a full
//   G-conjugate basis.  Call J = [ P | P* ] this n x n matrix (P has m columns, one per row of A):
//            J J^T = G^{-1}              (9.10)          A P* = 0
//            H     = P* P*^T             (8.13)          A P  = R^T,  R upper triangular
//   So H is never formed: J and R are enough.  This is the representation for which Xia, Liu and
//   Zhang (1993) solved the problem of removing a row.  J and R are also exactly the matrices kept by
//   the method of Goldfarb and Idnani (1983), whose J = L^{-T} Q: the two methods are one and the same.
//
// ADDING A ROW a      (O(n (n - m)) operations)
//   The ABS vector is s = H a = P* (P*^T a).  A Householder reflection applied to the columns of P*
//   (it does not change H = P* P*^T) makes the first column parallel to s.  That column is the new
//   normalised search vector: it moves from P* to P, and H loses  s s^T / (a^T s), as in the ABS update.
//
// REMOVING ROW k      (O(n (m - k)) operations, at most O(n^2))
//   Taking column k out of R leaves a small bulge below the diagonal.  Plane rotations of
//   neighbouring columns of P push it down and out; the last column of P is then orthogonal to all
//   the rows that remain, and moves to P*.  In terms of H this is a RANK-ONE correction,
//            H_new = H + u u^T / (y^T y),       R^T y = e_k,     u = P y,
//   whose vectors come from a triangular system, as the 1994 chapter says (p. 351) without giving
//   the formula.  This formula is OUR derivation:  u is the vector of span(P) with a_k^T u = 1 and
//   a_j^T u = 0 for the other rows, and u^T G u = y^T y.  deletion_vector() returns u.  The class uses the
//   rotations and not the formula, because rotations do not amplify rounding errors.
//
// CHANGING G         (O(n^2) operations)
//   bfgs_update(...) replaces G with its BFGS update, for a step s that stays on the rows held
//   (A s = 0).  With   t = sqrt(s^T y / s^T G s),   J_new = J + s (t J^{-1} s - J^T y)^T / (s^T y).
//   Since A s = 0, A J_new = A J: the triangular matrix R does not change at all.
//
// SOURCES
//   Spedicato, Xia, "ABS methods for nonlinear optimization", in Spedicato (ed.), Algorithms for
//   Continuous Optimization, NATO ASI 434, Kluwer 1994, pp. 333-356: sections 4.2, 8, 9; the
//   numbers (8.7), (9.5)... are those of the chapter.  Goldfarb, Idnani, Math. Prog. 27 (1983) 1-33.
//   The formulas of the add / remove / BFGS steps are not in the chapter: they were derived for this
//   file (see docs/XIA_FEASIBLE_DIRECTIONS.md for which formula comes from where).
#pragma once
#include <algorithm>
#include <stdexcept>

#include "level2.hpp"
#include "matrix.hpp"

namespace absla {

namespace detail {
// J = L^{-T}, where G = L L^T is the Cholesky factorisation.  Then J J^T = G^{-1}.
// Only the lower triangle of G is read.  Returns an empty matrix if G is not positive definite.
inline Matrix inverse_cholesky_transposed(const Matrix& G) {
    const std::size_t n = G.rows;
    Matrix L(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            const double v = G(i, j) - dot(L.row(i), L.row(j), j);
            if (i == j) {
                // "not (v > ...)" also catches NaN
                if (!(v > 1e-15 * std::fabs(G(i, i)))) return Matrix();
                L(i, i) = std::sqrt(v);
            } else {
                L(i, j) = v / L(j, j);
            }
        }
    // Row i of J^T = L^{-1}, by forward substitution:  L(i,i) Li_i = e_i - sum_{k<i} L(i,k) Li_k.
    Matrix Li(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        double* row = Li.row(i);
        row[i] = 1.0;
        for (std::size_t k = 0; k < i; ++k) {
            const double f = L(i, k);
            const double* rk = Li.row(k);
            for (std::size_t c = 0; c <= k; ++c) row[c] -= f * rk[c];
        }
        for (std::size_t c = 0; c <= i; ++c) row[c] /= L(i, i);
    }
    return transpose(Li);
}
}  // namespace detail

class XiaAbaffian {
public:
    // Huang's case, G = I.
    explicit XiaAbaffian(std::size_t n) : n_(n), J_(Matrix::identity(n)), R_(n, n) {}
    // H_1 = G^{-1}.  Throws std::domain_error if G is not positive definite (numerically).
    explicit XiaAbaffian(const Matrix& G) : n_(G.rows), R_(G.rows, G.rows) {
        if (G.rows != G.cols) throw std::invalid_argument("absla::XiaAbaffian: G must be square");
        if (n_ == 0) return;
        J_ = detail::inverse_cholesky_transposed(G);
        if (J_.rows == 0) throw std::domain_error("absla::XiaAbaffian: G is not positive definite");
    }

    std::size_t size() const { return n_; }
    std::size_t rank() const { return m_; }          // number of rows held

    // Add the row a.  Returns false, changing nothing, if a depends on the rows already held:
    // the test is  ||P*^T a|| <= dep_tol ||J^T a||,  i.e. sqrt(a^T H a) against sqrt(a^T G^{-1} a).
    bool add_row(const double* a, double dep_tol = 1e-10) {
        const Vector d = apply_JT(a);
        const double whole = norm(d), part = norm(d.data() + m_, n_ - m_);
        if (m_ == n_ || !(part > resolve_tol(dep_tol, n_, n_) * whole)) return false;
        // Householder vector v:  (I - v v^T / h) maps d[m..n) to (beta, 0, ..., 0).
        Vector v(d.begin() + static_cast<std::ptrdiff_t>(m_), d.end());
        const double beta = v[0] > 0 ? -part : part;   // this sign avoids cancellation in v[0]
        const double h = part * (part + std::fabs(v[0]));
        v[0] -= beta;
        Vector f(n_, 0.0);
        detail::add_product(1.0, J_.data.data() + m_, n_, v.size(), n_, v.data(), f.data());
        for (double& t : f) t /= h;
        detail::add_outer(-1.0, f.data(), v.data(), J_.data.data() + m_, n_, v.size(), n_);
        for (std::size_t t = 0; t < m_; ++t) R_(t, m_) = d[t];
        R_(m_, m_) = beta;
        ++m_;
        return true;
    }
    bool add_row(const Vector& a, double dep_tol = 1e-10) { return add_row(a.data(), dep_tol); }

    // Remove the k-th row held (0-based, in order of insertion; the others keep their order).
    void remove_row(std::size_t k) {
        if (k >= m_) throw std::out_of_range("absla::XiaAbaffian::remove_row: no such row");
        for (std::size_t c = k; c + 1 < m_; ++c)       // take column k out of R
            for (std::size_t t = 0; t <= c + 1; ++t) R_(t, c) = R_(t, c + 1);
        --m_;
        // One rotation of the (t, t+1) plane for each entry R(t+1, t) of the bulge.
        Vector co(m_, 1.0), si(m_, 0.0);
        for (std::size_t t = k; t < m_; ++t) {
            const double a = R_(t, t), b = R_(t + 1, t), r = std::hypot(a, b);
            if (r == 0.0) continue;                    // cannot happen while the rows are independent
            co[t] = a / r, si[t] = b / r;
            for (std::size_t c = t; c < m_; ++c) {
                const double p = R_(t, c), q = R_(t + 1, c);
                R_(t, c) = co[t] * p + si[t] * q;
                R_(t + 1, c) = co[t] * q - si[t] * p;
            }
        }
        // The same rotations on the columns of J.  In one row each rotation waits for the previous one, so the
        // processor works on several rows together; `carry` is the entry t+1 on its way to the next rotation.
        constexpr std::size_t width = 8;
        std::size_t i = 0;
        for (; i + width <= n_; i += width) {
            double* Ji = J_.row(i);
            double carry[width];
            for (std::size_t l = 0; l < width; ++l) carry[l] = Ji[l * n_ + k];
            for (std::size_t t = k; t < m_; ++t) {
                const double c = co[t], s = si[t];
                double q[width];
                for (std::size_t l = 0; l < width; ++l) q[l] = Ji[l * n_ + t + 1];
                for (std::size_t l = 0; l < width; ++l) Ji[l * n_ + t] = c * carry[l] + s * q[l];
                for (std::size_t l = 0; l < width; ++l) carry[l] = c * q[l] - s * carry[l];
            }
            for (std::size_t l = 0; l < width; ++l) Ji[l * n_ + m_] = carry[l];
        }
        for (; i < n_; ++i) {
            double* Ji = J_.row(i);
            for (std::size_t t = k; t < m_; ++t) {
                const double p = Ji[t], q = Ji[t + 1];
                Ji[t] = co[t] * p + si[t] * q;
                Ji[t + 1] = co[t] * q - si[t] * p;
            }
        }
    }

    // BFGS update of G for the step  s = J w  and the change of gradient y.  The step is given by its
    // coordinates w because J^{-1} is not stored, and the methods that move along  d = -H g  know them:
    // w = -alpha J^T g with the first rank() entries set to zero.  Those entries must be zero (they
    // are ignored): it means A s = 0.  Returns false, changing nothing, unless the curvature s^T y is
    // positive (otherwise the new G would not be positive definite).
    bool bfgs_update(const Vector& w, const Vector& y) {
        Vector w0 = w;
        std::fill(w0.begin(), w0.begin() + static_cast<std::ptrdiff_t>(m_), 0.0);
        const Vector s = matvec(J_, w0);
        const double sy = dot(s, y), ww = dot(w0, w0);   // ww = s^T G s
        if (!(ww > 0) || !(sy > 1e-14 * norm(s) * norm(y))) return false;
        const Vector Jty = apply_JT(y.data());
        const double t = std::sqrt(sy / ww);
        Vector c(n_);
        for (std::size_t j = 0; j < n_; ++j) c[j] = (t * w0[j] - Jty[j]) / sy;
        detail::add_outer(1.0, s.data(), c.data(), J_.data.data(), n_, n_, n_);
        return true;                                     // R = (A P)^T is still valid, since A s = 0
    }

    // Replace G with G / f^2  (J and R are multiplied by f > 0).
    void scale(double f) {
        for (double& v : J_.data) v *= f;
        for (double& v : R_.data) v *= f;
    }

    // H g.  The feasible descent direction of Xia (= Goldfarb-Idnani) is  d = -apply(g).
    Vector apply(const Vector& g) const {
        const Vector d = apply_JT(g.data());
        Vector h(n_, 0.0);                               // only the columns P* of J
        detail::add_product(1.0, J_.data.data() + m_, n_, n_ - m_, n_, d.data() + m_, h.data());
        return h;
    }
    // The multipliers lambda = S g = R^{-1} P^T g  (8.20): if g is a combination A^T lambda of the
    // rows held these are its coefficients, otherwise those of the best fit in the G^{-1} norm.
    Vector multipliers(const Vector& g) const {
        const Vector d = apply_JT(g.data());
        return solve_R(d.data());
    }
    // The point  S^T b = P L^{-1} b,  L = R^T:  solution of A x = b with the smallest x^T G x.
    Vector particular_solution(const Vector& b) const {
        const Vector y = solve_RT(b);
        Vector x(n_, 0.0);                               // only the columns P of J
        detail::add_product(1.0, J_.data.data(), n_, m_, n_, y.data(), x.data());
        return x;
    }
    // The vector u of the rank-one correction caused by the removal of row k (see the top of the
    // file).  yy receives y^T y, so that H_after = H_before + u u^T / yy.
    Vector deletion_vector(std::size_t k, double& yy) const {
        if (k >= m_) throw std::out_of_range("absla::XiaAbaffian::deletion_vector: no such row");
        Vector y = solve_RT(unit(m_, k));
        yy = dot(y, y);
        y.resize(n_, 0.0);
        return matvec(J_, y);
    }

    // y = J^T a;  the first rank() entries are P^T a, the others P*^T a.
    Vector apply_JT(const double* a) const {
        Vector y(n_, 0.0);
        detail::add_product_T(1.0, J_.data.data(), n_, n_, n_, a, y.data());
        return y;
    }
    // J y  (n entries).
    Vector apply_J(const Vector& y) const {
        Vector x(n_, 0.0);
        detail::add_product(1.0, J_.data.data(), n_, n_, n_, y.data(), x.data());
        return x;
    }
    // Solve R z = d (d has at least rank() entries).
    Vector solve_R(const double* d) const {
        Vector z(d, d + m_);
        for (std::size_t t = m_; t-- > 0;) {
            for (std::size_t c = t + 1; c < m_; ++c) z[t] -= R_(t, c) * z[c];
            z[t] /= R_(t, t);
        }
        return z;
    }
    // Solve R^T z = b.
    Vector solve_RT(const Vector& b) const {
        Vector z(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(m_));
        for (std::size_t t = 0; t < m_; ++t) {
            z[t] /= R_(t, t);
            for (std::size_t c = t + 1; c < m_; ++c) z[c] -= R_(t, c) * z[t];
        }
        return z;
    }

    // The Abaffian H = P* P*^T as an explicit matrix (O(n^2 (n-m)), for tests and small problems).
    Matrix abaffian() const {
        Matrix H(n_, n_);
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t j = 0; j <= i; ++j)
                H(i, j) = H(j, i) = dot(J_.row(i) + m_, J_.row(j) + m_, n_ - m_);
        return H;
    }
    const Matrix& J() const { return J_; }     // [ P | P* ]
    double R(std::size_t t, std::size_t c) const { return c >= t ? R_(t, c) : 0.0; }

private:
    std::size_t n_, m_ = 0;
    Matrix J_;   // n x n, J J^T = G^{-1}; the first m_ columns are the search vectors P
    Matrix R_;   // the leading m_ x m_ upper triangle is  (A P)^T
};

}  // namespace absla
