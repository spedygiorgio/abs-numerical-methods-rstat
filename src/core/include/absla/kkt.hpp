// kkt.hpp - equality-constrained quadratic programming (KKT systems) solved with ABS methods.
//
// THE PROBLEM
//      minimise   1/2 p^T G p - g^T p        subject to   C p = c
//   G is n x n symmetric, C is k x n (k <= n, full row rank),  p in R^n.
// The optimality (Karush-Kuhn-Tucker) conditions form the symmetric INDEFINITE linear system
//      [ G  C^T ] [ p      ]   [ g ]
//      [ C   0  ] [ lambda ] = [ c ]          i.e.   G p + C^T lambda = g ,   C p = c.
//
// FOUR WAYS TO SOLVE IT (Spedicato, Bodon, Del Popolo, Mahdavi-Amiri; JCAM 124 (2000) section 7)
//
//  (1) solve_kkt_full():  apply implicit LX to the whole (n+k) x (n+k) KKT matrix.  Simple, robust,
//      but the cost grows with (n+k)^3 and the structure is ignored.
//
//  (2) solve_kkt_null_space():  the NULL-SPACE method, whose ingredients all come out of ONE run of
//      the compact implicit LX on the constraints C p = c:
//        * a particular solution p0 of  C p = c;
//        * a basis Z of Null(C)  (columns of Z):  C Z = 0;
//        * the implicit factors  C P = L  (L lower triangular, P = search directions).
//      Every feasible point is  p = p0 + Z q.  Substituting in the objective gives the REDUCED
//      system (the "A2" step of the paper)
//              (Z^T G Z) q = Z^T (g - G p0),
//      which is small (n-k unknowns) and symmetric positive definite when G is positive definite on
//      Null(C).  The multipliers then follow from  C^T lambda = g - G p  by the triangular system
//      (the "B2" step)                 L^T lambda = P^T (g - G p).
//
//  (3) solve_kkt_one_sided():  as (2), but the constraints reduce G on ONE side only.  The conditions that
//      remain,  Z^T G p = Z^T g,  are n-k more equations in the same unknowns p, and the run of implicit LX
//      that treated the constraints simply goes on with them.  Z^T G Z is never formed, and p is the
//      result of a single ABS process.
//
//  (4) solve_kkt_huang():  the same with the modified Huang algorithm: H = I - Q Q^T is the ORTHOGONAL
//      projector on Null(C), and the equations  C p = c,  H G p = H g  are solved by Huang's method.  The
//      slowest (about 5 n^3 / 2 multiplications).  Its merit: if the minimiser is not unique, it returns the
//      one of minimum norm.
//
//  (3) and (4) are the methods "implicit LU (kt1)" and "modified Huang (kt0)" of the Bergamo codes (Bodon,
//  report DMSIA 25/2000; Spedicato-Bodon, Abspack1, DMSIA 10/2004); (2) corresponds to their "kt2".
#pragma once
#include "implicit_lx.hpp"
#include "incremental.hpp"
#include "least_squares.hpp"

namespace absla {

struct KktResult {
    Vector p;                  // the minimiser
    Vector lambda;             // the Lagrange multipliers (size k; zero for redundant constraints)
    std::size_t rank = 0;      // rank of C found (= number of independent constraints)
    bool compatible = true;    // false if the constraints are incompatible
    double kkt_residual = 0;   // max-norm of the KKT residual, a built-in a posteriori check: large if
                               // there is no stationary point (see message)
    std::string message;
};

namespace detail {
// Max-norm of the KKT residual  [G p + C^T lambda - g ; C p - c].
inline double kkt_residual(const Matrix& G, const Vector& g, const Matrix& C, const Vector& c,
                           const Vector& p, const Vector& lambda) {
    Vector r1 = matvec(G, p), r2 = matvec(C, p);
    Vector Ctl = matTvec(C, lambda);
    double w = 0;
    for (std::size_t i = 0; i < r1.size(); ++i) w = std::max(w, std::fabs(r1[i] + Ctl[i] - g[i]));
    for (std::size_t i = 0; i < r2.size(); ++i) w = std::max(w, std::fabs(r2[i] - c[i]));
    return w;
}

// Rounding error of the rows of Z^T G Z, for deciding that a row is zero; Zt holds the columns of Z as rows.
// The error is some units of eps times the size of the terms that are added, here their root sum of squares.
// The entries of Z are rounded too: one that should be zero is a rounding error of the largest in its column.
inline Vector reduced_matrix_noise(const Matrix& G, const Matrix& Zt) {
    const std::size_t n = G.rows, nz = Zt.rows;
    Vector size(n), terms(n), column(nz), noise(nz), error(nz);      // error[i]: of the entries of column i of Z
    for (std::size_t i = 0; i < nz; ++i)
        for (std::size_t j = 0; j < n; ++j) error[i] = std::max(error[i], 1e-15 * std::fabs(Zt(i, j)));
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < nz; ++i) column[i] = Zt(i, j) != 0 ? std::fabs(Zt(i, j)) + error[i] : 0.0;
        size[j] = norm(column);                                      // row j of Z
    }
    Vector product(n);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t l = 0; l < n; ++l) terms[l] = G(j, l) * size[l];
        product[j] = norm(terms);                                    // row j of G Z
    }
    for (std::size_t i = 0; i < nz; ++i) {
        for (std::size_t j = 0; j < n; ++j) terms[j] = Zt(i, j) != 0 ? (1e-14 * std::fabs(Zt(i, j)) + error[i]) * product[j] : 0.0;
        const double t = norm(terms);
        noise[i] = std::isfinite(t) ? t : 0.0;
    }
    return noise;
}
}  // namespace detail

// ---------------------------------------------------------------------------------------------
// (1) Direct method: implicit LX on the full KKT matrix.
// ---------------------------------------------------------------------------------------------
inline KktResult solve_kkt_full(const Matrix& G, const Vector& g, const Matrix& C, const Vector& c) {
    const std::size_t n = G.rows, k = C.rows, N = n + k;
    Matrix K(N, N, 0.0);
    Vector rhs(N);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) K(i, j) = G(i, j);
        for (std::size_t j = 0; j < k; ++j) K(i, n + j) = C(j, i);   // C^T block
        rhs[i] = g[i];
    }
    for (std::size_t j = 0; j < k; ++j) {
        for (std::size_t i = 0; i < n; ++i) K(n + j, i) = C(j, i);   // C block
        rhs[n + j] = c[j];
    }
    ImplicitResult s = solve_implicit(K, rhs);
    KktResult out;
    out.compatible = s.compatible;
    out.rank = s.rank;
    out.p.assign(s.x.begin(), s.x.begin() + n);
    out.lambda.assign(s.x.begin() + n, s.x.end());
    out.kkt_residual = detail::kkt_residual(G, g, C, c, out.p, out.lambda);
    return out;
}

// ---------------------------------------------------------------------------------------------
// (2) Null-space method with the ABS factors (see the header comment).
// ---------------------------------------------------------------------------------------------
inline KktResult solve_kkt_null_space(const Matrix& G, const Vector& g, const Matrix& C, const Vector& c) {
    const std::size_t n = G.rows;
    KktResult out;
    // Step 1: ONE run of the compact implicit LX on  C p = c  gives p0, Z, P and L.
    ImplicitOptions opt;
    opt.factors = true;
    opt.null_space = true;
    ImplicitResult s = solve_implicit(C, c, opt);
    out.rank = s.rank;
    out.lambda.assign(C.rows, 0.0);
    if (!s.compatible) {
        out.compatible = false;
        out.message = "the constraints C p = c are incompatible";
        return out;
    }
    const std::size_t nz = s.Z.cols;   // dimension of the null space = n - rank
    // Step 2: reduced system  (Z^T G Z) q = Z^T (g - G p0).
    Vector gp0 = matvec(G, s.x), rhs(n);
    for (std::size_t i = 0; i < n; ++i) rhs[i] = g[i] - gp0[i];
    Vector p = s.x;
    if (nz > 0) {
        Matrix GZ = matmul(G, s.Z);                       // n x nz
        Matrix M = matmul(transpose(s.Z), GZ);            // nz x nz
        Vector red = matTvec(s.Z, rhs);                   // Z^T (g - G p0)
        const Vector noise = detail::reduced_matrix_noise(G, transpose(s.Z));
        for (std::size_t i = 0; i < nz; ++i)
            if (s.rank && norm(M.row(i), nz) <= noise[i]) std::fill(M.row(i), M.row(i) + nz, 0.0);   // only rounding
        ImplicitResult q = solve_implicit(M, red);
        if (q.rank < nz)
            out.message = q.compatible ? "Z^T G Z is singular: the minimiser is not unique"
                                       : "Z^T G Z is singular and there is no stationary point";
        Vector Zq = matvec(s.Z, q.x);
        for (std::size_t i = 0; i < n; ++i) p[i] += Zq[i];
    }
    out.p = p;
    // Step 3: multipliers from  L^T lambda_ind = P^T (g - G p)  (back-substitution, L^T is upper
    // triangular).  Only the independent constraints rows[t] get a multiplier.
    Vector Gp = matvec(G, p), res(n);
    for (std::size_t i = 0; i < n; ++i) res[i] = g[i] - Gp[i];
    Vector d(s.rank);
    for (std::size_t t = 0; t < s.rank; ++t) {
        double v = 0;
        for (std::size_t i = 0; i < n; ++i) v += s.P(i, t) * res[i];
        d[t] = v;
    }
    Vector lam(s.rank);
    for (std::size_t t = s.rank; t-- > 0;) {
        double v = d[t];
        for (std::size_t u = t + 1; u < s.rank; ++u) v -= s.L(u, t) * lam[u];   // (L^T)(t,u) = L(u,t)
        lam[t] = v / s.L(t, t);
    }
    for (std::size_t t = 0; t < s.rank; ++t) out.lambda[s.rows[t]] = lam[t];
    out.kkt_residual = detail::kkt_residual(G, g, C, c, out.p, out.lambda);
    return out;
}

// ---------------------------------------------------------------------------------------------
// (3) One-sided reduction: one run of implicit LX on  C p = c  and then on  Z^T G p = Z^T g.
// ---------------------------------------------------------------------------------------------
inline KktResult solve_kkt_one_sided(const Matrix& G, const Vector& g, const Matrix& C, const Vector& c) {
    const std::size_t n = G.rows, k = C.rows;
    KktResult out;
    out.lambda.assign(k, 0.0);
    IncrementalLx run(n, 1e-10, 1e-8, true);           // true: it can then give the multipliers
    std::vector<std::size_t> independent;              // the constraints accepted, in order
    for (std::size_t i = 0; i < k; ++i) {
        const auto status = run.add_equation(C.row(i), c[i]);
        if (status == IncrementalLx::Status::Added) independent.push_back(i);
        if (status == IncrementalLx::Status::Incompatible) {
            out.rank = independent.size();
            out.compatible = false;
            out.message = "the constraints C p = c are incompatible";
            return out;
        }
    }
    out.rank = independent.size();
    const IncrementalLx constraints = run;             // the state after the constraints, for the multipliers
    const Matrix Zt = transpose(run.null_space());     // the columns of Z as rows
    const Matrix ZtG = matmul(Zt, transpose(G));       // G is symmetric
    const Vector noise = detail::reduced_matrix_noise(G, Zt);
    bool singular = false, stationary = true;
    for (std::size_t i = 0; i < Zt.rows; ++i) {
        const double beta = dot(Zt.row(i), g.data(), n);
        if (norm(ZtG.row(i), n) <= noise[i]) {         // 0 = beta: true only if beta is rounding too
            singular = true;
            if (std::fabs(beta) > 1e-8 * norm(Zt.row(i), n) * norm(g)) stationary = false;
            continue;
        }
        const auto status = run.add_equation(ZtG.row(i), beta);
        if (status != IncrementalLx::Status::Added) singular = true;
        if (status == IncrementalLx::Status::Incompatible) stationary = false;
    }
    if (singular)
        out.message = stationary ? "Z^T G Z is singular: the minimiser is not unique"
                                 : "Z^T G Z is singular and there is no stationary point";
    out.p = run.x();
    Vector rest = matvec(G, out.p);                    // C^T lambda = g - G p
    for (std::size_t i = 0; i < n; ++i) rest[i] = g[i] - rest[i];
    const Vector lambda = constraints.multipliers(rest);
    for (std::size_t t = 0; t < independent.size(); ++t) out.lambda[independent[t]] = lambda[t];
    out.kkt_residual = detail::kkt_residual(G, g, C, c, out.p, out.lambda);
    return out;
}

// ---------------------------------------------------------------------------------------------
// (4) Modified Huang.  C^T = Q R with Q orthonormal, so the constraints read  Q^T p = t,  R^T t = c.  Then
// Huang's method solves the n equations  Q^T p = t,  H G p = H g  (the second group has rank n - rank(C)).
// The multipliers are the least-squares solution of  C^T lambda = g - G p,  from the same Q and R.
// Unlike the other methods, with redundant constraints lambda is the vector of minimum norm and not the
// one with zeros.
// ---------------------------------------------------------------------------------------------
inline KktResult solve_kkt_huang(const Matrix& G, const Vector& g, const Matrix& C, const Vector& c) {
    const std::size_t n = G.rows, k = C.rows;
    KktResult out;
    out.lambda.assign(k, 0.0);
    const MgsFactorization f(transpose(C));
    const std::size_t r = f.rank;
    out.rank = r;
    Matrix S(r + n, n);                                // the equations Q^T p = t and H G p = H g
    Vector rhs(r + n);
    if (k > 0) {
        const HuangResult t = huang_min_norm(transpose(f.R), c, 0.0);
        if (!t.compatible) {
            out.compatible = false;
            out.message = "the constraints C p = c are incompatible";
            return out;
        }
        for (std::size_t i = 0; i < r; ++i) {
            for (std::size_t j = 0; j < n; ++j) S(i, j) = f.Q(j, i);
            rhs[i] = t.x[i];
        }
    }
    Vector column(n);
    const auto project = [&](Vector& y) {              // y <- H y = y - Q Q^T y, twice (modified Huang)
        for (int pass = 0; pass < 2 && r > 0; ++pass) {
            const Vector q = matvec(f.Q, matTvec(f.Q, y));
            for (std::size_t i = 0; i < n; ++i) y[i] -= q[i];
        }
    };
    double size = 0;                                   // the largest row of G: what is noise in H G
    for (std::size_t i = 0; i < n; ++i) size = std::max(size, norm(G.row(i), n));
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) column[i] = G(i, j);
        project(column);
        for (std::size_t i = 0; i < n; ++i) S(r + i, j) = column[i];
    }
    Vector hg = g;
    project(hg);
    bool stationary = true;
    for (std::size_t i = 0; i < n; ++i) {
        rhs[r + i] = hg[i];
        if (norm(S.row(r + i), n) > 1e-14 * size) continue;
        if (std::fabs(hg[i]) > 1e-8 * norm(g)) stationary = false;
        std::fill(S.row(r + i), S.row(r + i) + n, 0.0);          // only rounding: not an equation
        rhs[r + i] = 0.0;
    }
    const HuangResult h = huang_min_norm(S, rhs);
    if (h.rank < n)
        out.message = h.compatible && stationary ? "Z^T G Z is singular: the minimiser is not unique"
                                                 : "Z^T G Z is singular and there is no stationary point";
    out.p = h.x;
    if (k > 0) {
        Vector rest = matvec(G, out.p);
        for (std::size_t i = 0; i < n; ++i) rest[i] = g[i] - rest[i];
        out.lambda = f.solve(rest);
    }
    out.kkt_residual = detail::kkt_residual(G, g, C, c, out.p, out.lambda);
    return out;
}

}  // namespace absla
