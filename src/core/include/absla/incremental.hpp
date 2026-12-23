// incremental.hpp - STREAMING implicit LX: add equations one at a time.
//
// WHY THIS IS A NATURAL FIT FOR ABS
//   An ABS step looks at ONE equation at a time and updates the current solution x and the
//   current Abaffian H (stored compactly, see implicit_lx.hpp).  Nothing in the method needs the
//   whole matrix up front.  So after solving k equations we can accept equation k+1 at the cost
//   of ONE step, O(n * k) operations, whereas LU / QR based solvers must refactor (O(n k^2)) or
//   use special update formulas.  At every moment x satisfies ALL equations added so far (a
//   "basic" solution when k < n), and every other solution is x + Z q with Z the null-space basis.
//
//   Typical uses: online data (a new measurement = a new equation), adding constraints to a QP
//   one by one, active-set methods where constraints enter the working set.
//
// REMOVING AN EQUATION
//   Active-set methods also need the opposite operation.  Write A = [ B | N ], B the pivot columns.
//   What this class stores is a table that gives the pivot unknowns from the free ones:
//          x_B = B^{-1} y  +  C^T x_N            (y = the values of the equations, C^T = -B^{-1} N)
//   An ABS step EXCHANGES the value y_i of the new equation with the pivot unknown x_k.  Removing
//   equation i is the opposite exchange: y_i leaves the table and one unknown x_q becomes free again.
//   The pivot is the entry of column i of B^{-1}, so B^{-1} must be stored too (k x k numbers).  It
//   is the inverse built by the ABS steps, B^{-1} = P L^{-1}.  We choose the q with the largest pivot,
//   so that no multiplier exceeds 1.  Cost O(n k), against O(n k^2) for starting again.
//   To use it, construct with  removable = true  (n^2 more numbers for B^{-1} and n^2 for A).
//   Xia, Liu and Zhang (1993) treat the removal for other forms of the Abaffian; the formulas for
//   this compact form are derived here.
//
// CHANGING THE MATRIX BY A TERM OF RANK ONE:  A' = A + u v^T
//   Following Amini (2004, see rank_one.hpp) put  t = v^T x.  Then A' x = y is
//          A x + t u = y ,        v^T x - t = 0.
//   With  d = B^{-1} u,  w = B^{-T} v_B,  s = v_N + C v_B (= H v)  and  sigma = 1 + v_B^T d  the table reads
//          x_B = B^{-1} y + C^T x_N - t d            sigma t = w^T y + s^T x_N
//   and the auxiliary unknown t has to be eliminated.  There are two ways:
//     (i)  divide by sigma.  The pivot columns do not change (Sherman-Morrison formula);
//     (ii) solve the second relation for a free unknown x_k (pivot s_k), then exchange t with a pivot
//          unknown x_q, which becomes free.  One pivot column changes.
//   (i) is impossible when the new B is singular, and inaccurate when it is almost so, even if A' is a
//   good matrix; (ii) is inaccurate when s is tiny.  Way (i) changes C by d_t s_r / sigma: the code
//   uses it when these numbers do not exceed 1, that is when |sigma| >= max|d_t| max|s_r|.  Otherwise
//   it takes k with the largest |s_k| and then q with the largest coefficient of t.  Cost O(n k) with
//   k = rank, and the table stays valid: any number of changes, additions and removals can follow.
//   If sigma = 0 and s = 0 one equation has become a combination of the others: it leaves the table.
//
// USAGE
//   IncrementalLx s(n);
//   auto status = s.add_equation(a, b);      // a points to n doubles
//   s.x(); s.rank(); s.null_space();
//   IncrementalLx t(n, 1e-10, 1e-8, true);   // true = removable
//   t.remove_equation(2);                    // the third of the equations accepted so far
//   t.rank_one_update(u, v);                 // A <- A + u v^T, one entry of u per accepted equation
//   t.solve(b);                              // x = basic solution for the right-hand sides b, from the table
//
// LONG SEQUENCES OF CHANGES
//   THE TABLE (B^{-1}, C) loses accuracy when the changes pass through an ill-conditioned matrix, and the
//   later ones do not give it back: after a matrix with condition number 1e7 the errors remained 1e-10 on
//   matrices with condition number 9, and a change that made two equations equal was not recognised.
//   For this reason the class keeps the equations too.  After each removal or change it checks the table on
//   one test point, O(n k), and if it finds errors much above rounding it builds the table again, O(n k^2).
//   The pivot columns may then change, x does not.
//   THE POINT x is another matter.  Each operation moves x as little as it can, so
//   an unknown that becomes free keeps its value, and after hundreds of removals or updates the
//   component of x in the null space can become huge (|x| doubled every 20-30 replaced rows in our
//   measures), with a residual that grows like it.  solve(b) sets the free unknowns to zero and
//   computes the others from the table, whatever happened before: O(k^2).  Call it now and then.
#pragma once
#include "implicit_lx.hpp"

namespace absla {

namespace detail {
// a^T b as eight partial sums.  In a single sum every addition waits for the previous one, and the compiler may not
// change their order; eight of them can go on together, which is some times faster on long rows.
inline double dot_unrolled(const double* a, const double* b, std::size_t n) {
    double s[8] = {};
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8)
        for (std::size_t l = 0; l < 8; ++l) s[l] += a[j + l] * b[j + l];
    double rest = 0;
    for (; j < n; ++j) rest += a[j] * b[j];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + rest;
}
// The same for a^T b and for the size of its terms, sum |a_j b_j|.
inline double dot_unrolled(const double* a, const double* b, std::size_t n, double& size) {
    constexpr std::size_t width = 32;                       // loops long enough for compilers to vectorize them
    double s[width] = {}, t[width] = {}, p[width];
    std::size_t j = 0;
    for (; j + width <= n; j += width) {
        for (std::size_t l = 0; l < width; ++l) p[l] = a[j + l] * b[j + l];
        for (std::size_t l = 0; l < width; ++l) s[l] += p[l];
        for (std::size_t l = 0; l < width; ++l) t[l] += std::fabs(p[l]);
    }
    double sum = 0;
    size = 0;
    for (; j < n; ++j) sum += a[j] * b[j], size += std::fabs(a[j] * b[j]);
    for (std::size_t l = 0; l < width; ++l) sum += s[l], size += t[l];
    return sum;
}
}  // namespace detail

class IncrementalLx {
public:
    enum class Status { Added, Redundant, Incompatible };

    explicit IncrementalLx(std::size_t n, double dep_tol = 1e-10, double res_tol = 1e-8,
                           bool removable = false)
        : n_(n), dep_tol_(resolve_tol(dep_tol, n, n)), res_tol_(res_tol), removable_(removable), C_(n, n),
          x_(n, 0.0), s_(n, 0.0), pk_(n, 0.0) {
        if (removable_) A_ = Matrix(n, n), Binv_ = Matrix(n, n);
        for (std::size_t j = 0; j < n; ++j) free_.push_back(j);
    }

    // Process the equation  a^T x = b.  Same formulas as one step of solve_implicit (Pivoting::Column).
    Status add_equation(const double* a, double b) {
        const std::size_t T = piv_.size();
        const double na = norm(a, n_);
        // s = H a on the unused columns
        for (std::size_t r : free_) {
            double v = a[r];
            const double* Cr = C_.row(r);
            for (std::size_t t = 0; t < T; ++t) v += a[piv_[t]] * Cr[t];
            s_[r] = v;
        }
        const double ri = dot(a, x_.data(), n_) - b;   // how much the equation is violated now
        if (norm_at(s_, free_) <= dep_tol_ * std::max(na, 1e-300)) {
            return detail::equation_holds(ri, b, na, norm(x_), res_tol_) ? Status::Redundant : Status::Incompatible;
        }
        // pivot = unused column with the largest |s_r| (implicit LX)
        std::size_t kpos = 0;
        double best = -1;
        for (std::size_t q = 0; q < free_.size(); ++q)
            if (std::fabs(s_[free_[q]]) > best) best = std::fabs(s_[free_[q]]), kpos = q;
        const std::size_t k = free_[kpos];
        const double sk = s_[k], alpha = ri / sk;
        for (std::size_t t = 0; t < T; ++t) pk_[t] = C_(k, t);
        x_[k] -= alpha;
        for (std::size_t t = 0; t < T; ++t) x_[piv_[t]] -= alpha * pk_[t];
        for (std::size_t r : free_) {
            if (r == k) continue;
            const double f = s_[r] / sk;
            double* Cr = C_.row(r);
            for (std::size_t t = 0; t < T; ++t) Cr[t] -= f * pk_[t];
            Cr[T] = -f;
        }
        if (removable_) {
            // The same exchange on B^{-1}.  With w = B^{-T} a_B the new equation reads
            // y_new = w^T y + s^T x_free;  solve it for x_k and substitute in the other rows.
            Vector w(T, 0.0);
            for (std::size_t t = 0; t < T; ++t)
                for (std::size_t j = 0; j < T; ++j) w[j] += a[piv_[t]] * Binv_(t, j);
            for (std::size_t t = 0; t < T; ++t) {
                const double f = pk_[t] / sk;
                for (std::size_t j = 0; j < T; ++j) Binv_(t, j) -= f * w[j];
                Binv_(t, T) = f;
            }
            for (std::size_t j = 0; j < T; ++j) Binv_(T, j) = -w[j] / sk;
            Binv_(T, T) = 1.0 / sk;
            std::copy(a, a + n_, A_.row(T));
        }
        free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(kpos));
        piv_.push_back(k);
        return Status::Added;
    }
    Status add_equation(const Vector& a, double b) { return add_equation(a.data(), b); }

    // Remove the i-th equation among those ACCEPTED as new (0-based, order of insertion; redundant
    // ones were never stored, so they do not count and do not come back).  The others keep their
    // order.  x does not change: it still satisfies all the equations left.
    void remove_equation(std::size_t i) {
        if (!removable_) throw std::logic_error("absla::IncrementalLx: construct with removable = true");
        const std::size_t T = piv_.size();
        if (i >= T) throw std::out_of_range("absla::IncrementalLx::remove_equation: no such equation");
        std::size_t q = 0;                                  // the unknown that becomes free
        for (std::size_t t = 1; t < T; ++t)
            if (std::fabs(Binv_(t, i)) > std::fabs(Binv_(q, i))) q = t;
        const double pivot = Binv_(q, i);
        // Row q of the table solved for y_i, substituted in the other rows t: subtract f_t * row q.
        Vector f(T);
        for (std::size_t t = 0; t < T; ++t) f[t] = Binv_(t, i) / pivot;
        release_pivot(q, f);
        drop_equation(i);
        refresh_if_inaccurate();
    }

    enum class UpdateStatus {
        Updated,       // all the equations are kept
        RankReduced,   // one equation became redundant (a combination of the others) and was removed
        Incompatible   // the new equations contradict each other: NOTHING was changed
    };
    struct UpdateResult {
        UpdateStatus status;
        std::size_t equation;   // RankReduced: which equation was removed (index before the removal).
                                // Incompatible: one of the equations in contradiction.  Otherwise unused.
    };

    // The accepted equations change from  A x = b  to  (A + u v^T) x = b,  with the same b.
    // u has one entry per ACCEPTED equation (rank() entries, order of insertion), v has n.
    //   one row changes:     u = e_i, v = new row - old row    (if b_i changes too, call solve)
    //   one column changes:  u = new column - old column, v = e_j
    // Redundant equations are not stored, so they cannot follow the change: after the update they may
    // have become independent.  If there were any, add their new version again with add_equation.
    // Needs removable = true.
    UpdateResult rank_one_update(const Vector& u, const Vector& v) {
        if (!removable_) throw std::logic_error("absla::IncrementalLx: construct with removable = true");
        const std::size_t T = piv_.size();
        if (u.size() != T || v.size() != n_) throw std::invalid_argument("absla::IncrementalLx::rank_one_update: wrong sizes");
        // The quantities d, w, s, sigma of the header comment.
        Vector d(T, 0.0), w(T, 0.0);
        double sigma = 1.0, sigma_scale = 1.0;
        for (std::size_t t = 0; t < T; ++t) {
            const double vt = v[piv_[t]];
            const double* Bt = Binv_.row(t);
            d[t] = detail::dot_unrolled(Bt, u.data(), T);
            for (std::size_t j = 0; j < T; ++j) w[j] += Bt[j] * vt;
            sigma += vt * d[t];
            sigma_scale += std::fabs(vt * d[t]);
        }
        double best = -1;
        std::size_t kpos = 0;                               // k = free_[kpos]: the largest |s_k|
        Vector vp(T);                                       // v on the pivot unknowns
        for (std::size_t t = 0; t < T; ++t) vp[t] = v[piv_[t]];
        for (std::size_t j = 0; j < free_.size(); ++j) {
            const std::size_t r = free_[j];
            const double value = v[r] + detail::dot_unrolled(C_.row(r), vp.data(), T);
            s_[r] = value;
            if (std::fabs(value) > best) best = std::fabs(value), kpos = j;
        }
        const double tau = dot(v, x_);                      // A' x - b = tau u  at the present x
        const bool s_zero = norm_at(s_, free_) <= dep_tol_ * norm(v);
        const bool sigma_zero = std::fabs(sigma) <= dep_tol_ * sigma_scale;

        if (s_zero && sigma_zero) {
            // Now  w^T A' = 0.  The right-hand sides must satisfy  w^T b = tau = 0  as well.
            std::size_t i = 0, q = 0;
            for (std::size_t j = 1; j < T; ++j) {
                if (std::fabs(w[j]) > std::fabs(w[i])) i = j;
                if (std::fabs(d[j]) > std::fabs(d[q])) q = j;
            }
            if (std::fabs(tau) > res_tol_ * std::max(norm(v) * norm(x_), 1e-300))
                return {UpdateStatus::Incompatible, i};
            // Express y_i through the other values, y_i = - sum_j (w_j / w_i) y_j, and forget it.
            for (std::size_t t = 0; t < T; ++t) {
                const double g = Binv_(t, i) / w[i];
                for (std::size_t j = 0; j < T; ++j) Binv_(t, j) -= g * w[j];
            }
            // Exchange t with the pivot unknown x_q:  the coefficients of t are -d.
            Vector f(T);
            for (std::size_t t = 0; t < T; ++t) f[t] = d[t] / d[q];
            for (std::size_t j = 0; j < T; ++j) change_row(j, u[j], v);
            release_pivot(q, f);
            drop_equation(i);
            refresh_if_inaccurate();
            return {UpdateStatus::RankReduced, i};          // x is unchanged, because tau = 0
        }

        // Way (ii): after x_k has entered, t has coefficient e_t in row t and c in the row of x_k.
        std::size_t q = T;                                  // T means "x_k itself", that is way (i)
        double c = 0;
        Vector e(T);
        double dmax = 0;
        for (double t : d) dmax = std::max(dmax, std::fabs(t));
        if (!s_zero && std::fabs(sigma) < dmax * best) {
            const std::size_t k = free_[kpos];
            c = sigma / s_[k];
            double largest = std::fabs(c);
            for (std::size_t t = 0; t < T; ++t) {
                e[t] = C_(k, t) * c - d[t];
                if (std::fabs(e[t]) > largest) largest = std::fabs(e[t]), q = t;
            }
        }
        if (q == T) {                                       // (i) Sherman-Morrison, same pivot columns
            for (double& t : d) t /= sigma;
            for (std::size_t t = 0; t < T; ++t)
                for (std::size_t j = 0; j < T; ++j) Binv_(t, j) -= d[t] * w[j];
            for (std::size_t r : free_) {
                double* Cr = C_.row(r);
                for (std::size_t t = 0; t < T; ++t) Cr[t] -= d[t] * s_[r];
            }
        } else {                                            // (ii) x_k takes the place of x_q
            const std::size_t k = free_[kpos], leaving = piv_[q];
            const double sk = s_[k];
            for (std::size_t t = 0; t < T; ++t) pk_[t] = C_(k, t) / sk;
            // Row q after the first exchange; it is what t is expressed with.
            Vector rowq(T);
            for (std::size_t j = 0; j < T; ++j) rowq[j] = Binv_(q, j) - pk_[q] * w[j];
            Vector f(T);                                    // multipliers of row q, all |f_t| <= 1
            for (std::size_t t = 0; t < T; ++t) f[t] = e[t] / e[q];
            f[q] = c / e[q];                                // slot q belongs to x_k from now on
            for (std::size_t t = 0; t < T; ++t) {
                double* Bt = Binv_.row(t);
                if (t == q) for (std::size_t j = 0; j < T; ++j) Bt[j] = -w[j] / sk - f[q] * rowq[j];
                else for (std::size_t j = 0; j < T; ++j) Bt[j] -= pk_[t] * w[j] + f[t] * rowq[j];
            }
            for (std::size_t r : free_) {                   // the same two exchanges on the block C
                if (r == k) continue;
                double* Cr = C_.row(r);
                const double g = Cr[q] - pk_[q] * s_[r];
                for (std::size_t t = 0; t < T; ++t) Cr[t] -= pk_[t] * s_[r] + f[t] * g;
                Cr[q] = -s_[r] / sk - f[q] * g;
            }
            double* Cq = C_.row(leaving);                   // the column of the unknown set free
            for (std::size_t t = 0; t < T; ++t) Cq[t] = f[t];
            piv_[q] = k;
            free_[kpos] = leaving;
        }
        // Remove the residual tau u of the new equations by moving the pivot unknowns only.
        Vector r(T);
        for (std::size_t j = 0; j < T; ++j) r[j] = tau * u[j];
        correct(r);
        for (std::size_t j = 0; j < T; ++j) change_row(j, u[j], v);
        refresh_if_inaccurate();
        return {UpdateStatus::Updated, 0};
    }

    // x <- the basic solution of the accepted equations with right-hand sides b (one entry each):
    // free unknowns zero, x_B = B^{-1} b.  It does not depend on the previous x, so it cures the growth
    // described in "long sequences" and it is also the way to change the right-hand sides.  O(k^2).
    // Needs removable = true.
    void solve(const Vector& b) {
        if (!removable_) throw std::logic_error("absla::IncrementalLx: construct with removable = true");
        if (b.size() != piv_.size()) throw std::invalid_argument("absla::IncrementalLx: one entry per accepted equation");
        x_.assign(n_, 0.0);
        for (std::size_t t = 0; t < piv_.size(); ++t) x_[piv_[t]] = detail::dot_unrolled(Binv_.row(t), b.data(), b.size());
    }
    // x <- x - B^{-1} r  on the pivot unknowns only: the value of equation i decreases by r_i.  With
    // r = A x - b computed from the data it is a step of iterative refinement.  Needs removable = true.
    void correct(const Vector& r) {
        if (!removable_) throw std::logic_error("absla::IncrementalLx: construct with removable = true");
        if (r.size() != piv_.size()) throw std::invalid_argument("absla::IncrementalLx: one entry per accepted equation");
        for (std::size_t t = 0; t < piv_.size(); ++t) x_[piv_[t]] -= detail::dot_unrolled(Binv_.row(t), r.data(), r.size());
    }

    const Vector& x() const { return x_; }                 // satisfies every accepted equation
    std::size_t rank() const { return piv_.size(); }
    // Columns span Null(A_so_far):  A Z = 0,  all solutions are x + Z q.
    Matrix null_space() const {
        Matrix Z(n_, free_.size());
        for (std::size_t q = 0; q < free_.size(); ++q) {
            const std::size_t r = free_[q];
            Z(r, q) = 1.0;
            for (std::size_t t = 0; t < piv_.size(); ++t) Z(piv_[t], q) = C_(r, t);
        }
        return Z;
    }
    // Z^T g, one entry per free unknown (for the gradient g of a function: the REDUCED GRADIENT).
    // Equal to the nonzero part of H g, without forming H or Z.
    Vector reduce(const Vector& g) const {
        Vector q(free_.size());
        for (std::size_t j = 0; j < free_.size(); ++j) {
            q[j] = g[free_[j]];
            const double* Cr = C_.row(free_[j]);
            for (std::size_t t = 0; t < piv_.size(); ++t) q[j] += Cr[t] * g[piv_[t]];
        }
        return q;
    }
    // Z q = H^T q: a direction along which the accepted equations keep their values.
    Vector expand(const Vector& q) const {
        Vector d(n_, 0.0);
        for (std::size_t j = 0; j < free_.size(); ++j) {
            d[free_[j]] = q[j];
            const double* Cr = C_.row(free_[j]);
            for (std::size_t t = 0; t < piv_.size(); ++t) d[piv_[t]] += Cr[t] * q[j];
        }
        return d;
    }
    // lambda = B^{-T} g_B: the coefficients of g = A^T lambda, exact on the pivot columns (these are
    // the multipliers of the reduced gradient method).  Needs removable = true.
    Vector multipliers(const Vector& g) const {
        if (!removable_) throw std::logic_error("absla::IncrementalLx: construct with removable = true");
        Vector lambda(piv_.size(), 0.0);
        for (std::size_t t = 0; t < piv_.size(); ++t)
            for (std::size_t j = 0; j < piv_.size(); ++j) lambda[j] += Binv_(t, j) * g[piv_[t]];
        return lambda;
    }

    // The direction u with  a_i^T u = 1  and  a_j^T u = 0  for the other accepted equations: moving
    // along u changes the value of equation i only.  Column i of B^{-1}.  Needs removable = true.
    Vector release_direction(std::size_t i) const {
        if (!removable_) throw std::logic_error("absla::IncrementalLx: construct with removable = true");
        if (i >= piv_.size()) throw std::out_of_range("absla::IncrementalLx::release_direction: no such equation");
        Vector u(n_, 0.0);
        for (std::size_t t = 0; t < piv_.size(); ++t) u[piv_[t]] = Binv_(t, i);
        return u;
    }

private:
    // The pivot unknown of row q becomes free.  Row q, divided by its pivot, is subtracted from every
    // other row t with multiplier f_t (f_q = 1), in B^{-1} and in C; f is also the column of the new free
    // unknown.  The last pivot takes place q.  Common end of a removal and of a loss of rank.
    void release_pivot(std::size_t q, const Vector& f) {
        const std::size_t T = piv_.size(), last = T - 1, column = piv_[q];
        for (std::size_t t = 0; t < T; ++t) {
            if (t == q) continue;
            for (std::size_t j = 0; j < T; ++j) Binv_(t, j) -= f[t] * Binv_(q, j);
        }
        for (std::size_t r : free_) {
            double* Cr = C_.row(r);
            const double g = Cr[q];
            for (std::size_t t = 0; t < T; ++t) Cr[t] -= f[t] * g;   // entry q is discarded below
            Cr[q] = Cr[last];                               // close the gap: the last pivot takes place q
        }
        double* Cq = C_.row(column);                        // the new free unknown: x_t = ... + f_t x_q
        for (std::size_t t = 0; t < T; ++t) Cq[t] = f[t];
        Cq[q] = Cq[last];
        for (std::size_t j = 0; j < T; ++j) Binv_(q, j) = Binv_(last, j);
        piv_[q] = piv_[last];
        piv_.pop_back();
        free_.push_back(column);
    }
    // Drop equation i: its row of A and its column of B^{-1}, keeping the order of the others.  Call after
    // release_pivot.
    void drop_equation(std::size_t i) {
        const std::size_t last = piv_.size();
        for (std::size_t j = i; j < last; ++j) std::copy(A_.row(j + 1), A_.row(j + 1) + n_, A_.row(j));
        for (std::size_t t = 0; t < last; ++t)
            for (std::size_t j = i; j < last; ++j) Binv_(t, j) = Binv_(t, j + 1);
    }

    void change_row(std::size_t i, double factor, const Vector& v) {
        if (factor == 0) return;                            // most rows, when a single equation changes
        for (std::size_t j = 0; j < n_; ++j) A_(i, j) += factor * v[j];
    }
    // The largest relative error of the table on one test point: free unknowns and values y of the equations
    // equal to 1 or -1, pivot unknowns from the table; then A z must be y.  O(n k), as the change itself.
    double table_error() const {
        const std::size_t T = piv_.size();
        Vector y(T), z(n_), zp(T);                          // zp: the pivot unknowns, z[piv_[t]]
        auto test_value = [](std::size_t j) { return j % 3 == 1 ? -1.0 : 1.0; };
        for (std::size_t j = 0; j < T; ++j) y[j] = test_value(j);
        for (std::size_t t = 0; t < T; ++t) zp[t] = detail::dot_unrolled(Binv_.row(t), y.data(), T);
        for (std::size_t j = 0; j < free_.size(); ++j) {
            const double value = z[free_[j]] = test_value(j);
            const double* Cr = C_.row(free_[j]);
            for (std::size_t t = 0; t < T; ++t) zp[t] += Cr[t] * value;
        }
        for (std::size_t t = 0; t < T; ++t) z[piv_[t]] = zp[t];
        double worst = 0;
        for (std::size_t i = 0; i < T; ++i) {
            double size = 0;
            const double r = detail::dot_unrolled(A_.row(i), z.data(), n_, size) - y[i];
            worst = std::max(worst, std::fabs(r) / (1 + size));
        }
        return worst;
    }
    // See "long sequences" at the top of the file.  x is kept: it does not come from the table.
    void refresh_if_inaccurate() {
        if (piv_.empty() || table_error() <= 1e-13 * std::sqrt(static_cast<double>(n_))) return;
        IncrementalLx fresh(n_, dep_tol_, res_tol_, true);
        for (std::size_t i = 0; i < piv_.size(); ++i)
            if (fresh.add_equation(A_.row(i), 0.0) != Status::Added) return;   // almost dependent: keep the old table
        fresh.x_ = std::move(x_);
        *this = std::move(fresh);
    }

    std::size_t n_;
    double dep_tol_, res_tol_;
    bool removable_;
    Matrix A_;                         // if removable_: the accepted equations, one per row
    Matrix C_;                         // compact Abaffian block (see implicit_lx.hpp)
    Matrix Binv_;                      // if removable_: row t = pivot unknown piv_[t], column = equation
    Vector x_, s_, pk_;
    std::vector<std::size_t> free_, piv_;
};
using IncrementalLX [[deprecated("renamed IncrementalLx")]] = IncrementalLx;   // name until 2.0.0

}  // namespace absla
