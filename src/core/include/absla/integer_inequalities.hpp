// integer_inequalities.hpp - ALL the integer solutions of  A x <= b,  and integer linear programming, when m <= n.
//
// THE PROBLEM
//   m linear inequalities with integer coefficients in n >= m integer unknowns, A of full row rank.  Such a system always
//   has integer solutions; the question is to describe all of them, and to find the one that maximises c^T x.  With more
//   inequalities than unknowns, or dependent rows, integer programming is a much harder problem that is not treated here.
//
// SOURCE
//   [EMS01] Esmaeili, Mahdavi-Amiri, Spedicato, "ABS solution of a class of linear integer inequalities and integer LP
//           problems", Optim. Methods Softw. 16 (2001) 179-192.  It is the integer form of explicit_inequalities.hpp.
//
// THE FORMULA  (Theorem 3.2 of the paper)
//   The integer ABS method (diophantine.hpp) gives integer directions P with A P = L lower triangular (here the Hermite
//   form) and a basis N of the integer null space of A.  A x takes exactly the values y = L alpha, alpha integer: they form
//   a lattice Lambda, and only one vector of Z^m out of  delta = det L  belongs to it.  So the slacks b - A x are not
//   free, as they are over the reals.  But if we change slack j by a suitable k_j we stay in the lattice: there is an
//   integer vector M_j with
//             A M_j = k_j e_j ,       and k_j = delta always works (Cramer's rule).
//   Hence the solutions repeat with period k_j, and it is enough to know those whose slacks are smaller than the periods:
//
//        { x integer : A x <= b }  =  { xbar - M eta + N^T q  :  eta >= 0 and q integer vectors }
//             xbar = one of the finitely many solutions, modulo N, with   0 <= b - A xbar < k      (the CELL)
//
//   Every solution comes from exactly one point of the cell, one eta and one q.
//
// INTEGER LINEAR PROGRAMMING  (Theorem 3.3)       solve_integer_lp()
//   max c^T x  subject to  A x <= b.   If c is not a combination of the rows of A, or if in c = A^T u some u_j < 0, the objective
//   is unbounded.  Otherwise   c^T x = u^T b - u^T t,  with  t = b - A x >= 0  the slacks: we must find the cheapest t >= 0
//   such that b - t is in the lattice.  The best point of the cell is optimal for the whole problem.
//
// WHAT IS DIFFERENT FROM THE PAPER
//   * The paper searches the cell, and suggests direct search.  With its periods k_j = delta the cell has delta^(m-1)
//     points: far too many already for delta = 100, m = 6.  (The paper says "at most delta^m" and then "delta^m is the
//     number"; the exact number is delta^(m-1), because the box contains a whole number of periods of the lattice.)
//     We take the smallest k_j instead of delta, which gives a smaller cell: prod(k_j) / delta points.
//   * We do not search the cell.  What matters of t is only its class in Z^m / Lambda, a finite abelian group with delta
//     elements: the problem is a SHORTEST PATH from the class of 0 to that of b, where adding 1 to t_j is a step of
//     cost u_j.  This is Gomory's group problem (Linear Algebra Appl. 2 (1969) 451-558); the cyclic recursion used here
//     takes about 2 m delta steps.  It is not an ABS method: ABS gives the lattice.
//   * We can also search the slacks one at a time, abandoning those already worse than the best point known.  It is exact as
//     well and usually visits a small part of the group, so it is tried first; but it can take exponential time.  After
//     about the time that the table needs we stop it and use the table; when delta is too large for a table, a limit on the
//     steps stops it.
//   * The rows with u_j = 0 are left out while optimising: delta can only become smaller.  Afterwards M_j moves the point
//     inside the inequality j without changing the objective nor the other slacks.
//   * Theorem 3.3 says that an optimal problem has infinitely many solutions.  It is so unless m = n and all the u_j are
//     positive: then the optimal points are finitely many.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "diophantine.hpp"

namespace absla {

// The solutions of A x <= b in the form   x = xbar - M eta + null_space^T q.
struct IntegerPolyhedron {
    bool full_rank = false;     // false: dependent rows (always so if m > n), nothing below is valid
    std::size_t rank = 0;
    IntegerVector point;        // a solution, in the cell: each slack in its turn as small as possible
    IntegerMatrix M;            // n x m:  A M = diag(period)
    IntegerVector period;       // the k_j > 0
    IntegerMatrix null_space;   // rows: a basis of the integer vectors with A x = 0, n - m of them
    BigInt delta;               // det L: the lattice of the values of A x has one vector out of delta
    BigInt cell_points;         // number of points of the cell, prod(period) / delta
    IntegerMatrix L, P;         // A P = L in Hermite form, P is n x m
    IntegerVector b;

    // Calls f(xbar) for each point of the cell, until f returns false.  Returns true if it reached the end.
    template <class F>
    bool for_each_cell_point(F&& f) const {
        require();
        const std::size_t m = L.rows;
        // y = b - t = L alpha is chosen one component at a time: given the first i alphas, the possible values of t_i are
        // spaced by L(i,i), starting from the remainder of the division.
        IntegerVector alpha(m), t(m), rest(m);
        const auto open = [&](std::size_t i) {
            rest[i] = b[i];
            for (std::size_t j = 0; j < i; ++j) rest[i] -= L(i, j) * alpha[j];
            alpha[i] = floor_div(rest[i], L(i, i));
            t[i] = rest[i] - alpha[i] * L(i, i);
        };
        if (m == 0) return f(point);
        std::size_t i = 0;
        open(0);
        for (;;) {
            if (t[i] < period[i]) {
                if (i + 1 < m) {
                    open(++i);
                    continue;
                }
                if (!f(from_alpha(alpha))) return false;
            } else {
                if (i == 0) return true;
                --i;
            }
            t[i] += L(i, i);
            alpha[i] -= BigInt(1);
        }
    }
    // The solution given by a point of the cell, eta >= 0 (size m) and q (size n - m).
    IntegerVector solution(IntegerVector xbar, const IntegerVector& eta, const IntegerVector& q) const {
        require();
        if (xbar.size() != M.rows || eta.size() != M.cols || q.size() != null_space.rows)
            throw std::invalid_argument("absla::IntegerPolyhedron::solution: wrong sizes");
        for (std::size_t j = 0; j < M.rows; ++j) {
            for (std::size_t i = 0; i < M.cols; ++i) xbar[j] -= M(j, i) * eta[i];
            for (std::size_t i = 0; i < null_space.rows; ++i) xbar[j] += null_space(i, j) * q[i];
        }
        return xbar;
    }
    // P alpha, made short with the null space.
    IntegerVector from_alpha(const IntegerVector& alpha) const {
        IntegerVector x = multiply(P, alpha);
        shorten(x);
        return x;
    }
    void shorten(IntegerVector& x) const {
        std::vector<IntegerVector> basis;
        for (std::size_t i = 0; i < null_space.rows; ++i) basis.push_back(null_space.row(i));
        absla::shorten({&x}, basis);
    }
    void require() const {
        if (!full_rank) throw std::logic_error("absla::IntegerPolyhedron: A has no full row rank");
    }
};

namespace detail {

// The values L alpha <= b, each component in its turn as large as possible: returns alpha.
inline IntegerVector largest_lattice_point(const IntegerMatrix& L, const IntegerVector& b) {
    IntegerVector alpha(L.rows);
    for (std::size_t i = 0; i < L.rows; ++i) {
        BigInt v = b[i];
        for (std::size_t j = 0; j < i; ++j) v -= L(i, j) * alpha[j];
        alpha[i] = floor_div(v, L(i, i));
    }
    return alpha;
}

inline BigInt diagonal_product(const IntegerMatrix& L) {
    BigInt d(1);
    for (std::size_t i = 0; i < L.rows; ++i) d *= L(i, i);
    return d;
}

}  // namespace detail

// All the integer solutions of A x <= b.  With minimal_periods = false the periods are all delta, as in the paper.
inline IntegerPolyhedron solve_integer_inequalities(const IntegerMatrix& A, const IntegerVector& b,
                                                    const DiophantineOptions& options = {}, bool minimal_periods = true) {
    const std::size_t m = A.rows, n = A.cols;
    if (b.size() != m) throw std::invalid_argument("absla::solve_integer_inequalities: wrong size of b");
    IntegerPolyhedron s;
    HermiteForm h = hermite_normal_form(A, options);
    s.rank = h.rank;
    if (h.rank < m) return s;
    s.full_rank = true;
    s.b = b;
    s.L = std::move(h.L);
    s.P = IntegerMatrix(n, m);
    s.null_space = IntegerMatrix(n - m, n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j) s.P(i, j) = h.U(i, j);
        for (std::size_t j = m; j < n; ++j) s.null_space(j - m, i) = h.U(i, j);
    }
    s.delta = detail::diagonal_product(s.L);
    s.point = s.from_alpha(detail::largest_lattice_point(s.L, b));

    // delta L^{-1} e_j is an integer vector (Cramer).  Divided by what it has in common with delta, it gives the smallest k_j
    // for which L alpha = k_j e_j has an integer solution.
    s.M = IntegerMatrix(n, m);
    s.period.assign(m, BigInt(0));
    BigInt product(1);
    std::vector<IntegerVector> columns(m);
    for (std::size_t j = 0; j < m; ++j) {
        IntegerVector alpha(m);
        BigInt common = s.delta;
        for (std::size_t i = j; i < m; ++i) {
            BigInt v = i == j ? s.delta : BigInt(0);
            for (std::size_t k = j; k < i; ++k) v -= s.L(i, k) * alpha[k];
            alpha[i] = v / s.L(i, i);
            common = gcd(common, alpha[i]);
        }
        if (!minimal_periods) common = BigInt(1);
        for (BigInt& t : alpha) t /= common;
        s.period[j] = s.delta / common;
        product *= s.period[j];
        columns[j] = multiply(s.P, alpha);
    }
    s.cell_points = product / s.delta;
    std::vector<IntegerVector> basis;
    for (std::size_t i = 0; i < n - m; ++i) basis.push_back(s.null_space.row(i));
    std::vector<IntegerVector*> all;
    for (IntegerVector& v : columns) all.push_back(&v);
    shorten(all, basis);
    for (std::size_t j = 0; j < m; ++j)
        for (std::size_t i = 0; i < n; ++i) s.M(i, j) = columns[j][i];
    return s;
}

// ---- integer linear programming --------------------------------------------------------------------------------------

struct IntegerLpOptions {
    DiophantineOptions lattice;
    std::int64_t max_group = 2000000;    // largest delta for which the table of the group is used (about 13 bytes each)
    std::int64_t max_nodes = 5000000;    // steps of the search used beyond it
    bool search_first = true;            // try the search before the table, for a time not above that of the table
};

enum class IntegerLpStatus {
    Optimal,
    Unbounded,      // x is a solution of the constraints, and so is x + k ray for every integer k >= 0;  c^T ray > 0
    RankDeficient,  // the rows of A are dependent: this method does not apply
    StepLimit,      // the search stopped: x satisfies the constraints, c^T x <= optimum <= bound
    NoSolution      // only with equations: they have no integer solution
};

struct IntegerLpResult {
    IntegerLpStatus status = IntegerLpStatus::RankDeficient;
    IntegerVector x;
    BigInt value;                 // c^T x
    BigInt bound;                 // floor(u^T b), the optimum of the real problem rounded down (not if Unbounded)
    IntegerVector ray;            // if Unbounded
    IntegerVector multipliers;    // c = A^T u with u_j = multipliers[j] / denominator (not if c is not such a combination)
    BigInt denominator{1};
    std::int64_t steps = 0;       // elements of the group visited, or nodes of the search
    bool by_group = false;        // which of the two methods gave the answer
};

namespace detail {

// The cheapest t >= 0 with b - t in the lattice L Z^m, for costs w > 0, by the table of the group Z^m / L Z^m.
//   Each class has one representative r with 0 <= r_i < L(i,i).  Where L(i,i) = 1 it is 0, so only the other rows count: they
//   are at most log2(delta).  The representatives are numbered like the digits of a number with bases L(i,i).
class LatticeGroup {
public:
    LatticeGroup(const IntegerMatrix& L, std::int64_t order) : L_(L), order_(order) {
        for (std::size_t i = 0; i < L.rows; ++i)
            if (L(i, i) != BigInt(1)) rows_.push_back(i);
        for (std::size_t a : rows_) {
            base_.push_back(L(a, a).to_int64());
            for (std::size_t c : rows_) l_.push_back(c <= a ? L(a, c).to_int64() : 0);
        }
    }
    // The class of a vector.
    std::vector<std::int64_t> reduce(IntegerVector t) const {
        for (std::size_t i = 0; i < L_.rows; ++i) {
            const BigInt q = floor_div(t[i], L_(i, i));
            if (q.is_zero()) continue;
            for (std::size_t k = i; k < L_.rows; ++k) t[k] -= q * L_(k, i);
        }
        std::vector<std::int64_t> r;
        for (std::size_t i : rows_) r.push_back(t[i].to_int64());
        return r;
    }
    std::int64_t index(const std::vector<std::int64_t>& r) const {
        std::int64_t k = 0;
        for (std::size_t a = 0; a < r.size(); ++a) k = k * base_[a] + r[a];
        return k;
    }
    // r <- r + g, back to the representative.  The quotients are at most 2^(number of rows): no overflow.
    void add(std::vector<std::int64_t>& r, const std::vector<std::int64_t>& g) const {
        const std::size_t d = r.size();
        for (std::size_t a = 0; a < d; ++a) r[a] += g[a];
        for (std::size_t a = 0; a < d; ++a) {
            if (r[a] >= 0 && r[a] < base_[a]) continue;
            std::int64_t q = r[a] / base_[a];
            if (r[a] % base_[a] < 0) --q;
            for (std::size_t c = a; c < d; ++c) r[c] -= q * l_[c * d + a];
        }
    }
    // Shortest path.  Cost is int64_t when no sum can overflow, BigInt otherwise.
    //   One generator e_j at a time: how many times to use it, given the best costs with the previous ones?  Its multiples
    //   split the group into cycles; two turns around each cycle carry the best cost everywhere.
    template <class Cost>
    std::vector<std::int64_t> cheapest(const std::vector<Cost>& w, const IntegerVector& b, std::int64_t& steps) const {
        const std::size_t m = L_.rows, N = static_cast<std::size_t>(order_);
        constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
        std::vector<Cost> cost(N, Cost(0));
        std::vector<std::uint32_t> last(N, none);        // last step of the best path; none: not reached (or the start)
        std::vector<std::vector<std::int64_t>> g;
        for (std::size_t j = 0; j < m; ++j) {
            IntegerVector e(m);
            e[j] = BigInt(1);
            g.push_back(reduce(std::move(e)));
        }
        const auto reached = [&](std::size_t k) { return k == 0 || last[k] != none; };
        std::vector<std::int64_t> digits(rows_.size());
        for (std::size_t j = 0; j < m; ++j) {
            if (index(g[j]) == 0) continue;
            std::vector<char> seen(N, 0);
            for (std::size_t start = 0; start < N; ++start) {
                if (seen[start]) continue;
                std::int64_t rest = std::int64_t(start);
                for (std::size_t a = digits.size(); a-- > 0; rest /= base_[a]) digits[a] = rest % base_[a];
                for (int turn = 0; turn < 2; ++turn) {
                    std::size_t k = start;
                    do {
                        seen[k] = 1;
                        ++steps;
                        add(digits, g[j]);
                        const std::size_t next = static_cast<std::size_t>(index(digits));
                        if (reached(k)) {
                            Cost c = cost[k] + w[j];
                            if (!reached(next) || c < cost[next]) {
                                cost[next] = std::move(c);
                                last[next] = static_cast<std::uint32_t>(j);
                            }
                        }
                        k = next;
                    } while (k != start);
                }
            }
        }
        // Back from the class of b to that of 0.
        std::vector<std::int64_t> t(m, 0), r = reduce(b);
        for (std::vector<std::int64_t>& v : g)
            for (std::int64_t& c : v) c = -c;
        while (index(r) != 0) {
            const std::uint32_t j = last[static_cast<std::size_t>(index(r))];
            ++t[j];
            add(r, g[j]);
        }
        return t;
    }

private:
    const IntegerMatrix& L_;
    std::int64_t order_;
    std::vector<std::size_t> rows_;
    std::vector<std::int64_t> base_, l_;
};

// The same problem by depth-first search on t_1, t_2, ...  Returns the best alpha (b - t = L alpha); complete = false if it stopped.
inline IntegerVector cheapest_by_search(const IntegerMatrix& L, const IntegerVector& w, const IntegerVector& b,
                                        std::int64_t max_nodes, std::int64_t& nodes, bool& complete) {
    const std::size_t m = L.rows;
    IntegerVector alpha(m), t(m), spent(m + 1);      // spent[i]: cost of t_1..t_i
    IntegerVector best = largest_lattice_point(L, b);
    BigInt best_cost(0);
    for (std::size_t i = 0; i < m; ++i) {
        BigInt y(0);
        for (std::size_t j = 0; j <= i; ++j) y += L(i, j) * best[j];
        best_cost += w[i] * (b[i] - y);
    }
    const auto open = [&](std::size_t i) {
        BigInt v = b[i];
        for (std::size_t j = 0; j < i; ++j) v -= L(i, j) * alpha[j];
        alpha[i] = floor_div(v, L(i, i));
        t[i] = v - alpha[i] * L(i, i);
    };
    complete = true;
    if (m == 0) return best;
    std::size_t i = 0;
    open(0);
    for (;;) {
        if (++nodes > max_nodes) {
            complete = false;
            return best;
        }
        spent[i + 1] = spent[i] + w[i] * t[i];
        if (spent[i + 1] < best_cost) {
            if (i + 1 < m) {
                open(++i);
                continue;
            }
            best_cost = spent[m];
            best = alpha;
        }
        // Too expensive, or a complete t: larger values of the same t_i are worse, so change the previous one.
        if (i == 0) return best;
        --i;
        t[i] += L(i, i);
        alpha[i] -= BigInt(1);
    }
}

}  // namespace detail

// max c^T x  subject to  A x <= b,  x integer, with independent rows (m <= n).
inline IntegerLpResult solve_integer_lp(const IntegerVector& c, const IntegerMatrix& A, const IntegerVector& b,
                                        const IntegerLpOptions& options = {}) {
    const std::size_t m = A.rows, n = A.cols;
    if (c.size() != n) throw std::invalid_argument("absla::solve_integer_lp: wrong size of c");
    IntegerLpResult r;
    const IntegerPolyhedron s = solve_integer_inequalities(A, b, options.lattice);
    if (!s.full_rank) return r;

    // Theorem 3.3 (a): the objective changes along the null space.
    r.x = s.point;
    for (std::size_t i = 0; i < n - m; ++i) {
        IntegerVector v = s.null_space.row(i);
        const int sign = dot(c, v).sign();
        if (sign == 0) continue;
        if (sign < 0)
            for (BigInt& t : v) t = -t;
        r.status = IntegerLpStatus::Unbounded;
        r.ray = std::move(v);
        r.value = dot(c, r.x);
        return r;
    }
    // u_j = c^T M_j / k_j, written with the common denominator delta.
    IntegerVector u(m);
    BigInt common = s.delta;
    for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t i = 0; i < n; ++i) u[j] += c[i] * s.M(i, j);
        u[j] *= s.delta / s.period[j];
        common = gcd(common, u[j]);
    }
    for (BigInt& t : u) t /= common;
    r.multipliers = u;
    r.denominator = s.delta / common;
    for (std::size_t j = 0; j < m; ++j)
        if (u[j].sign() < 0) {                                       // (b)
            r.status = IntegerLpStatus::Unbounded;
            for (std::size_t i = 0; i < n; ++i) r.ray.push_back(-s.M(i, j));
            r.value = dot(c, r.x);
            return r;
        }
    r.bound = floor_div(dot(u, b), r.denominator);

    // (c): only the rows with u_j > 0 matter.  The most expensive slacks come first: the search fixes them first, and in a
    // Hermite form the large diagonal elements tend to be the last.
    std::vector<std::size_t> active;
    for (std::size_t j = 0; j < m; ++j)
        if (u[j].sign() > 0) active.push_back(j);
    std::stable_sort(active.begin(), active.end(), [&](std::size_t p, std::size_t q) { return u[q] < u[p]; });
    const std::size_t k = active.size();
    IntegerMatrix B(k, n);
    IntegerVector d(k), w(k);
    BigInt weight(0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < n; ++j) B(i, j) = A(active[i], j);
        d[i] = b[active[i]];
        weight = gcd(weight, u[active[i]]);
    }
    for (std::size_t i = 0; i < k; ++i) w[i] = u[active[i]] / weight;
    const HermiteForm h = hermite_normal_form(B, options.lattice);
    const BigInt order = detail::diagonal_product(h.L);

    IntegerVector alpha;
    bool complete = false;
    const bool table = order <= BigInt(static_cast<long long>(std::min<std::int64_t>(options.max_group, 4000000000LL)));
    if (!table || options.search_first) {
        // One node of the search costs as much as 8 steps of the table, which takes 2 k delta of them.
        const std::int64_t nodes =
            table ? std::min<std::int64_t>(options.max_nodes, order.to_int64() / 4 * static_cast<std::int64_t>(k)) : options.max_nodes;
        alpha = detail::cheapest_by_search(h.L, w, d, nodes, r.steps, complete);
    }
    if (table && !complete) {
        complete = true;
        r.by_group = true;
        const detail::LatticeGroup group(h.L, order.to_int64());
        std::vector<std::int64_t> t;
        // The best path visits each class once at most, so its cost is below order * max(w).
        if (k == 0) {
        } else if ((order * w[0]).bits() < 62) {
            std::vector<std::int64_t> cost;
            for (const BigInt& v : w) cost.push_back(v.to_int64());
            t = group.cheapest(cost, d, r.steps);
        } else {
            t = group.cheapest(w, d, r.steps);
        }
        for (std::size_t i = 0; i < k; ++i) d[i] -= BigInt(static_cast<long long>(t[i]));
        alpha = detail::largest_lattice_point(h.L, d);              // now d is in the lattice: an equality
    }
    for (std::size_t i = 0; i < n; ++i) {
        r.x[i] = BigInt(0);
        for (std::size_t j = 0; j < k; ++j) r.x[i] += h.U(i, j) * alpha[j];
    }
    // The rows left out: slack between 0 and k_j - 1.
    for (std::size_t j = 0; j < m; ++j) {
        if (u[j].sign() != 0) continue;
        BigInt slack = b[j];
        for (std::size_t i = 0; i < n; ++i) slack -= A(j, i) * r.x[i];
        const BigInt q = floor_div(slack, s.period[j]);
        for (std::size_t i = 0; i < n; ++i) r.x[i] += q * s.M(i, j);
    }
    s.shorten(r.x);
    r.value = dot(c, r.x);
    r.status = complete || r.value == r.bound ? IntegerLpStatus::Optimal : IntegerLpStatus::StepLimit;
    return r;
}

// max c^T x  subject to  A x = b,  x integer (section 2.2 of the paper), A of any shape and rank.  There are only two cases: c^T x is
// the same for all the solutions, or it is unbounded.
inline IntegerLpResult solve_integer_lp_equalities(const IntegerVector& c, const IntegerMatrix& A, const IntegerVector& b,
                                                   const DiophantineOptions& options = {}) {
    if (c.size() != A.cols) throw std::invalid_argument("absla::solve_integer_lp_equalities: wrong size of c");
    IntegerLpResult r;
    DiophantineResult d = solve_diophantine(A, b, options);
    r.status = IntegerLpStatus::NoSolution;
    if (d.status != DiophantineStatus::Solved) return r;
    r.x = std::move(d.x);
    r.value = r.bound = dot(c, r.x);
    r.status = IntegerLpStatus::Optimal;
    for (std::size_t i = 0; i < d.null_space.rows; ++i) {
        IntegerVector v = d.null_space.row(i);
        const int sign = dot(c, v).sign();
        if (sign == 0) continue;
        if (sign < 0)
            for (BigInt& t : v) t = -t;
        r.ray = std::move(v);
        r.status = IntegerLpStatus::Unbounded;
        break;
    }
    return r;
}

}  // namespace absla
