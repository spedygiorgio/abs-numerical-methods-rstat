// diophantine.hpp - integer ABS methods: all the INTEGER solutions of A x = b, and the Hermite form.
//
// THE PROBLEM
//   A (m x n) and b have integer entries, and only integer vectors x are accepted.  This is harder
//   than the real problem: 2 x = 3 has a real solution but no integer one, while 6 x + 10 y = 4 has
//   infinitely many.  Rounding a real solution does not work.
//
// SOURCES
//   [NM01] Esmaeili, Mahdavi-Amiri, Spedicato, A class of ABS algorithms for Diophantine linear
//          systems, Numer. Math. 90 (2001) 101-115.  Egervary (1955) had the homogeneous case.
//   [CEJOR10] Spedicato, Bodon, Xia, Mahdavi-Amiri, CEJOR 18 (2010) 73-95, section 12.
//   Rosser's algorithm for one equation (1941, 1952) is described in [NM01], section 3.
//
// THE IDEA, FOR READERS WHO KNOW THE ABS METHOD (core.hpp)
//   One equation a^T x = beta has integer solutions if and only if gcd(a) divides beta.  At step i
//   the ABS method has a solution x_i of the first i-1 equations and the matrix H_i whose rows
//   generate all the solutions of the homogeneous equations.  With s = H_i a_i:
//        delta = gcd(s)                    the gcd of the residual equation
//        z such that z^T s = delta         it exists, and Rosser's algorithm finds it
//        p = H_i^T z,  a_i^T p = delta     integer search direction
//        x_{i+1} = x_i - (tau / delta) p   tau = a_i^T x_i - b_i;  integer iff delta divides tau
//        H_{i+1} = H_i - s z^T H_i / delta integer, because delta divides every s_k
//   [NM01] proves that the system has integer solutions if and only if delta divides tau at every
//   step, and that all of them are x + H^T q with q any integer vector.
//
// TWO FORMS OF THE SAME METHOD
//   solve_diophantine_abaffian   the algorithm of [NM01] as printed, with the n x n matrix H.  The
//                                n rows of the final H generate the integer null space, but they are
//                                more than needed, and one CANNOT just keep n-r independent rows
//                                (counterexample in [NM01], section 5, repeated in the tests).
//   solve_diophantine            compact form, recommended: it keeps only n-i rows, which are always a
//                                BASIS of the integer null space.
//   Why the compact form is still the same method (our own short proof, not taken from the paper).
//   Rosser's algorithm gives a unimodular U with U s = (delta, 0, ..., 0)^T, whose first row is z^T.
//   The rows of U H_i are p^T followed by n-i rows orthogonal to a_i, and these last rows are kept.
//   The rows y^T U H_i orthogonal to a_i are those with y_1 = 0, so they generate all the integer
//   vectors y^T H_i with y^T s = 0.  The rows of H_{i+1} generate the same set: the matrix
//   I - s z^T / delta sends every y^T to a vector orthogonal to s and leaves such vectors unchanged.
//
// SIZE OF THE NUMBERS
//   The entries may grow a lot during the computation; [NM01] leaves this as an open question.
//   Hence BigInt, and the option Reduction (see lattice_reduction.hpp).  docs/INTEGER_ABS.md has
//   measurements.
#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bigint.hpp"
#include "lattice_reduction.hpp"

namespace absla {

// How the greatest common divisor of several numbers is computed.
enum class GcdRule {
    Rosser,      // subtract the second largest number from the largest: keeps the multipliers small
    Blankinship  // subtract the smallest number from all the others: fewer passes, larger multipliers
};

// When the null-space basis is replaced by an equivalent one with short vectors (LLL).
enum class Reduction {
    None,      // the pure ABS method
    Final,     // once, at the end: short results, but the intermediate numbers still grow
    EveryStep  // after each equation: the intermediate numbers stay small too
};

namespace detail {

// Unimodular row operations that turn s into (0, ..., delta, ..., 0) with delta = gcd(s) > 0; the
// same operations are applied to `rows`.  Returns the position of delta, or s.size() if s = 0.
inline std::size_t eliminate_to_gcd(IntegerVector& s, std::vector<IntegerVector>& rows, GcdRule rule) {
    const std::size_t n = s.size();
    // Changing the sign of an unknown makes all the coefficients nonnegative.
    for (std::size_t k = 0; k < n; ++k)
        if (s[k].sign() < 0) {
            s[k] = -s[k];
            for (BigInt& t : rows[k]) t = -t;
        }
    const auto subtract = [&](std::size_t k, std::size_t pivot) {
        BigInt q, r;
        BigInt::divide(s[k], s[pivot], q, r);
        subtract_multiple(rows[k], q, rows[pivot]);
        s[k] = r;
    };
    for (;;) {
        // The largest number, the second largest and the smallest nonzero one.
        std::size_t first = n, second = n, smallest = n;
        for (std::size_t k = 0; k < n; ++k) {
            if (s[k].is_zero()) continue;
            if (first == n || s[first] < s[k]) {
                second = first;
                first = k;
            } else if (second == n || s[second] < s[k]) {
                second = k;
            }
            if (smallest == n || s[k] < s[smallest]) smallest = k;
        }
        if (second == n) return first;  // at most one nonzero number is left: it is the gcd
        if (rule == GcdRule::Rosser) {
            subtract(first, second);
        } else {
            for (std::size_t k = 0; k < n; ++k)
                if (k != smallest && !s[k].is_zero()) subtract(k, smallest);
        }
    }
}

}  // namespace detail

// ---- one equation ---------------------------------------------------------------------------

// gcd(s) and multipliers z with z^T s = gcd(s) (zero vector if s = 0).
struct GcdCombination {
    BigInt gcd;
    IntegerVector z;
};
inline GcdCombination gcd_combination(IntegerVector s, GcdRule rule = GcdRule::Rosser) {
    const IntegerMatrix I = IntegerMatrix::identity(s.size());
    std::vector<IntegerVector> U;
    for (std::size_t k = 0; k < s.size(); ++k) U.push_back(I.row(k));
    const std::size_t p = detail::eliminate_to_gcd(s, U, rule);
    if (p == s.size()) return {BigInt(0), IntegerVector(s.size())};
    return {s[p], U[p]};
}

// ---- the compact integer ABS step --------------------------------------------------------------

// Basis of the integer null space of the equations added so far.
class IntegerNullSpace {
public:
    explicit IntegerNullSpace(std::size_t n, GcdRule rule = GcdRule::Rosser, Reduction reduction = Reduction::None)
        : rule_(rule), reduction_(reduction) {
        const IntegerMatrix I = IntegerMatrix::identity(n);
        for (std::size_t k = 0; k < n; ++k) rows_.push_back(I.row(k));
    }
    // Adds the row a^T.  Returns false, changing nothing, if a depends linearly on the previous
    // rows.  Otherwise p is the ABS search direction: a^T p = delta > 0 and p is orthogonal to
    // all the previous rows.
    bool add(const IntegerVector& a, IntegerVector& p, BigInt& delta) {
        IntegerVector s;
        for (const IntegerVector& h : rows_) s.push_back(dot(h, a));
        const std::size_t k = detail::eliminate_to_gcd(s, rows_, rule_);
        if (k == rows_.size()) return false;
        delta = s[k];
        for (const IntegerVector& h : rows_) largest_ = std::max(largest_, max_bits(h));
        p = std::move(rows_[k]);
        rows_.erase(rows_.begin() + std::ptrdiff_t(k));
        if (reduction_ == Reduction::EveryStep && !rows_.empty()) {
            detail::IntegerGramSchmidt g(rows_);
            detail::lll_reduce(g);
            detail::shorten(p, g);
            d_ = std::move(g.d);                             // for `shorten`: computing them again costs as much as LLL
            lambda_ = std::move(g.lambda);
        }
        return true;
    }
    // With Reduction::EveryStep: makes v short by subtracting vectors of the basis.  To be called after `add` has returned
    // true and before basis() is changed.
    void shorten(IntegerVector& v) {
        if (rows_.empty()) return;
        detail::IntegerGramSchmidt g(rows_, std::move(d_), std::move(lambda_));
        detail::shorten(v, g);
        d_ = std::move(g.d);
        lambda_ = std::move(g.lambda);
    }
    // Rows of the basis, n - rank of them.
    std::vector<IntegerVector>& basis() { return rows_; }
    // Size in bits of the largest entry met so far.
    std::size_t largest_bits() const { return largest_; }

private:
    std::vector<IntegerVector> rows_;
    std::vector<BigInt> d_;                                  // Gram-Schmidt numbers of rows_ (lattice_reduction.hpp)
    std::vector<std::vector<BigInt>> lambda_;
    GcdRule rule_;
    Reduction reduction_;
    std::size_t largest_ = 1;
};

// ---- linear Diophantine systems ----------------------------------------------------------------

struct DiophantineOptions {
    GcdRule gcd_rule = GcdRule::Rosser;
    Reduction reduction = Reduction::EveryStep;
};

enum class DiophantineStatus {
    Solved,
    NoIntegerSolution,  // the equations up to `failed_row` have real solutions, but no integer one
    Inconsistent        // `failed_row` contradicts the previous ones: no real solution either
};

struct DiophantineResult {
    DiophantineStatus status = DiophantineStatus::Solved;
    IntegerVector x;            // an integer solution (empty if there is none)
    IntegerMatrix null_space;   // rows: all the solutions are x + null_space^T q, q integer
    std::size_t rank = 0;       // number of independent equations
    std::vector<std::size_t> dependent_rows;  // equations that follow from the previous ones
    std::size_t failed_row = 0;     // meaningful only if status != Solved
    std::size_t largest_bits = 0;        // size of the largest intermediate entry of x, p and the basis
};

// All the integer solutions of A x = b, compact form.  The rows of null_space are a basis.
inline DiophantineResult solve_diophantine(const IntegerMatrix& A, const IntegerVector& b,
                                           const DiophantineOptions& options = {}) {
    if (b.size() != A.rows) throw std::invalid_argument("solve_diophantine: wrong size of b");
    DiophantineResult r;
    IntegerVector x(A.cols), p;
    BigInt delta, alpha, rest;
    IntegerNullSpace H(A.cols, options.gcd_rule, options.reduction);
    for (std::size_t i = 0; i < A.rows; ++i) {
        const IntegerVector a = A.row(i);
        const BigInt tau = dot(a, x) - b[i];
        if (!H.add(a, p, delta)) {
            if (tau.is_zero()) {
                r.dependent_rows.push_back(i);
                continue;
            }
            r.status = DiophantineStatus::Inconsistent;
        } else {
            ++r.rank;
            BigInt::divide(tau, delta, alpha, rest);
            if (!rest.is_zero()) r.status = DiophantineStatus::NoIntegerSolution;
        }
        if (r.status != DiophantineStatus::Solved) {
            r.failed_row = i;
            r.largest_bits = std::max(r.largest_bits, H.largest_bits());
            return r;
        }
        subtract_multiple(x, alpha, p);
        r.largest_bits = std::max(r.largest_bits, max_bits(x));
        if (options.reduction == Reduction::EveryStep) H.shorten(x);
    }
    if (options.reduction == Reduction::Final) {
        lll_reduce(H.basis());
        shorten({&x}, H.basis());
    }
    r.largest_bits = std::max(r.largest_bits, H.largest_bits());
    r.x = std::move(x);
    r.null_space = IntegerMatrix(H.basis());
    r.null_space.cols = A.cols;  // also when the basis is empty
    return r;
}

// ---- the algorithm of [NM01] with the full n x n Abaffian ----------------------------------------

// H = H - (H a)(w^T H) / (w^T H a) for an integer H.  w must satisfy w^T H a = gcd(H a).
inline void update_integer_abaffian(IntegerMatrix& H, const IntegerVector& a, const IntegerVector& w) {
    const IntegerVector s = multiply(H, a), wH = multiply(transpose(H), w);
    const BigInt delta = dot(w, s);
    BigInt g;
    for (const BigInt& t : s) g = gcd(g, t);
    if (g.is_zero() || delta != g)
        throw std::invalid_argument("update_integer_abaffian: w^T H a is not the gcd of H a");
    for (std::size_t i = 0; i < H.rows; ++i) {
        const BigInt q = s[i] / delta;
        if (q.is_zero()) continue;
        for (std::size_t j = 0; j < H.cols; ++j) H(i, j) -= q * wH[j];
    }
}

// The algorithm on page 110 of [NM01], with z_i = w_i from the chosen gcd rule.  H1 must be
// unimodular and x1 integer (both arbitrary).  In the result null_space is the n x n Abaffian:
// its rows generate the integer null space but are not independent.
inline DiophantineResult solve_diophantine_abaffian(const IntegerMatrix& A, const IntegerVector& b,
                                                    IntegerMatrix H1, IntegerVector x1,
                                                    GcdRule rule = GcdRule::Rosser) {
    const std::size_t n = A.cols;
    if (b.size() != A.rows || H1.rows != n || H1.cols != n || x1.size() != n)
        throw std::invalid_argument("solve_diophantine_abaffian: sizes do not match");
    DiophantineResult r;
    IntegerMatrix H = std::move(H1);
    IntegerVector x = std::move(x1);
    for (std::size_t i = 0; i < A.rows; ++i) {
        const IntegerVector a = A.row(i);
        const BigInt tau = dot(a, x) - b[i];
        const GcdCombination g = gcd_combination(multiply(H, a), rule);
        if (g.gcd.is_zero()) {  // s_i = 0: the row depends on the previous ones
            if (tau.is_zero()) {
                r.dependent_rows.push_back(i);
                continue;
            }
            r.status = DiophantineStatus::Inconsistent;
        } else {
            ++r.rank;
            if (!(tau % g.gcd).is_zero()) r.status = DiophantineStatus::NoIntegerSolution;
        }
        if (r.status != DiophantineStatus::Solved) {
            r.failed_row = i;
            return r;
        }
        const IntegerVector p = multiply(transpose(H), g.z);
        subtract_multiple(x, tau / g.gcd, p);
        update_integer_abaffian(H, a, g.z);
        r.largest_bits = std::max({r.largest_bits, max_bits(p), max_bits(x), max_bits(H.data)});
    }
    r.x = std::move(x);
    r.null_space = std::move(H);
    return r;
}
inline DiophantineResult solve_diophantine_abaffian(const IntegerMatrix& A, const IntegerVector& b,
                                                    GcdRule rule = GcdRule::Rosser) {
    return solve_diophantine_abaffian(A, b, IntegerMatrix::identity(A.cols), IntegerVector(A.cols), rule);
}

// ---- Hermite normal form -------------------------------------------------------------------------

// A U = [L 0], with U unimodular (n x n) and L (m x rank) in column Hermite form: L is lower
// triangular when A has full row rank; in general column j starts at row pivot_rows[j].  The first
// nonzero entry of each column is positive and larger than the entries on its left, which are not
// negative.  L is unique: it does not depend on the parameters of the method; U is not.
struct HermiteForm {
    IntegerMatrix L, U;
    std::size_t rank = 0;
    std::vector<std::size_t> pivot_rows;  // the independent rows of A
};

// [NM01], section 6: L = A P, with P the ABS search directions, then column operations that
// reduce the entries on the left of the diagonal.  The paper needs full row rank and gives L only;
// skipping the dependent rows and completing P to U with the null-space basis are our additions.
inline HermiteForm hermite_normal_form(const IntegerMatrix& A, const DiophantineOptions& options = {}) {
    HermiteForm f;
    IntegerNullSpace H(A.cols, options.gcd_rule, options.reduction);
    std::vector<IntegerVector> P;
    IntegerVector p;
    BigInt delta;
    for (std::size_t i = 0; i < A.rows; ++i)
        if (H.add(A.row(i), p, delta)) {
            P.push_back(p);
            f.pivot_rows.push_back(i);
        }
    f.rank = P.size();
    std::vector<IntegerVector> L;  // L[j] is the j-th COLUMN of A P
    for (const IntegerVector& q : P) L.push_back(multiply(A, q));
    for (std::size_t i = 1; i < f.rank; ++i) {
        const std::size_t row = f.pivot_rows[i];
        for (std::size_t j = 0; j < i; ++j) {
            const BigInt q = floor_div(L[j][row], L[i][row]);
            subtract_multiple(L[j], q, L[i]);
            subtract_multiple(P[j], q, P[i]);
        }
    }
    if (options.reduction != Reduction::None) {
        // Adding null-space vectors to the columns of P does not change A P.
        if (options.reduction == Reduction::Final) lll_reduce(H.basis());
        std::vector<IntegerVector*> columns;
        for (IntegerVector& q : P) columns.push_back(&q);
        shorten(columns, H.basis());
    }
    f.L = IntegerMatrix(A.rows, f.rank);
    f.U = IntegerMatrix(A.cols, A.cols);
    for (std::size_t j = 0; j < f.rank; ++j)
        for (std::size_t i = 0; i < A.rows; ++i) f.L(i, j) = L[j][i];
    for (std::size_t j = 0; j < A.cols; ++j) {
        const IntegerVector& column = j < f.rank ? P[j] : H.basis()[j - f.rank];
        for (std::size_t i = 0; i < A.cols; ++i) f.U(i, j) = column[i];
    }
    return f;
}

}  // namespace absla
