// lattice_reduction.hpp - short vectors for integer null spaces (exact LLL).
//
// WHAT IT IS FOR
//   The integer solutions of A x = b are x + (integer combinations of a basis b_1, ..., b_k).
//   The basis is not unique: b_1, b_2 and b_1, b_2 + 1000 b_1 describe the same solutions.  The
//   ABS steps are correct with any basis, but the sizes of the numbers differ enormously.  The
//   LLL algorithm replaces a basis by an equivalent one made of short, nearly orthogonal vectors.
//
// WHERE IT COMES FROM
//   Lenstra, Lenstra, Lovasz (1982), in the all-integer version of de Weger (see H. Cohen, A Course
//   in Computational Algebraic Number Theory, Algorithm 2.6.7).  It is NOT an ABS algorithm: Esmaeili,
//   Mahdavi-Amiri and Spedicato (2001) mention lattice methods as an alternative to Rosser's
//   algorithm for a single equation, and leave the control of the growth as an open question.
//
// THE NUMBERS KEPT
//   With mu_ij the Gram-Schmidt coefficients and B_i the squared lengths of the orthogonalised
//   vectors, all the quantities below are integers, so no rounding ever occurs:
//     d_i = B_1 ... B_i  (d_0 = 1),      lambda_ij = d_j mu_ij.
#pragma once
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bigint.hpp"

namespace absla {

namespace detail {

struct IntegerGramSchmidt {
    std::vector<IntegerVector>& b;
    std::vector<BigInt> d;                    // d[i] is d_i, i = 0..k
    std::vector<std::vector<BigInt>> lambda;  // lambda[i][j] = lambda_{i+1,j+1}, j < i

    explicit IntegerGramSchmidt(std::vector<IntegerVector>& basis) : b(basis), d{BigInt(1)} {
        for (std::size_t i = 0; i < b.size(); ++i) {
            lambda.push_back(coefficients(b[i]));
            const BigInt last = lambda[i].back();  // this is d_{i+1}
            lambda[i].pop_back();
            if (last.is_zero()) throw std::invalid_argument("lattice reduction: dependent vectors");
            d.push_back(last);
        }
    }
    // The numbers d and lambda of this same basis are already known: no computation.
    IntegerGramSchmidt(std::vector<IntegerVector>& basis, std::vector<BigInt> known_d, std::vector<std::vector<BigInt>> known_lambda)
        : b(basis), d(std::move(known_d)), lambda(std::move(known_lambda)) {}

    // The lambda coefficients of a vector v against the first d.size()-1 vectors of the basis,
    // followed, when v itself is the next vector of the basis, by the new d.
    std::vector<BigInt> coefficients(const IntegerVector& v) const {
        const std::size_t known = d.size() - 1;
        std::vector<BigInt> l;
        for (std::size_t j = 0; j <= known && j < b.size(); ++j) {
            BigInt u = dot(v, b[j]);
            for (std::size_t i = 0; i < j; ++i)
                u = (d[i + 1] * u - l[i] * (j < known ? lambda[j][i] : l[i])) / d[i];  // exact division
            l.push_back(u);
        }
        return l;
    }
    // Subtracts from v (with coefficients l) the multiple of b[j] that makes |mu_j| <= 1/2.
    void reduce(IntegerVector& v, std::vector<BigInt>& l, std::size_t j) const {
        if (abs(l[j]) * BigInt(2) <= d[j + 1]) return;
        const BigInt q = round_div(l[j], d[j + 1]);
        subtract_multiple(v, q, b[j]);
        for (std::size_t i = 0; i < j; ++i) l[i] -= q * lambda[j][i];
        l[j] -= q * d[j + 1];
    }
    // Exchanges b[k-1] and b[k] and updates d and lambda without recomputing them.
    void swap_with_previous(std::size_t k) {
        std::swap(b[k - 1], b[k]);
        for (std::size_t j = 0; j + 1 < k; ++j) std::swap(lambda[k - 1][j], lambda[k][j]);
        const BigInt l = lambda[k][k - 1];
        const BigInt new_d = (d[k - 1] * d[k + 1] + l * l) / d[k];
        for (std::size_t i = k + 1; i < b.size(); ++i) {
            const BigInt t = lambda[i][k];
            lambda[i][k] = (d[k + 1] * lambda[i][k - 1] - l * t) / d[k];
            lambda[i][k - 1] = (new_d * t + l * lambda[i][k]) / d[k + 1];
        }
        d[k] = new_d;
    }
};

// LLL on the basis g.b.  At the end the numbers in g are those of the new basis.
inline void lll_reduce(IntegerGramSchmidt& g) {
    std::vector<IntegerVector>& basis = g.b;
    std::size_t k = 1;
    while (k < basis.size()) {
        g.reduce(basis[k], g.lambda[k], k - 1);
        // Lovasz condition with the usual constant 3/4: B_k >= (3/4 - mu_{k,k-1}^2) B_{k-1}.
        const BigInt& l = g.lambda[k][k - 1];
        if (BigInt(4) * (g.d[k + 1] * g.d[k - 1] + l * l) < BigInt(3) * g.d[k] * g.d[k]) {
            g.swap_with_previous(k);
            if (k > 1) --k;
        } else {
            for (std::size_t j = k - 1; j-- > 0;) g.reduce(basis[k], g.lambda[k], j);
            ++k;
        }
    }
}

// Subtracts from v an integer combination of the basis that makes it short (nearest plane method of Babai).
inline void shorten(IntegerVector& v, const IntegerGramSchmidt& g) {
    std::vector<BigInt> l = g.coefficients(v);
    for (std::size_t j = g.b.size(); j-- > 0;) g.reduce(v, l, j);
}

}  // namespace detail

// Replaces a basis (linearly independent vectors) by an LLL-reduced basis of the same lattice.
inline void lll_reduce(std::vector<IntegerVector>& basis) {
    if (basis.empty()) return;
    detail::IntegerGramSchmidt g(basis);
    detail::lll_reduce(g);
}

// Subtracts from each vector an integer combination of the basis that makes it short (nearest plane
// method of Babai).  With an LLL-reduced basis the result is usually close to the shortest one, but
// it is not guaranteed to be the shortest.
inline void shorten(std::vector<IntegerVector*> vectors, std::vector<IntegerVector>& basis) {
    if (basis.empty()) return;
    const detail::IntegerGramSchmidt g(basis);
    for (IntegerVector* v : vectors) detail::shorten(*v, g);
}

}  // namespace absla
