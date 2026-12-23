// bigint.hpp - integers of arbitrary size (BigInt), and matrices and vectors of them.
//
// WHY THIS FILE EXISTS
//   The integer ABS methods (diophantine.hpp) must be EXACT: "does 6 divide this number?" has no
//   approximate answer.  Their intermediate numbers can also become much larger than the data, so
//   64-bit integers are not enough: an overflow would silently give a wrong answer.  The library
//   has no external dependencies, hence this small self-contained class (no GMP, no Boost).
//
// HOW A NUMBER IS STORED
//   small form   the value fits in 64 bits: it is kept in `small_`, `limbs_` is empty.
//   large form   |value| = sum limbs_[k] * 2^(32 k), sign in `small_` (+1 or -1).
//   The small form is used WHENEVER the value fits, so each number has exactly one representation
//   (equality is a plain comparison) and ordinary problems pay almost nothing for the generality.
//
// ALGORITHMS
//   Schoolbook product, and long division as in Knuth, The Art of Computer Programming, vol. 2,
//   section 4.3.1, Algorithm D.  This is right for numbers up to a few thousand digits.
//
// CONVENTIONS
//   Like the built-in integers, `/` truncates towards zero and a == (a / b) * b + a % b.
//   floor_div and round_div give the other two roundings that the algorithms need.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace absla {

class BigInt {
public:
    BigInt() = default;
    BigInt(int v) : small_(v) {}
    BigInt(long v) : small_(v) {}
    BigInt(long long v) : small_(v) {}
    // From decimal digits with an optional sign, for example "-123456789012345678901234567890".
    explicit BigInt(const std::string& text) {
        const std::size_t start = (!text.empty() && (text[0] == '-' || text[0] == '+')) ? 1 : 0;
        if (start == text.size()) throw std::invalid_argument("BigInt: no digits");
        Limbs m;
        for (std::size_t k = start; k < text.size(); ++k) {
            if (text[k] < '0' || text[k] > '9') throw std::invalid_argument("BigInt: not a digit");
            multiply_add(m, 10, std::uint32_t(text[k] - '0'));
        }
        assign(std::move(m), text[0] == '-');
    }

    // -1, 0 or +1.
    int sign() const { return small_ > 0 ? 1 : small_ < 0 ? -1 : 0; }
    bool is_zero() const { return small_ == 0; }
    // Number of binary digits of |value| (0 for zero): the measure of growth used by the solvers.
    std::size_t bits() const {
        const Limbs m = magnitude();
        if (m.empty()) return 0;
        std::size_t b = 32 * (m.size() - 1);
        for (std::uint32_t top = m.back(); top; top >>= 1) ++b;
        return b;
    }
    bool fits_int64() const { return limbs_.empty(); }
    long long to_int64() const {
        if (!fits_int64()) throw std::overflow_error("BigInt: value does not fit in 64 bits");
        return small_;
    }
    // Nearest double up to a rounding of the last digit; infinity when the value is too large.
    double to_double() const {
        if (limbs_.empty()) return double(small_);
        double v = 0;
        for (std::size_t k = limbs_.size(); k-- > 0;) v = v * 4294967296.0 + limbs_[k];
        return small_ < 0 ? -v : v;
    }
    std::string to_string() const {
        if (limbs_.empty()) return std::to_string(small_);
        std::string s;
        Limbs m = limbs_;
        while (!m.empty()) {  // peel off nine decimal digits at a time, least significant first
            std::uint32_t r = divide_small(m, 1000000000u);
            for (int k = 0; k < 9 && (r || !m.empty()); ++k, r /= 10) s += char('0' + r % 10);
        }
        if (small_ < 0) s += '-';
        std::reverse(s.begin(), s.end());
        return s;
    }

    BigInt operator-() const {
        // The most negative 64-bit number has no 64-bit opposite.
        if (limbs_.empty() && small_ != std::numeric_limits<long long>::min()) return BigInt(-small_);
        return make(magnitude(), sign() > 0);
    }

    friend BigInt operator+(const BigInt& a, const BigInt& b) {
        long long s;
        if (a.limbs_.empty() && b.limbs_.empty() && add_fits(a.small_, b.small_, s)) return BigInt(s);
        return add_signed(a, b, b.sign() < 0);
    }
    friend BigInt operator-(const BigInt& a, const BigInt& b) {
        long long s;
        if (a.limbs_.empty() && b.limbs_.empty() && b.small_ != std::numeric_limits<long long>::min() &&
            add_fits(a.small_, -b.small_, s))
            return BigInt(s);
        return add_signed(a, b, b.sign() > 0);
    }
    friend BigInt operator*(const BigInt& a, const BigInt& b) {
        long long s;
        if (a.limbs_.empty() && b.limbs_.empty() && multiply_fits(a.small_, b.small_, s)) return BigInt(s);
        const Limbs x = a.magnitude(), y = b.magnitude();
        Limbs z(x.size() + y.size(), 0);
        for (std::size_t i = 0; i < x.size(); ++i) {
            std::uint64_t carry = 0;
            for (std::size_t j = 0; j < y.size(); ++j) {
                // (2^32-1)^2 + 2 (2^32-1) = 2^64 - 1: the sum never overflows.
                carry += std::uint64_t(x[i]) * y[j] + z[i + j];
                z[i + j] = std::uint32_t(carry);
                carry >>= 32;
            }
            z[i + y.size()] = std::uint32_t(carry);
        }
        return make(std::move(z), a.sign() * b.sign() < 0);
    }
    // Quotient truncated towards zero, and remainder with the sign of a.
    static void divide(const BigInt& a, const BigInt& b, BigInt& quotient, BigInt& remainder) {
        if (b.is_zero()) throw std::domain_error("BigInt: division by zero");
        if (a.limbs_.empty() && b.limbs_.empty() &&
            !(a.small_ == std::numeric_limits<long long>::min() && b.small_ == -1)) {
            const long long q = a.small_ / b.small_, r = a.small_ % b.small_;
            quotient = BigInt(q);
            remainder = BigInt(r);
            return;
        }
        const bool negative_q = a.sign() * b.sign() < 0, negative_r = a.sign() < 0;
        Limbs q, r;
        divide_magnitudes(a.magnitude(), b.magnitude(), q, r);
        quotient = make(std::move(q), negative_q);
        remainder = make(std::move(r), negative_r);
    }
    friend BigInt operator/(const BigInt& a, const BigInt& b) {
        BigInt q, r;
        divide(a, b, q, r);
        return q;
    }
    friend BigInt operator%(const BigInt& a, const BigInt& b) {
        BigInt q, r;
        divide(a, b, q, r);
        return r;
    }
    BigInt& operator+=(const BigInt& b) { return *this = *this + b; }
    BigInt& operator-=(const BigInt& b) { return *this = *this - b; }
    BigInt& operator*=(const BigInt& b) { return *this = *this * b; }
    BigInt& operator/=(const BigInt& b) { return *this = *this / b; }

    friend bool operator==(const BigInt& a, const BigInt& b) {
        return a.small_ == b.small_ && a.limbs_ == b.limbs_;
    }
    friend bool operator<(const BigInt& a, const BigInt& b) {
        if (a.limbs_.empty() && b.limbs_.empty()) return a.small_ < b.small_;
        if (a.sign() != b.sign()) return a.sign() < b.sign();
        const int c = compare(a.magnitude(), b.magnitude());
        return a.sign() > 0 ? c < 0 : c > 0;
    }
    friend bool operator!=(const BigInt& a, const BigInt& b) { return !(a == b); }
    friend bool operator>(const BigInt& a, const BigInt& b) { return b < a; }
    friend bool operator<=(const BigInt& a, const BigInt& b) { return !(b < a); }
    friend bool operator>=(const BigInt& a, const BigInt& b) { return !(a < b); }
    // Declared only here, so that it does not hide the abs of the standard library in the namespace.
    friend BigInt abs(const BigInt& a) { return a.sign() < 0 ? -a : a; }
    friend std::ostream& operator<<(std::ostream& out, const BigInt& a) { return out << a.to_string(); }

private:
    using Limbs = std::vector<std::uint32_t>;  // least significant limb first, no leading zeros
    long long small_ = 0;  // the value (small form) or its sign (large form)
    Limbs limbs_;

    // a + b when it fits in 64 bits.
    static bool add_fits(long long a, long long b, long long& s) {
        using L = std::numeric_limits<long long>;
        if (b > 0 ? a > L::max() - b : a < L::min() - b) return false;
        s = a + b;
        return true;
    }
    // a * b when it surely fits: the test is made on the absolute values.
    static bool multiply_fits(long long a, long long b, long long& s) {
        const std::uint64_t x = absolute(a), y = absolute(b);
        if ((x | y) >> 31) {  // at least one factor is not below 2^31: check by division
            if (x != 0 && y > std::uint64_t(std::numeric_limits<long long>::max()) / x) return false;
        }
        s = a * b;
        return true;
    }
    static std::uint64_t absolute(long long v) {
        return v < 0 ? std::uint64_t(0) - std::uint64_t(v) : std::uint64_t(v);
    }
    static void trim(Limbs& m) {
        while (!m.empty() && m.back() == 0) m.pop_back();
    }
    // |value| as limbs, whatever the form.
    Limbs magnitude() const {
        if (!limbs_.empty()) return limbs_;
        const std::uint64_t v = absolute(small_);
        Limbs m{std::uint32_t(v), std::uint32_t(v >> 32)};
        trim(m);
        return m;
    }
    // Sets the value to +-m, in small form if it fits.
    void assign(Limbs m, bool negative) {
        trim(m);
        limbs_.clear();
        if (m.size() <= 2) {
            std::uint64_t v = 0;
            for (std::size_t k = m.size(); k-- > 0;) v = v << 32 | m[k];
            const std::uint64_t limit = std::uint64_t(1) << 63;  // -2^63 fits, +2^63 does not
            if (v < limit) {
                small_ = negative ? -(long long)v : (long long)v;
                return;
            }
            if (v == limit && negative) {
                small_ = std::numeric_limits<long long>::min();
                return;
            }
        }
        limbs_ = std::move(m);
        small_ = negative ? -1 : 1;
    }
    static BigInt make(Limbs m, bool negative) {
        BigInt r;
        r.assign(std::move(m), negative);
        return r;
    }
    static int compare(const Limbs& a, const Limbs& b) {
        if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
        for (std::size_t k = a.size(); k-- > 0;)
            if (a[k] != b[k]) return a[k] < b[k] ? -1 : 1;
        return 0;
    }
    // a + (+-|b|), the sign of the second term being given by the caller.
    static BigInt add_signed(const BigInt& a, const BigInt& b, bool b_negative) {
        const bool a_negative = a.sign() < 0;
        Limbs x = a.magnitude(), y = b.magnitude();
        if (a_negative == b_negative) {  // same sign: add the magnitudes
            if (x.size() < y.size()) std::swap(x, y);
            std::uint64_t carry = 0;
            for (std::size_t k = 0; k < x.size(); ++k) {
                carry += std::uint64_t(x[k]) + (k < y.size() ? y[k] : 0);
                x[k] = std::uint32_t(carry);
                carry >>= 32;
            }
            if (carry) x.push_back(std::uint32_t(carry));
            return make(std::move(x), a_negative);
        }
        const bool swapped = compare(x, y) < 0;  // opposite signs: larger minus smaller
        if (swapped) std::swap(x, y);
        std::int64_t borrow = 0;
        for (std::size_t k = 0; k < x.size(); ++k) {
            std::int64_t d = std::int64_t(x[k]) - (k < y.size() ? std::int64_t(y[k]) : 0) - borrow;
            borrow = d < 0;
            if (d < 0) d += std::int64_t(1) << 32;
            x[k] = std::uint32_t(d);
        }
        return make(std::move(x), swapped ? b_negative : a_negative);
    }
    // m = m * factor + term
    static void multiply_add(Limbs& m, std::uint32_t factor, std::uint32_t term) {
        std::uint64_t carry = term;
        for (std::uint32_t& limb : m) {
            carry += std::uint64_t(limb) * factor;
            limb = std::uint32_t(carry);
            carry >>= 32;
        }
        if (carry) m.push_back(std::uint32_t(carry));
    }
    // m = m / d, returns the remainder.
    static std::uint32_t divide_small(Limbs& m, std::uint32_t d) {
        std::uint64_t r = 0;
        for (std::size_t k = m.size(); k-- > 0;) {
            r = r << 32 | m[k];
            m[k] = std::uint32_t(r / d);
            r %= d;
        }
        trim(m);
        return std::uint32_t(r);
    }
    // Knuth's Algorithm D: u = q v + r, 0 <= r < v.
    static void divide_magnitudes(Limbs u, Limbs v, Limbs& q, Limbs& r) {
        if (compare(u, v) < 0) {
            q.clear();
            r = std::move(u);
            return;
        }
        if (v.size() == 1) {
            const std::uint32_t rest = divide_small(u, v[0]);
            q = std::move(u);
            r = Limbs{rest};
            trim(r);
            return;
        }
        // Normalisation: shift both numbers so that the leading bit of v is 1; then the quotient
        // digit guessed from the leading limbs is at most 2 too large.
        int shift = 0;
        while (!((v.back() << shift) & 0x80000000u)) ++shift;
        const auto shift_left = [shift](Limbs& m) {
            std::uint32_t carry = 0;
            for (std::uint32_t& limb : m) {
                const std::uint64_t t = std::uint64_t(limb) << shift | carry;
                limb = std::uint32_t(t);
                carry = std::uint32_t(t >> 32);
            }
            m.push_back(carry);
        };
        shift_left(u);
        shift_left(v);
        v.pop_back();  // v does not grow: its leading bit had room for the shift
        const std::size_t n = v.size(), m = u.size() - n;
        const std::uint64_t base = std::uint64_t(1) << 32;
        q.assign(m, 0);
        for (std::size_t j = m; j-- > 0;) {
            const std::uint64_t top = std::uint64_t(u[j + n]) << 32 | u[j + n - 1];
            std::uint64_t guess = top / v[n - 1], rest = top % v[n - 1];
            while (guess >= base || guess * v[n - 2] > (rest << 32 | u[j + n - 2])) {
                --guess;
                rest += v[n - 1];
                if (rest >= base) break;
            }
            // u[j..j+n] -= guess * v
            std::uint64_t carry = 0;
            std::int64_t borrow = 0;
            for (std::size_t k = 0; k < n; ++k) {
                carry += guess * v[k];
                std::int64_t d = std::int64_t(u[j + k]) - std::int64_t(std::uint32_t(carry)) - borrow;
                borrow = d < 0;
                if (d < 0) d += std::int64_t(base);
                u[j + k] = std::uint32_t(d);
                carry >>= 32;
            }
            std::int64_t d = std::int64_t(u[j + n]) - std::int64_t(carry) - borrow;
            const bool too_large = d < 0;
            if (d < 0) d += std::int64_t(base);
            u[j + n] = std::uint32_t(d);
            if (too_large) {  // rare: the guess was one too large, add v back
                --guess;
                std::uint64_t c = 0;
                for (std::size_t k = 0; k < n; ++k) {
                    c += std::uint64_t(u[j + k]) + v[k];
                    u[j + k] = std::uint32_t(c);
                    c >>= 32;
                }
                u[j + n] += std::uint32_t(c);
            }
            q[j] = std::uint32_t(guess);
        }
        trim(q);
        // The remainder is what is left of u, shifted back.
        u.resize(n);
        if (shift)
            for (std::size_t k = 0; k < n; ++k)
                u[k] = u[k] >> shift | (k + 1 < n ? u[k + 1] << (32 - shift) : 0);
        trim(u);
        r = std::move(u);
    }
};

// Largest integer <= a / b.
inline BigInt floor_div(const BigInt& a, const BigInt& b) {
    BigInt q, r;
    BigInt::divide(a, b, q, r);
    return (!r.is_zero() && r.sign() != b.sign()) ? q - BigInt(1) : q;
}
// Integer nearest to a / b, for b > 0 (halves are rounded up).
inline BigInt round_div(const BigInt& a, const BigInt& b) {
    return floor_div(a * BigInt(2) + b, b * BigInt(2));
}
// Greatest common divisor, never negative; gcd(0, 0) = 0.
inline BigInt gcd(BigInt a, BigInt b) {
    while (!b.is_zero()) {
        BigInt r = a % b;
        a = std::move(b);
        b = std::move(r);
    }
    return abs(a);
}

// ---- vectors and matrices of integers -----------------------------------------------------

using IntegerVector = std::vector<BigInt>;

// Dense row-major matrix with the same interface as absla::Matrix.
struct IntegerMatrix {
    std::size_t rows = 0, cols = 0;
    std::vector<BigInt> data;

    IntegerMatrix() = default;
    IntegerMatrix(std::size_t r, std::size_t c) : rows(r), cols(c), data(size(r, c)) {}
    // r * c, refusing sizes whose product does not fit, as Matrix::size: it would wrap around to a small number.
    static std::size_t size(std::size_t r, std::size_t c) {
        if (c != 0 && r > static_cast<std::size_t>(-1) / c) throw std::length_error("absla::IntegerMatrix: too large");
        return r * c;
    }
    // IntegerMatrix A({{1, 2}, {3, 4}});
    explicit IntegerMatrix(const std::vector<IntegerVector>& r)
        : IntegerMatrix(r.size(), r.empty() ? 0 : r[0].size()) {
        for (std::size_t i = 0; i < rows; ++i) {
            if (r[i].size() != cols) throw std::invalid_argument("IntegerMatrix: rows of different length");
            for (std::size_t j = 0; j < cols; ++j) (*this)(i, j) = r[i][j];
        }
    }
    static IntegerMatrix identity(std::size_t n) {
        IntegerMatrix I(n, n);
        for (std::size_t i = 0; i < n; ++i) I(i, i) = BigInt(1);
        return I;
    }
    BigInt& operator()(std::size_t i, std::size_t j) { return data[i * cols + j]; }
    const BigInt& operator()(std::size_t i, std::size_t j) const { return data[i * cols + j]; }
    IntegerVector row(std::size_t i) const {
        return IntegerVector(data.begin() + std::ptrdiff_t(i * cols), data.begin() + std::ptrdiff_t((i + 1) * cols));
    }
};
inline bool operator==(const IntegerMatrix& A, const IntegerMatrix& B) {
    return A.rows == B.rows && A.cols == B.cols && A.data == B.data;
}

inline BigInt dot(const IntegerVector& a, const IntegerVector& b) {
    if (a.size() != b.size()) throw std::invalid_argument("dot: vectors of different length");
    BigInt s;
    for (std::size_t k = 0; k < a.size(); ++k)
        if (!a[k].is_zero() && !b[k].is_zero()) s += a[k] * b[k];
    return s;
}
// y = y - q x
inline void subtract_multiple(IntegerVector& y, const BigInt& q, const IntegerVector& x) {
    if (q.is_zero()) return;
    for (std::size_t k = 0; k < y.size(); ++k)
        if (!x[k].is_zero()) y[k] -= q * x[k];
}
inline IntegerVector multiply(const IntegerMatrix& A, const IntegerVector& x) {
    if (A.cols != x.size()) throw std::invalid_argument("multiply: sizes do not match");
    IntegerVector y(A.rows);
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t j = 0; j < A.cols; ++j)
            if (!A(i, j).is_zero() && !x[j].is_zero()) y[i] += A(i, j) * x[j];
    return y;
}
inline IntegerMatrix multiply(const IntegerMatrix& A, const IntegerMatrix& B) {
    if (A.cols != B.rows) throw std::invalid_argument("multiply: sizes do not match");
    IntegerMatrix C(A.rows, B.cols);
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t k = 0; k < A.cols; ++k) {
            if (A(i, k).is_zero()) continue;
            for (std::size_t j = 0; j < B.cols; ++j)
                if (!B(k, j).is_zero()) C(i, j) += A(i, k) * B(k, j);
        }
    return C;
}
inline IntegerMatrix transpose(const IntegerMatrix& A) {
    IntegerMatrix T(A.cols, A.rows);
    for (std::size_t i = 0; i < A.rows; ++i)
        for (std::size_t j = 0; j < A.cols; ++j) T(j, i) = A(i, j);
    return T;
}
// Size in bits of the largest entry.
inline std::size_t max_bits(const IntegerVector& v) {
    std::size_t b = 0;
    for (const BigInt& t : v) b = std::max(b, t.bits());
    return b;
}

}  // namespace absla
