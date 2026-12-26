// conjugate_type.hpp - the conjugate-type methods of chapter 8 of the ABS book that are not in krylov.hpp.
//
//   J. Abaffy, E. Spedicato, ABS Projection Algorithms, Ellis Horwood, 1989 (key AS89 of papers/LITERATURE.md).
//   Formula numbers (8.x) are those of the book.
//
// All of them have SHORT recurrences: a fixed number of vectors, whatever the number of iterations.
//
//   function                 matrix A                            subclass   ABS parameters
//   -----------------------  ----------------------------------  ---------  -------------------------------------------
//   fridman                  symmetric, also INDEFINITE          S1         v_1 = r_1, v_i = p_{i-1}, z_i = w_i = A^T v_i
//   lanczos_cg               symmetric positive definite         S2         v_i = p_i, z_1 = r_1, z_i = A p_{i-1}
//   voyevodin                C A B positive definite, see there  S5         z_i = w_i = B r_i, v_i = C^T B^-1 p_i
//     preconditioned_cg      symmetric positive definite         S2           B = C = M^-1
//     complete_hermitian_cg  positive definite, NOT symmetric    S2           B = C = M^-1, M = (A + A^T) / 2
//   bicg                     any square matrix                   S6         Hegedues-Bodocs, "Lanczos type"
//   hb_tridiagonal           any square matrix                   S6         Hegedues-Bodocs, "Hestenes-Stiefel type"
//
// The parameters for the generic engine are params::fridman, params::b_conjugate_residuals (S7) and
// params::krylov_sequence (S8), at the end.  tests/test_conjugate_type.cpp checks that recurrences and engine give the
// same iterates, and the theorems of the chapter.  Which method to use, and four misprints of the book:
// docs/CONJUGATE_TYPE.md.
//
// As in krylov.hpp, the matrix is any type with rows, cols, matvec and (bicg, hb_tridiagonal) matTvec; every method
// starts from x = 0 and stops when ||r|| <= tol ||b||.  Here r = A x - b, the sign of the ABS literature.
#pragma once
#include <utility>

#include "krylov.hpp"
#include "subclasses.hpp"

namespace absla {
namespace detail_krylov {

// What the methods of this file have in common: starting point, history, stopping test, best point met.
struct Iteration {
    const IterativeOptions& opt;
    clock::time_point t0 = clock::now();
    IterativeResult R;
    Vector r;                                  // residual A x - b, updated by recursion
    double nb;                                 // ||b||
    std::size_t max_iter;
    BestPoint best;

    Iteration(std::string method, std::size_t m, std::size_t n, const Vector& b, const IterativeOptions& options)
        : opt(options), r(b.size()), nb(norm(b)), max_iter(options.max_iter ? options.max_iter : 2 * n), best(n) {
        if (m != n) throw std::invalid_argument("absla::" + method + ": the matrix must be square");
        if (b.size() != m) throw std::invalid_argument("absla::" + method + ": size of b != rows of A");
        R.method = std::move(method);
        R.x.assign(n, 0.0);
        for (std::size_t i = 0; i < m; ++i) r[i] = -b[i];
        R.history.push_back(1.0);
        R.converged = nb == 0.0;
    }
    // x <- x - alpha p,  r <- r - alpha A p.  Returns true if the iteration must stop.
    bool step(std::size_t it, double alpha, const Vector& p, const Vector& Ap) {
        axpy(-alpha, p, R.x);
        axpy(-alpha, Ap, r);
        const double measure = norm(r) / nb;
        R.iterations = it;
        R.history.push_back(measure);
        best.see(R.x, measure);
        if (opt.observer) opt.observer(it, R.x, r);
        if (measure <= opt.tol) { R.converged = true; return true; }
        if (!std::isfinite(measure)) { R.message = "overflow: the recurrence is unstable on this problem"; return true; }
        return false;
    }
    // A divisor that is zero, tiny with respect to its terms, or not finite: the method cannot go on.
    bool unusable(double divisor, double size, const char* what) {
        if (detail::usable_denominator(divisor, size)) return false;
        R.message = std::string("breakdown: ") + what + " = 0";
        return true;
    }
    IterativeResult finish(std::size_t memory) {
        if (!R.converged) R.x = std::move(best.x);
        R.memory_doubles = memory;
        R.seconds = since(t0);
        return std::move(R);
    }
};
}  // namespace detail_krylov

// =====================================================================================================================
// 1. FRIDMAN's method of ORTHOGONAL DIRECTIONS: A symmetric and nonsingular, definite or not (algorithm 11).
//
// x_{i+1} is the point of least error ||x - x*|| in x_1 + span(A r_1, ..., A^i r_1): the error never increases (the
// residual may).  The directions p_i are the Lanczos vectors that start from A r_1.  In the class of scaled Huang methods it is the
// choice v_1 = r_1, v_i = p_{i-1} (theorem 8.5).
//
// The step along p_i that minimises the error e = x - x* is (e^T p_i) / (p_i^T p_i), and e is not known.  Two ways out:
//
//   FridmanForm::Original    e^T p_i = r^T p_{i-1}, because p_i = A p_{i-1} - (combination of the previous directions) and
//                            e is orthogonal to those.  With rounding errors it soon no longer is, and the method stops converging.
//   FridmanForm::Stabilised  the same points from the Lanczos vectors v_1, v_2, ... that start from b.  They reduce A to a tridiagonal
//                            matrix T, and plane rotations reduce T to a lower triangular one: the rotated vectors are the p_i, up to the
//                            sign, and the steps along them solve the triangular system.  It is the method SYMMLQ (Paige, Saunders 1975):
//                            Fletcher (1976) observed that the two generate the same points.
//
// The book recommends another remedy, the form STOD of Freund (1983): together with p_i keep q_i, with p_i = A q_i, so that e^T p_i = r^T q_i.
// It was used here at first.  But the rounding errors of the q_i obey a recurrence whose solutions can grow without bound: on 150 of 654 runs with
// matrices of the SuiteSparse collection the iteration, continued past the accuracy it could reach, ended in overflow, and with an incomplete
// factorization as preconditioner it often did so before reaching a useful accuracy (docs/CONJUGATE_TYPE.md).
//
// Both forms cost ONE product with A for each step, and one at the start.  The residual is updated with A p_i, so that the stopping test does not
// rest on the formulas of the triangular system.
//
// opt.reorthogonalize (with reorth_vectors, reorth_first): each Lanczos vector (original form: each p_i) is made orthogonal to the previous
// ones, as the ABS form does through H_i = I - sum p_j p_j^T.  The number of steps is then at most n, up to rounding.  The original step stays
// inaccurate even so, because the error made in r^T p_{i-1} is divided by a number that can be small: orthogonality alone is not enough.
// Memory: 8 n numbers (original form: 5 n), plus n for each step kept for the re-orthogonalisation.
// =====================================================================================================================
enum class FridmanForm { Original, Stabilised };

namespace detail_krylov {

template <class Op>
IterativeResult fridman_original(const Op& A, const Vector& b, const IterativeOptions& opt) {
    const std::size_t n = A.cols;
    Iteration I("Fridman (original)", A.rows, n, b, opt);
    PreviousVectors previous(opt);
    if (I.R.converged) return I.finish(0);

    // v = p_{i-1} (at first r_1), and v^T A p_i = beta.  All divided by ||A r_1||.
    Vector v = scaled(I.r, 1.0 / I.nb), p = matvec(A, v), p_old(n, 0.0);
    ++I.R.matvecs;
    double beta = norm(p);
    if (I.unusable(beta, 0.0, "A b")) return I.finish(5 * n);
    p = scaled(std::move(p), 1.0 / beta);
    double link = 0.0;                         // coefficient of p_{i-1} in the recurrence: delta_1 = 0, then beta

    for (std::size_t it = 1; it <= I.max_iter; ++it) {
        Vector next = matvec(A, p);            // A p_i, which becomes p_{i+1}
        ++I.R.matvecs;
        if (I.step(it, dot(v, I.r) / beta, p, next)) break;
        const double size = norm(next);
        axpy(-dot(p, next), p, next);                                              // (8.8)
        axpy(-link, p_old, next);
        if (opt.reorthogonalize) {
            previous.keep(p);
            previous.remove(next);
        }
        beta = norm(next);
        if (!(beta > opt.dep_tol * size)) { I.R.message = "Krylov space exhausted"; break; }
        v = p;
        p_old = std::move(p);
        p = scaled(std::move(next), 1.0 / beta);
        link = beta;
    }
    return I.finish(5 * n + previous.memory_doubles());
}

template <class Op>
IterativeResult fridman_stabilised(const Op& A, const Vector& b, const IterativeOptions& opt) {
    const std::size_t n = A.cols;
    Iteration I("Fridman", A.rows, n, b, opt);
    PreviousVectors previous(opt);
    if (I.R.converged) return I.finish(0);

    // v = v_i, the current Lanczos vector; z = beta v_{i+1}, the next one before the division by its norm.
    Vector v = scaled(b, 1.0 / I.nb), v_old(n, 0.0), z = matvec(A, v);
    ++I.R.matvecs;
    Vector w = v, Aw = z;                      // the last column of the rotated basis, which the next rotation completes to p_i; and A w
    Vector p(n), Ap(n);
    double beta = 0.0, size = 0.0;
    // z = A v  ->  A v - alpha v - beta v_old; returns alpha and updates beta, size.
    const auto orthogonalise = [&] {
        size = norm(z);
        const double alpha = dot(v, z);
        axpy(-alpha, v, z);
        axpy(-beta, v_old, z);
        if (opt.reorthogonalize) {
            previous.keep(v);
            previous.remove(z);
        }
        beta = norm(z);
        return alpha;
    };
    // Row i of T has beta_i, alpha_i, beta_{i+1}.  Rotation i removes beta_{i+1} from it; diagonal and below are what it finds
    // in rows i and i+1 of column i, as left by the rotations before.  (rhs, rhs_next) are entries i and i+1 of the right-hand
    // side ||b|| e_1, less the columns already solved.
    double diagonal = orthogonalise(), below = beta, rhs = I.nb, rhs_next = 0.0;

    for (std::size_t it = 1; it <= I.max_iter; ++it) {
        if (!(beta > opt.dep_tol * size)) {
            // The Krylov space is invariant: T ends here, and nothing is left to remove.  The last step gives the solution, if there is one.
            if (I.unusable(diagonal, size, "last pivot of T")) break;
            if (!I.step(it, -rhs / diagonal, w, Aw)) I.R.message = "Krylov space exhausted";
            break;
        }
        const double gamma = std::hypot(diagonal, beta), c = diagonal / gamma, s = beta / gamma, zeta = rhs / gamma;
        std::swap(v_old, v);
        for (std::size_t k = 0; k < n; ++k) v[k] = z[k] / beta;
        z = matvec(A, v);
        ++I.R.matvecs;
        for (std::size_t k = 0; k < n; ++k) {
            p[k] = c * w[k] + s * v[k], Ap[k] = c * Aw[k] + s * z[k];
            w[k] = s * w[k] - c * v[k], Aw[k] = s * Aw[k] - c * z[k];
        }
        if (I.step(it, -zeta, p, Ap)) break;
        const double alpha = orthogonalise();
        // Column i of the triangular matrix below its diagonal: delta in row i+1, s beta in row i+2.
        const double delta = c * below + s * alpha;
        diagonal = s * below - c * alpha;
        below = -c * beta;
        rhs = rhs_next - delta * zeta;
        rhs_next = -s * beta * zeta;
    }
    return I.finish(8 * n + previous.memory_doubles());
}
}  // namespace detail_krylov

template <class Op>
IterativeResult fridman(const Op& A, const Vector& b, IterativeOptions opt = {}, FridmanForm form = FridmanForm::Stabilised) {
    return form == FridmanForm::Original ? detail_krylov::fridman_original(A, b, opt) : detail_krylov::fridman_stabilised(A, b, opt);
}

// =====================================================================================================================
// 2. The CONJUGATE GRADIENTS OF LANCZOS (algorithm 13), A symmetric positive definite.
//
// Same points as cg (Hestenes-Stiefel), but each direction comes from the two before it and not from the residual:
//     p_{i+1} = A p_i - (p_i^T A^2 p_i / p_i^T A p_i) p_i - (p_{i-1}^T A^2 p_i / p_{i-1}^T A p_{i-1}) p_{i-1}        (8.42)
// so a zero step does not stop it.  A indefinite: it goes on as long as p^T A p is not zero, which is not guaranteed; use fridman.
// One product with A.  Memory: 6 n.
// =====================================================================================================================
template <class Op>
IterativeResult lanczos_cg(const Op& A, const Vector& b, IterativeOptions opt = {}) {
    using namespace detail_krylov;
    const std::size_t n = A.cols;
    Iteration I("Lanczos CG", A.rows, n, b, opt);
    if (I.R.converged) return I.finish(0);
    Vector p = scaled(I.r, 1.0 / I.nb), p_old(n, 0.0), Ap_old(n, 0.0);
    double d_old = 1.0;
    for (std::size_t it = 1; it <= I.max_iter; ++it) {
        const Vector Ap = matvec(A, p);
        ++I.R.matvecs;
        const double d = dot(p, Ap), size = norm(Ap);
        if (d < 0.0) I.R.indefinite = true;
        if (I.unusable(d, size, "p^T A p")) break;                                 // ||p|| = 1
        if (I.step(it, dot(p, I.r) / d, p, Ap)) break;
        Vector next = Ap;
        axpy(-dot(Ap, Ap) / d, p, next);
        axpy(-dot(Ap_old, Ap) / d_old, p_old, next);
        const double beta = norm(next);
        if (!(beta > opt.dep_tol * size)) { I.R.message = "Krylov space exhausted"; break; }
        p_old = std::move(p);
        Ap_old = Ap;
        d_old = d;
        p = scaled(std::move(next), 1.0 / beta);
    }
    return I.finish(6 * n);
}

// =====================================================================================================================
// 3. VOYEVODIN's first class (algorithm 14).  B and C are nonsingular matrices such that, for two numbers a and c,
//        C A B C^-1 = a I + c B^T A^T                                                                              (8.102)
// This is the condition for a short recurrence: the residuals are C-conjugate and the directions u_i = B s_i need only the previous one.
//
//     alpha_i = r_i^T C r_i / r_i^T C A u_i,   x_{i+1} = x_i - alpha_i u_i,   u_{i+1} = B r_{i+1} + beta_i u_i
//
// The book computes beta_i with (8.106), which needs one more product with A.  For C symmetric (8.102) reads
// C A B = a C + c (C A B)^T, and with s_i^T C r_{i+1} = 0 and r_i^T C r_{i+1} = 0 it gives
//     beta_i = c (r_{i+1}^T C r_{i+1}) / (r_i^T C r_i)
// so ONE product with A is enough, for any choice of B and C.
//
//   apply(r)  returns the pair (B r, C r).  Its own products with A, if any, are not counted in matvecs.
//   c         the number c of (8.102).
// Needed: C symmetric positive definite, C A B positive definite (not necessarily symmetric).
//   B = C = I             A spd             c = 1    conjugate gradients
//   B = A^T, C = I        A nonsingular     c = 1    Craig
//   B = A^T, C = A A^T    A nonsingular     c = 1    conjugate gradients on A^T A x = A^T b
//   B = C = M^-1          see the two functions below
// Memory: 5 n, besides what apply needs.
// =====================================================================================================================
template <class Op, class Apply>
IterativeResult voyevodin(const Op& A, const Vector& b, Apply apply, double c, IterativeOptions opt = {},
                          const std::string& name = "Voyevodin") {
    using namespace detail_krylov;
    const std::size_t n = A.cols;
    Iteration I(name, A.rows, n, b, opt);
    if (I.R.converged) return I.finish(0);
    std::pair<Vector, Vector> z = apply(I.r);
    Vector u = z.first;
    double rho = dot(I.r, z.second);
    for (std::size_t it = 1; it <= I.max_iter; ++it) {
        if (!(rho > 0.0)) { I.R.indefinite = true; I.R.message = "r^T C r <= 0: C is not positive definite"; break; }
        const Vector Au = matvec(A, u);
        ++I.R.matvecs;
        const double d = dot(z.second, Au);
        if (!(d > 0.0)) { I.R.indefinite = true; I.R.message = "r^T C A u <= 0: C A B is not positive definite"; break; }
        if (I.unusable(d, 0.0, "r^T C A u") || I.step(it, rho / d, u, Au)) break;
        z = apply(I.r);
        const double rho_new = dot(I.r, z.second), beta = c * rho_new / rho;
        for (std::size_t k = 0; k < n; ++k) u[k] = z.first[k] + beta * u[k];
        rho = rho_new;
    }
    return I.finish(5 * n);
}

// PRECONDITIONED CONJUGATE GRADIENTS: A and M symmetric positive definite, solve_M(r) returns M^-1 r.  The book calls it the "method of
// incomplete Hermitian decomposition", A = M + N with M and N symmetric (a = 0, c = 1).
template <class Op, class SolveM>
IterativeResult preconditioned_cg(const Op& A, const Vector& b, SolveM solve_M, IterativeOptions opt = {}) {
    return voyevodin(A, b, [&](const Vector& r) { Vector z = solve_M(r); return std::make_pair(z, z); }, 1.0, opt,
                     "Preconditioned CG");
}

// "Method of COMPLETE HERMITIAN DECOMPOSITION": A is NOT symmetric, and its symmetric part M = (A + A^T) / 2 is positive
// definite; solve_M(r) returns M^-1 r (a = 2, c = -1).  Worth using when systems with M are easy, above all when
// A = I + N with N antisymmetric: then solve_M is the identity, and a nonsymmetric system is solved with one product and
// 5 vectors for each iteration.  M must be exactly the symmetric part: with an approximation the method does not converge.
// The number of iterations grows with ||M^-1/2 N M^-1/2||.
template <class Op, class SolveM>
IterativeResult complete_hermitian_cg(const Op& A, const Vector& b, SolveM solve_M, IterativeOptions opt = {}) {
    return voyevodin(A, b, [&](const Vector& r) { Vector z = solve_M(r); return std::make_pair(z, z); }, -1.0, opt,
                     "Complete Hermitian CG");
}

// =====================================================================================================================
// 4. HEGEDUES-BODOCS biorthogonalisation (section 8.7): two sequences v_i, u_i with v_i^T A u_j = 0 for i != j, built from two
//    sequences of basis vectors s_i, q_i.  With u_i as search directions and v_i as scaling vectors it is a scaled ABS method
//    (theorem 8.30).  The book gives two choices with short recurrences; with C = K = I:
//
//    LANCZOS TYPE (8.139)-(8.142)             q_{i+1} = q_i - g A u_i,   s_{i+1} = s_i - g A^T v_i,   g = s_i^T q_i / v_i^T A u_i
//        Started from q_1 = r_1 it is the BICONJUGATE GRADIENT method (BiCG): q_i is the residual, s_i the "shadow" one, and s_i^T q_j = 0.
//
//    HESTENES-STIEFEL TYPE (8.135)-(8.138)    s_{i+1} = s_i - (s_i^T s_i / d) A u_i,   q_{i+1} = q_i - (q_i^T q_i / d) A^T v_i,   d = v_i^T A u_i
//        Started from s_1 = r_1, s_i is the residual.  Here the s_i are orthogonal to each other, and so are the q_i, and S^T A Q is TRIDIAGONAL:
//        it is the reduction of A to tridiagonal form by two different orthogonal matrices, on which Saunders, Simon and Yip
//        (SIAM J. Numer. Anal. 25, 1988) built USYMLQ and USYMQR.
//
// Two products, with A and with A^T.  Memory: 7 n.  Both may BREAK DOWN (v_i^T A u_i = 0, or for BiCG s_i^T q_i = 0).  Only an exact zero stops
// them: after a very small divisor they often recover.  The residual is irregular: if they do not converge, the point returned is the best one met.
//   start   s_1 for bicg, q_1 for hb_tridiagonal.  Empty: r_1.
// =====================================================================================================================
template <class Op>
IterativeResult bicg(const Op& A, const Vector& b, IterativeOptions opt = {}, const Vector& start = {}) {
    using namespace detail_krylov;
    const std::size_t n = A.cols;
    Iteration I("BiCG", A.rows, n, b, opt);
    if (I.R.converged) return I.finish(0);
    if (!start.empty() && start.size() != n) throw std::invalid_argument("absla::bicg: wrong size of start");
    Vector s = start.empty() ? I.r : start, u = I.r, v = s;
    double rho = dot(s, I.r);
    for (std::size_t it = 1; it <= I.max_iter; ++it) {
        if (I.unusable(rho, 0.0, "s^T r")) break;
        const Vector Au = matvec(A, u);
        ++I.R.matvecs;
        const double d = dot(v, Au);
        if (I.unusable(d, 0.0, "v^T A u")) break;
        const double alpha = rho / d;
        if (I.step(it, alpha, u, Au)) break;
        axpy(-alpha, matTvec(A, v), s);
        ++I.R.matvecs;
        const double rho_new = dot(s, I.r), beta = rho_new / rho;
        for (std::size_t k = 0; k < n; ++k) u[k] = I.r[k] + beta * u[k], v[k] = s[k] + beta * v[k];
        rho = rho_new;
    }
    return I.finish(7 * n);
}

template <class Op>
IterativeResult hb_tridiagonal(const Op& A, const Vector& b, IterativeOptions opt = {}, const Vector& start = {}) {
    using namespace detail_krylov;
    const std::size_t n = A.cols;
    Iteration I("Hegedues-Bodocs tridiagonal", A.rows, n, b, opt);
    if (I.R.converged) return I.finish(0);
    if (!start.empty() && start.size() != n) throw std::invalid_argument("absla::hb_tridiagonal: wrong size of start");
    Vector q = start.empty() ? I.r : start, v = I.r, u = q;
    double ss = dot(I.r, I.r), qq = dot(q, q);
    for (std::size_t it = 1; it <= I.max_iter; ++it) {
        if (I.unusable(qq, 0.0, "q^T q") || I.unusable(ss, 0.0, "s^T s")) break;
        const Vector Au = matvec(A, u);
        ++I.R.matvecs;
        const double d = dot(v, Au);
        if (I.unusable(d, 0.0, "v^T A u")) break;
        if (I.step(it, ss / d, u, Au)) break;
        axpy(-qq / d, matTvec(A, v), q);
        ++I.R.matvecs;
        const double ss_new = dot(I.r, I.r), qq_new = dot(q, q);
        for (std::size_t k = 0; k < n; ++k) v[k] = I.r[k] + ss_new / ss * v[k], u[k] = q[k] + qq_new / qq * u[k];
        ss = ss_new;
        qq = qq_new;
    }
    return I.finish(7 * n);
}

// =====================================================================================================================
// 5. PARAMETERS for solve_generic (core.hpp): the same ideas with the Abaffian, for small dense matrices.
// =====================================================================================================================
namespace params {

// Scaled Huang: H_1 = I and z_i = w_i = A^T v_i for a given rule v (subclass S1): orthogonal directions, symmetric H_i.
inline Parameters scaled_huang(ParamFn v, std::string name = "scaled Huang") {
    Parameters P;
    P.name = std::move(name);
    auto u = std::make_shared<Vector>();       // A^T v_i, so that v is called once for each step
    P.v = [v, u](const State& st) {
        Vector vi = v(st);
        *u = matTvec(st.A, vi);
        return vi;
    };
    P.z = [u](const State&) { return *u; };
    return P;
}

// Fridman's method (theorem 8.5): v_1 = r_1, v_i = p_{i-1}.  Options::reprojections = 1 gives directions orthogonal to all the digits.
inline Parameters fridman() {
    auto last = std::make_shared<Vector>();
    Parameters P = scaled_huang([last](const State& st) {
        Vector v = last->empty() ? st.r : *last;
        const double f = norm(v);
        if (f > 0.0) for (double& t : v) t /= f;
        return v;
    }, "scaled Huang (Fridman)");
    const ParamFn z = P.z;
    P.on_start = [last] { last->clear(); };
    P.w = [z, last](const State& st) { *last = st.p; return z(st); };
    return P;
}

// Subclass S7, B-conjugate residuals: v_i = B r_i, B symmetric positive definite, with orthogonal directions.  The residuals are
// B-conjugate and (V^T A P) is lower BIDIAGONAL (theorems 8.31 and 8.32).  B = I gives the points of Craig's method.
inline Parameters b_conjugate_residuals(const Matrix& B) {
    return scaled_huang([B](const State& st) { return matvec(B, st.r); }, "B-conjugate residuals");
}

// Subclass S8: v_1 given, v_{i+1} = A^T v_i.  After n steps P is orthogonal and P^-1 A P is a lower HESSENBERG matrix (theorem 8.33).
// Of theoretical interest: the Krylov vectors v_i soon become almost parallel, and Householder's reduction has no such trouble.
inline Parameters krylov_sequence(const Vector& v1) {
    auto last = std::make_shared<Vector>();
    Parameters P = scaled_huang([v1, last](const State& st) {
        Vector v = last->empty() ? v1 : matTvec(st.A, *last);
        const double f = norm(v);
        if (f > 0.0) for (double& t : v) t /= f;
        return *last = v;
    }, "Krylov sequence (Hessenberg)");
    P.on_start = [last] { last->clear(); };
    P.uses_residual = false;
    return P;
}
}  // namespace params

}  // namespace absla
