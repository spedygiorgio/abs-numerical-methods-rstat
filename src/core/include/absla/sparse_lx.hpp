// sparse_lx.hpp - the implicit LU / LX algorithm for SPARSE matrices, with fill-in measurement.
//
// =============================================================================================
// WHAT CHANGES WHEN A IS SPARSE
// =============================================================================================
// The compact implicit LX of implicit_lx.hpp keeps the Abaffian as a block C: for every unused
// ("free") column r and every executed step t, C(r,t) is the entry of H in row r, column piv[t].
// Row r of H is   h_r = e_r + sum_t C(r,t) e_{piv[t]},  and h_r is orthogonal to every equation
// already processed (H a_j = 0).  In other words, the rows of the compact block are a basis of
// the null space of the equations processed so far, in the form  [ -B^{-1} N ; I ]  where B is
// the square block "processed rows x pivot columns" and N the same rows on the free columns.
//
// For a sparse A this block is usually much less sparse than A itself:
//   * a free row r is non-zero only if column r of A meets the processed equations, so only the
//     "frontier" of free columns has non-empty rows (good: for a band of half-width w at most
//     w rows are non-empty);
//   * but each non-empty row, being a column of B^{-1} N, is typically FULL (length = number of
//     steps executed so far), even for a tridiagonal matrix.
// Consequence (derived here, measured in examples/benchmark_sparse.cpp): for a banded matrix
// the peak storage of C is about w * n numbers (fine, like the band LU factors), but the work is
// about w * n^2 (NOT w^2 n as for band LU), because the search direction p_i (row k of C) is
// dense and must be applied to x and to every non-empty row at every step.  ABS sparse LX is a
// good sparse solver only when the frontier stays small AND n is moderate.
//
// =============================================================================================
// THE DATA STRUCTURE
// =============================================================================================
//   row[r]      for a free column r: the non-zeros (t, C(r,t)) of its row of C, sorted by t
//   col_rows[t] for a step t: the free rows r that have an entry in column t (may contain rows
//               that have become pivots since; they are skipped by checking `is_free`)
// One step for the sparse equation a^T x = beta (formulas of implicit_lx.hpp):
//   s_r = a_r + sum_t a_{piv[t]} C(r,t)   only for r = free columns of a, and rows r found in
//                                         col_rows[t] for the pivot columns piv[t] present in a
//   pivot k (see SparsePivoting), alpha = (a^T x - beta) / s_k
//   x_k -= alpha,  x_{piv[t]} -= alpha C(k,t)
//   for every r != k with s_r != 0:  row[r] -= (s_r/s_k) row[k]  and append (T, -s_r/s_k)
//   remove row k (it was the search direction).
// Work per step: sum of the lengths of the rows touched, plus nnz(s) * nnz(row k) for the update.
//
// PIVOT RULES (choice of k among the free columns with s_k != 0)
//   Natural   : the first free column (implicit LU, no pivoting; may break down)
//   Largest   : argmax |s_k|                          (implicit LX, as in implicit_lx.hpp)
//   Markowitz : among |s_k| >= threshold * max |s|, the k whose row of C is SHORTEST (fewest
//               non-zeros), ties broken by larger |s_k|.  Row k is copied into nnz(s)-1 other
//               rows, so this minimises the work and fill-in of the step: the ABS analogue of
//               threshold pivoting in sparse LU.
//               CAUTION (measured, examples/benchmark_sparse.cpp): the threshold 0.1 that is usual
//               in sparse LU is NOT safe here.  On the 60 x 60 convection-diffusion matrix it let
//               the entries of C grow to 1e15 and the residual to 1e5 (a replay of the same pivot
//               sequence with the dense engine fails identically, so this is genuine growth, not a
//               coding error).  The multipliers s_r/s_k are bounded by 1/threshold at each step,
//               but the bound compounds over the steps.  Default 0.5; check SparseLxResult::growth.
// =============================================================================================
#pragma once
#include <limits>
#include <utility>

#include "sparse.hpp"

namespace absla {

enum class SparsePivoting { Natural, Largest, Markowitz };

struct SparseLxOptions {
    SparsePivoting pivoting = SparsePivoting::Markowitz;
    double threshold = 0.5;   // Markowitz: accept |s_k| >= threshold * max|s|  (see the CAUTION above)
    double dep_tol = 1e-10;   // dependency test (absla::auto_tol = adaptive), as in implicit_lx.hpp
    double res_tol = 1e-8;    // compatibility test
};
using SparseLXOptions [[deprecated("renamed SparseLxOptions")]] = SparseLxOptions;   // name until 2.0.0

struct SparseLxResult {
    Vector x;
    std::size_t rank = 0;
    std::vector<std::size_t> pivots;           // pivot column of each executed step
    std::vector<std::size_t> rows;             // equation processed at each executed step
    std::vector<std::size_t> dependent_rows;   // redundant (compatible) equations, skipped
    bool compatible = true;
    bool breakdown = false;
    std::size_t failed_row = 0;
    std::string message;
    // ---- fill-in statistics ----
    std::size_t nnz_C_peak = 0;    // largest number of stored entries of the compact block
    std::size_t nnz_C_final = 0;   // entries left at the end (a basis of Null(A) when rank < n)
    std::size_t nnz_P = 0;         // total non-zeros of the search directions (= of the implicit
                                   // factor P with A P = L; what must be kept to reuse the
                                   // factorisation for another right-hand side)
    double flops = 0.0;            // multiply-add count of the main loops (x2 for flops)
    double growth = 0.0;           // largest |C(r,t)| ever stored.  Pure largest-|s| pivoting
                                   // keeps it modest; a huge value (say > 1e8) warns that the
                                   // pivot sequence was unstable and the solution inaccurate.
};
using SparseLXResult [[deprecated("renamed SparseLxResult")]] = SparseLxResult;   // name until 2.0.0

inline SparseLxResult solve_sparse_lx(const SparseMatrix& A, const Vector& b, SparseLxOptions opt = {}) {
    const std::size_t m = A.rows, n = A.cols;
    if (b.size() != m) throw std::invalid_argument("absla::solve_sparse_lx: size of b != rows of A");
    opt.dep_tol = resolve_tol(opt.dep_tol, m, n);
    constexpr std::size_t NONE = std::numeric_limits<std::size_t>::max();

    SparseLxResult res;
    res.x.assign(n, 0.0);
    using Entry = std::pair<std::size_t, double>;          // (step t, value C(r,t))
    std::vector<std::vector<Entry>> row(n);                 // compact block, by free row r
    std::vector<std::vector<std::size_t>> col_rows;         // by step t
    std::vector<char> is_free(n, 1);
    std::vector<std::size_t> step_of(n, NONE);              // step t at which column j became a pivot
    std::size_t next_natural = 0;                           // for SparsePivoting::Natural

    Vector s(n, 0.0);                                       // sparse accumulator for s = H a
    std::vector<std::size_t> touched;                       // free columns where s may be non-zero
    std::vector<std::size_t> mark_touched(n, NONE), mark_dot(n, NONE);
    Vector apiv;                                            // a_{piv[t]}, indexed by step t
    std::vector<std::size_t> tlist;                         // steps t with a_{piv[t]} != 0
    std::vector<Entry> merged;                              // scratch for row merges
    std::size_t nnzC = 0;

    for (std::size_t i = 0; i < m; ++i) {
        const std::size_t T = res.pivots.size();
        apiv.resize(T, 0.0);
        touched.clear();
        tlist.clear();
        const double na = A.row_norm(i);

        // ---- s = H a on the free columns ----
        for (std::size_t q = A.row_ptr[i]; q < A.row_ptr[i + 1]; ++q) {
            const std::size_t j = A.col[q];
            if (is_free[j]) {
                if (mark_touched[j] != i) mark_touched[j] = i, touched.push_back(j);
                s[j] += A.val[q];
            } else {
                apiv[step_of[j]] = A.val[q];
                tlist.push_back(step_of[j]);
            }
        }
        for (std::size_t t : tlist)
            for (std::size_t r : col_rows[t]) {
                if (!is_free[r] || mark_dot[r] == i) continue;
                mark_dot[r] = i;
                double acc = 0.0;
                for (const Entry& e : row[r]) acc += apiv[e.first] * e.second;  // dot(row r, a_piv)
                res.flops += static_cast<double>(row[r].size());
                if (mark_touched[r] != i) mark_touched[r] = i, touched.push_back(r);
                s[r] += acc;
            }
        double smax = 0.0;
        for (std::size_t r : touched) smax = std::max(smax, std::fabs(s[r]));
        const double ri = A.row_dot(i, res.x.data()) - b[i];  // violation of equation i

        auto cleanup = [&]() {
            for (std::size_t r : touched) s[r] = 0.0;
            for (std::size_t t : tlist) apiv[t] = 0.0;
        };

        // ---- dependent equation? ----
        if (norm_at(s, touched) <= opt.dep_tol * std::max(na, 1e-300)) {
            cleanup();
            if (detail::equation_holds(ri, b[i], na, norm(res.x), opt.res_tol)) { res.dependent_rows.push_back(i); continue; }
            res.compatible = false; res.failed_row = i; res.message = "incompatible system";
            break;
        }

        // ---- pivot choice ----
        std::size_t k = NONE;
        if (opt.pivoting == SparsePivoting::Natural) {
            while (next_natural < n && !is_free[next_natural]) ++next_natural;
            k = next_natural;
            if (k == n || mark_touched[k] != i || std::fabs(s[k]) <= opt.dep_tol * na) {
                cleanup();
                res.breakdown = true; res.failed_row = i;
                res.message = "zero pivot in natural order: use Largest or Markowitz pivoting";
                break;
            }
        } else if (opt.pivoting == SparsePivoting::Largest) {
            double best = -1.0;
            for (std::size_t r : touched) if (std::fabs(s[r]) > best) best = std::fabs(s[r]), k = r;
        } else {   // Markowitz with threshold
            std::size_t best_len = NONE;
            double best_abs = -1.0;
            for (std::size_t r : touched) {
                const double a = std::fabs(s[r]);
                if (a < opt.threshold * smax) continue;
                const std::size_t len = row[r].size();
                if (len < best_len || (len == best_len && a > best_abs)) best_len = len, best_abs = a, k = r;
            }
        }
        if (k == NONE) {                                       // all the s_r are NaN: numbers too large on the way
            cleanup();
            res.breakdown = true; res.failed_row = i;
            res.message = "overflow: no pivot can be chosen";
            break;
        }
        const double sk = s[k];

        // ---- move x along p (p_k = 1, p_{piv[t]} = C(k,t)) ----
        const double alpha = ri / sk;
        res.x[k] -= alpha;
        for (const Entry& e : row[k]) res.x[res.pivots[e.first]] -= alpha * e.second;
        res.nnz_P += row[k].size() + 1;
        res.flops += static_cast<double>(row[k].size());

        // ---- update the compact block:  row r <- row r - f row k,  append (T, -f) ----
        col_rows.emplace_back();
        const std::vector<Entry>& rk = row[k];
        for (std::size_t r : touched) {
            if (r == k) continue;
            const double f = s[r] / sk;
            if (f == 0.0) continue;
            std::vector<Entry>& rr = row[r];
            const std::size_t before = rr.size();
            merged.clear();
            std::size_t a = 0, c = 0;
            while (a < rr.size() || c < rk.size()) {           // sorted merge of two sparse rows
                if (c == rk.size() || (a < rr.size() && rr[a].first < rk[c].first)) {
                    merged.push_back(rr[a++]);
                } else if (a == rr.size() || rk[c].first < rr[a].first) {
                    merged.emplace_back(rk[c].first, -f * rk[c].second);   // FILL-IN: new entry
                    col_rows[rk[c].first].push_back(r);
                    ++c;
                } else {
                    merged.emplace_back(rr[a].first, rr[a].second - f * rk[c].second);
                    ++a, ++c;
                }
            }
            merged.emplace_back(T, -f);
            col_rows[T].push_back(r);
            for (const Entry& e : merged) res.growth = std::max(res.growth, std::fabs(e.second));
            rr.swap(merged);
            res.flops += static_cast<double>(rk.size());
            nnzC += rr.size() - before;
        }
        nnzC -= row[k].size();
        std::vector<Entry>().swap(row[k]);                     // row k is no longer part of H
        res.nnz_C_peak = std::max(res.nnz_C_peak, nnzC);

        is_free[k] = 0;
        step_of[k] = T;
        res.pivots.push_back(k);
        res.rows.push_back(i);
        ++res.rank;
        cleanup();
    }
    res.nnz_C_final = nnzC;
    return res;
}

}  // namespace absla
