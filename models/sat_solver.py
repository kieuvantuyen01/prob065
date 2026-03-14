#!/usr/bin/env python3
"""
Incremental SAT solver for Optimal Portfolio Design (CSPLib prob065).

OPD⟨v, b, r⟩: Find a v×b binary matrix where each row sums to r,
minimising λ = max dot-product between any pair of distinct rows.

Uses PySAT with incremental solving (assumptions) as described in
Algorithm 2 of the document.

Usage:
    # Solve a specific instance
    python3 sat_solver.py --v 4 --b 6 --r 3

    # Solve with a known upper bound
    python3 sat_solver.py --v 6 --b 50 --r 25 --ub 15

    # Use a specific SAT solver
    python3 sat_solver.py --v 9 --b 36 --r 12 --solver cadical195
"""

import argparse
import sys
import time
from itertools import combinations
from typing import List, Optional, Tuple

from pysat.card import CardEnc, EncType
from pysat.solvers import Solver


# ─── Lower Bound ─────────────────────────────────────────────────────────────

def compute_lower_bound(v: int, b: int, r: int) -> int:
    """
    Compute the Sivertsson-Flener lower bound for λ*.

    lb = ⌈((q+1)²·s + q²·(b-s) - r·v) / (v·(v-1))⌉
    where q = ⌊r·v/b⌋, s = r·v mod b.
    """
    rv = r * v
    q = rv // b
    s = rv % b
    num = (q + 1) ** 2 * s + q ** 2 * (b - s) - rv
    denom = v * (v - 1)
    # Ceiling division
    lb = num // denom + (1 if num % denom != 0 else 0)
    return max(lb, 0)


# ─── Incremental SAT Solver ─────────────────────────────────────────────────

class OPDIncrementalSolver:
    """
    Incremental SAT solver for OPD using assumption-based bound tightening.

    Variables:
        m[i][j]         : row i selects asset j  (i∈[v], j∈[b])
        s[i1][i2][j]    : both rows i1, i2 select asset j  (AND channeling)
        σ[i1][i2][k]    : counter variable — sum of s[i1,i2,·] ≥ k

    The key idea: build the sequential counter for each pair once (up to UB),
    then use assumptions ¬σ[i1,i2,λ₀+1] to enforce AtMost(λ₀).
    """

    def __init__(self, v: int, b: int, r: int, ub: int,
                 solver_name: str = "cadical195"):
        self.v = v
        self.b = b
        self.r = r
        self.lb = compute_lower_bound(v, b, r)
        self.ub = ub
        self.solver_name = solver_name

        self._next_var = 1
        self.m_var = {}       # (i, j) -> var
        self.s_var = {}       # (i1, i2, j) -> var
        self.sigma_var = {}   # (i1, i2, k) -> var  (counter output)

        self._solver = None
        self._clause_count = 0

    # ── Variable allocation ──────────────────────────────────────────────

    def _new_var(self) -> int:
        v = self._next_var
        self._next_var += 1
        return v

    def _alloc_vars(self):
        """Allocate m[i][j] and s[i1][i2][j] variables."""
        for i in range(self.v):
            for j in range(self.b):
                self.m_var[(i, j)] = self._new_var()

        for i1, i2 in combinations(range(self.v), 2):
            for j in range(self.b):
                self.s_var[(i1, i2, j)] = self._new_var()

    def m(self, i: int, j: int) -> int:
        return self.m_var[(i, j)]

    def s(self, i1: int, i2: int, j: int) -> int:
        return self.s_var[(i1, i2, j)]

    # ── Clause helpers ───────────────────────────────────────────────────

    def _add_clause(self, clause: List[int]):
        self._solver.add_clause(clause)
        self._clause_count += 1

    def _add_clauses(self, clauses):
        for c in clauses:
            self._add_clause(c)

    # ── Exactly-r per row ────────────────────────────────────────────────

    def _add_row_sum_constraints(self):
        """Each row must have exactly r ones."""
        for i in range(self.v):
            row_vars = [self.m(i, j) for j in range(self.b)]
            # Exactly-r = AtLeast-r + AtMost-r
            al = CardEnc.atleast(
                row_vars, bound=self.r,
                top_id=self._next_var - 1,
                encoding=EncType.seqcounter
            )
            self._next_var = max(self._next_var, al.nv + 1)
            self._add_clauses(al.clauses)

            am = CardEnc.atmost(
                row_vars, bound=self.r,
                top_id=self._next_var - 1,
                encoding=EncType.seqcounter
            )
            self._next_var = max(self._next_var, am.nv + 1)
            self._add_clauses(am.clauses)

    # ── AND channeling for s variables ───────────────────────────────────

    def _add_channeling(self):
        """
        s[i1,i2,j] ↔ m[i1,j] ∧ m[i2,j]

        Three clauses per (i1,i2,j):
            (¬m[i1,j] ∨ ¬m[i2,j] ∨ s)     — forward
            (¬s ∨ m[i1,j])                  — backward 1
            (¬s ∨ m[i2,j])                  — backward 2
        """
        for i1, i2 in combinations(range(self.v), 2):
            for j in range(self.b):
                sv = self.s(i1, i2, j)
                m1 = self.m(i1, j)
                m2 = self.m(i2, j)
                self._add_clause([-m1, -m2, sv])
                self._add_clause([-sv, m1])
                self._add_clause([-sv, m2])

    # ── Sequential counter for each pair ─────────────────────────────────

    def _add_counters(self):
        """
        Build a sequential counter for each pair (i1,i2) over s[i1,i2,1..b].

        Counter variables σ[i1,i2,k] for k=1..UB:
            σ[i1,i2,k] = True iff Σ_j s[i1,i2,j] ≥ k

        We build the counter encoding via PySAT's CardEnc, then extract
        the relevant "overflow" variables from it.

        Alternative: we manually build a sequential counter and track the
        output variables directly.
        """
        for i1, i2 in combinations(range(self.v), 2):
            input_vars = [self.s(i1, i2, j) for j in range(self.b)]
            self._build_manual_counter(i1, i2, input_vars)

    def _build_manual_counter(self, i1: int, i2: int, xs: List[int]):
        """
        Manual sequential counter (Sinz 2005).

        Creates register variables r[j][k] for j=1..n, k=1..UB
        where r[j][k] = True iff sum(x1..xj) ≥ k.

        At the end, σ[i1,i2,k] = r[n][k].

        Clauses:
            ¬x1 ∨ r[1][1]                           — init
            ¬r[j-1][k] ∨ r[j][k]         ∀j≥2,k     — propagate
            ¬xj ∨ r[j][1]                ∀j≥2       — input feeds k=1
            ¬xj ∨ ¬r[j-1][k-1] ∨ r[j][k]  ∀j≥2,k≥2 — increment
        """
        n = len(xs)
        p = self.ub  # count up to UB

        if p <= 0 or n == 0:
            return

        # Allocate register variables: reg[j][k] for j in 0..n-1, k in 0..p-1
        reg = [[0] * p for _ in range(n)]
        for j in range(n):
            for k in range(p):
                reg[j][k] = self._new_var()

        # j=0 (first input)
        # ¬x[0] ∨ r[0][0]
        self._add_clause([-xs[0], reg[0][0]])

        # j ≥ 1
        for j in range(1, n):
            # ¬x[j] ∨ r[j][0]    (input feeds k=0, i.e. sum≥1)
            self._add_clause([-xs[j], reg[j][0]])
            # ¬r[j-1][0] ∨ r[j][0]   (propagate k=0)
            self._add_clause([-reg[j - 1][0], reg[j][0]])

            for k in range(1, p):
                # ¬r[j-1][k] ∨ r[j][k]   (propagate)
                self._add_clause([-reg[j - 1][k], reg[j][k]])
                # ¬x[j] ∨ ¬r[j-1][k-1] ∨ r[j][k]   (increment)
                self._add_clause([-xs[j], -reg[j - 1][k - 1], reg[j][k]])

        # Store output variables: σ[i1,i2,k] = reg[n-1][k-1]
        # σ[i1,i2,k] is True iff sum ≥ k  (k = 1..UB)
        for k in range(1, p + 1):
            self.sigma_var[(i1, i2, k)] = reg[n - 1][k - 1]

    # ── Lex-Leader symmetry breaking ─────────────────────────────────────

    def _add_lex_row(self):
        """
        Row symmetry breaking: w_1 ≥_lex w_2 ≥_lex ... ≥_lex w_v.

        For binary variables, ≥_lex is a chain of implications.
        Uses auxiliary variables for a compact encoding.
        """
        for i in range(self.v - 1):
            self._add_lex_geq(i, i + 1)

    def _add_lex_geq(self, i1: int, i2: int):
        """
        Encode row i1 ≥_lex row i2 (i.e., at the first position
        where they differ, m[i1,j]=1 and m[i2,j]=0).

        Chain encoding with eq_j variables:
            eq_j = True iff rows i1 and i2 agree on positions 0..j
        """
        eq_vars = []
        for j in range(self.b):
            eq_j = self._new_var()
            eq_vars.append(eq_j)

            m1 = self.m(i1, j)
            m2 = self.m(i2, j)

            # same_j: m[i1,j] = m[i2,j]
            # For binary vars: same ↔ (m1 ∧ m2) ∨ (¬m1 ∧ ¬m2)
            # Equivalently: same ↔ ¬(m1 ⊕ m2)
            same_j = self._new_var()
            # same → (m1 → m2) ∧ (m2 → m1)
            self._add_clause([-same_j, -m1, m2])   # same ∧ m1 → m2
            self._add_clause([-same_j, m1, -m2])    # same ∧ ¬m1 → ¬m2
            # (m1 = m2) → same
            self._add_clause([same_j, m1, m2])       # ¬m1 ∧ ¬m2 → same
            self._add_clause([same_j, -m1, -m2])     # m1 ∧ m2 → same

            if j == 0:
                # eq_0 ↔ same_0
                self._add_clause([-eq_j, same_j])
                self._add_clause([eq_j, -same_j])
            else:
                # eq_j ↔ eq_{j-1} ∧ same_j
                self._add_clause([-eq_j, eq_vars[j - 1]])
                self._add_clause([-eq_j, same_j])
                self._add_clause([eq_j, -eq_vars[j - 1], -same_j])

            # gt_j: m[i1,j] = 1 and m[i2,j] = 0  (row i1 > row i2 at pos j)
            gt_j = self._new_var()
            self._add_clause([-gt_j, m1])
            self._add_clause([-gt_j, -m2])
            self._add_clause([gt_j, -m1, m2])

            # Key constraint: if this is the first difference, it must be >
            # eq_{j-1} ∧ ¬same_j → gt_j
            if j == 0:
                self._add_clause([same_j, gt_j])
            else:
                self._add_clause([-eq_vars[j - 1], same_j, gt_j])

    def _add_lex_col(self):
        """
        Column symmetry breaking: c_1 ≥_lex c_2 ≥_lex ... ≥_lex c_b.
        Same idea but comparing columns.
        """
        for j in range(self.b - 1):
            self._add_col_lex_geq(j, j + 1)

    def _add_col_lex_geq(self, j1: int, j2: int):
        """Encode column j1 ≥_lex column j2."""
        eq_vars = []
        for i in range(self.v):
            eq_i = self._new_var()
            eq_vars.append(eq_i)

            m1 = self.m(i, j1)
            m2 = self.m(i, j2)

            same_i = self._new_var()
            self._add_clause([-same_i, -m1, m2])
            self._add_clause([-same_i, m1, -m2])
            self._add_clause([same_i, m1, m2])
            self._add_clause([same_i, -m1, -m2])

            if i == 0:
                self._add_clause([-eq_i, same_i])
                self._add_clause([eq_i, -same_i])
            else:
                self._add_clause([-eq_i, eq_vars[i - 1]])
                self._add_clause([-eq_i, same_i])
                self._add_clause([eq_i, -eq_vars[i - 1], -same_i])

            gt_i = self._new_var()
            self._add_clause([-gt_i, m1])
            self._add_clause([-gt_i, -m2])
            self._add_clause([gt_i, -m1, m2])

            if i == 0:
                self._add_clause([same_i, gt_i])
            else:
                self._add_clause([-eq_vars[i - 1], same_i, gt_i])

    # ── Build permanent formula ──────────────────────────────────────────

    def build(self):
        """Build the permanent part of the formula (called once)."""
        t0 = time.time()

        self._solver = Solver(name=self.solver_name)
        self._alloc_vars()

        print(f"  Biến chính: {self.v * self.b} (m) + "
              f"{len(self.s_var)} (s)")

        self._add_row_sum_constraints()
        print(f"  Exactly-{self.r} constraints: done")

        self._add_channeling()
        print(f"  Channeling (AND): {3 * len(self.s_var)} clauses")

        self._add_counters()
        print(f"  Sequential counters: done (UB={self.ub})")

        self._add_lex_row()
        print(f"  Lex-row symmetry breaking: done")

        self._add_lex_col()
        print(f"  Lex-col symmetry breaking: done")

        t_build = time.time() - t0
        print(f"  Tổng biến: {self._next_var - 1}")
        print(f"  Tổng mệnh đề: {self._clause_count}")
        print(f"  Thời gian xây dựng: {t_build:.2f}s")

    # ── Incremental solve ────────────────────────────────────────────────

    def solve(self) -> Tuple[Optional[List[List[int]]], int]:
        """
        Incremental solving: decrease λ₀ from UB down to lb.

        Returns:
            (best_matrix, lambda_star) or (None, -1) if no solution.
        """
        best_matrix = None
        lambda_star = -1

        print(f"\n── Incremental SAT: λ₀ = {self.ub} → {self.lb} ──\n")

        for lam0 in range(self.ub, self.lb - 1, -1):
            # Build assumptions: ¬σ[i1,i2,λ₀+1] for all pairs
            assumptions = []
            target_k = lam0 + 1
            for i1, i2 in combinations(range(self.v), 2):
                if (i1, i2, target_k) in self.sigma_var:
                    assumptions.append(-self.sigma_var[(i1, i2, target_k)])
                # If target_k > UB, the counter doesn't have that variable,
                # meaning sum can't reach target_k anyway — no assumption needed

            t0 = time.time()
            sat = self._solver.solve(assumptions=assumptions)
            t_solve = time.time() - t0

            if sat:
                model = set(self._solver.get_model())
                matrix = self._extract_solution(model)
                best_matrix = matrix
                lambda_star = lam0

                # Compute actual λ for verification
                actual_lambda = self._compute_lambda(matrix)
                print(f"  λ₀ = {lam0:3d}  →  SAT   "
                      f"(actual λ = {actual_lambda}, {t_solve:.2f}s)")

                if lam0 == self.lb:
                    print(f"\n  ✓ Đạt cận dưới lb = {self.lb}. Dừng sớm.")
                    break
            else:
                print(f"  λ₀ = {lam0:3d}  →  UNSAT  ({t_solve:.2f}s)")
                # λ* = lam0 + 1, which is already stored in best
                if best_matrix is None:
                    # Even UB was UNSAT
                    lambda_star = -1
                else:
                    lambda_star = lam0 + 1
                break

        return best_matrix, lambda_star

    def _extract_solution(self, model: set) -> List[List[int]]:
        """Extract the v×b binary matrix from the SAT model."""
        matrix = []
        for i in range(self.v):
            row = []
            for j in range(self.b):
                row.append(1 if self.m(i, j) in model else 0)
            matrix.append(row)
        return matrix

    def _compute_lambda(self, matrix: List[List[int]]) -> int:
        """Compute the actual max dot-product (λ) of a matrix."""
        max_dot = 0
        for i1, i2 in combinations(range(self.v), 2):
            dot = sum(matrix[i1][j] * matrix[i2][j] for j in range(self.b))
            max_dot = max(max_dot, dot)
        return max_dot

    def cleanup(self):
        """Release the solver."""
        if self._solver:
            self._solver.delete()
            self._solver = None


# ─── Verification ────────────────────────────────────────────────────────────

def verify_solution(v: int, b: int, r: int,
                    matrix: List[List[int]], lambda_star: int) -> bool:
    """Verify that a solution is valid."""
    ok = True

    # Check dimensions
    if len(matrix) != v:
        print(f"  ✗ Sai số hàng: {len(matrix)} ≠ {v}")
        return False

    # Check row sums
    for i in range(v):
        rs = sum(matrix[i])
        if rs != r:
            print(f"  ✗ Hàng {i}: tổng = {rs} ≠ {r}")
            ok = False

    # Check dot products
    max_dot = 0
    for i1, i2 in combinations(range(v), 2):
        dot = sum(matrix[i1][j] * matrix[i2][j] for j in range(b))
        max_dot = max(max_dot, dot)
        if dot > lambda_star:
            print(f"  ✗ Cặp ({i1},{i2}): dot = {dot} > {lambda_star}")
            ok = False

    if ok:
        print(f"  ✓ Tất cả {v*(v-1)//2} cặp OK. "
              f"λ = {max_dot} ≤ {lambda_star}")
    return ok


# ─── Pretty Print ────────────────────────────────────────────────────────────

def print_solution(v: int, b: int, r: int,
                   matrix: List[List[int]], lambda_star: int):
    """Pretty-print the solution."""
    lb = compute_lower_bound(v, b, r)

    print(f"\n{'═' * 60}")
    print(f"  OPD⟨{v}, {b}, {r}⟩  →  λ* = {lambda_star}  "
          f"(lb = {lb}{'  ✓ tight' if lambda_star == lb else ''})")
    print(f"{'═' * 60}")

    if b <= 40:
        # Print as a matrix
        header = "     " + " ".join(f"{j+1:2d}" for j in range(b))
        print(header)
        print("    " + "─" * (3 * b))
        for i in range(v):
            row_str = " ".join(
                f" {'█' if matrix[i][j] else '·'}" for j in range(b)
            )
            rs = sum(matrix[i])
            print(f"S{i+1:2d} │{row_str}  │ Σ={rs}")
        print()

    # Print as sets
    print("  Dạng tập hợp:")
    for i in range(v):
        assets = [j + 1 for j in range(b) if matrix[i][j] == 1]
        print(f"    S{i+1} = {{{', '.join(map(str, assets))}}}")

    # Print dot products
    print(f"\n  Tích vô hướng (tất cả ≤ {lambda_star}):")
    for i1, i2 in combinations(range(v), 2):
        dot = sum(matrix[i1][j] * matrix[i2][j] for j in range(b))
        mark = "✓" if dot <= lambda_star else "✗"
        print(f"    S{i1+1}·S{i2+1} = {dot}  {mark}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Incremental SAT solver for OPD (CSPLib prob065)"
    )
    parser.add_argument("--v", type=int, required=True,
                        help="Number of portfolios (rows)")
    parser.add_argument("--b", type=int, required=True,
                        help="Number of assets (columns)")
    parser.add_argument("--r", type=int, required=True,
                        help="Assets per portfolio (row sum)")
    parser.add_argument("--ub", type=int, default=None,
                        help="Upper bound for λ (default: r)")
    parser.add_argument("--solver", type=str, default="cadical195",
                        help="PySAT solver name (default: cadical195)")

    args = parser.parse_args()

    v, b, r = args.v, args.b, args.r
    lb = compute_lower_bound(v, b, r)
    ub = args.ub if args.ub is not None else r

    print("=" * 60)
    print("Optimal Portfolio Design — Incremental SAT Solver")
    print("=" * 60)
    print(f"  v (portfolios)  = {v}")
    print(f"  b (assets)      = {b}")
    print(f"  r (assets/port) = {r}")
    print(f"  lb(λ)           = {lb}")
    print(f"  UB(λ)           = {ub}")
    print(f"  solver          = {args.solver}")
    print(f"  # pairs         = {v*(v-1)//2}")
    print("=" * 60)

    if ub < lb:
        print(f"\n✗ UB ({ub}) < lb ({lb}). Không có nghiệm.")
        sys.exit(1)

    print("\nĐang xây dựng công thức SAT...\n")
    solver = OPDIncrementalSolver(v, b, r, ub, solver_name=args.solver)

    t_total_start = time.time()
    solver.build()

    matrix, lambda_star = solver.solve()
    t_total = time.time() - t_total_start

    if matrix is not None:
        print_solution(v, b, r, matrix, lambda_star)
        print("\nXác minh nghiệm:")
        verify_solution(v, b, r, matrix, lambda_star)
    else:
        print(f"\n✗ Không tìm được nghiệm (UNSAT cho mọi λ₀ ≤ {ub}).")

    solver.cleanup()
    print(f"\nTổng thời gian: {t_total:.2f}s")


if __name__ == "__main__":
    main()
