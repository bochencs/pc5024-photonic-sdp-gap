#!/usr/bin/env python3
"""Construct an exact Gaussian-integer Bernstein SDP gap certificate for PC-5024."""

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path
import argparse
import json

import cvxpy as cp
import numpy as np


LEAD_DENOMINATOR = 65
LEAD_REAL = 63
LEAD_IMAG = 16
LOSS_DENOMINATOR = 20


@dataclass(frozen=True, slots=True)
class GaussianInteger:
    real: int
    imag: int = 0

    def __sub__(self, other):
        return GaussianInteger(self.real - other.real, self.imag - other.imag)

    def __mul__(self, other):
        return GaussianInteger(
            self.real * other.real - self.imag * other.imag,
            self.real * other.imag + self.imag * other.real,
        )

    def scaled(self, integer):
        return GaussianInteger(integer * self.real, integer * self.imag)

    def conjugate(self):
        return GaussianInteger(self.real, -self.imag)


def slab_coefficients(*permittivities):
    lead_scale = LOSS_DENOMINATOR * lcm(*(b.denominator for b in permittivities))
    scale = LEAD_DENOMINATOR * lead_scale
    wave = 2 * (LEAD_DENOMINATOR - LEAD_REAL) * lead_scale
    lead = GaussianInteger(LEAD_REAL, LEAD_IMAG).scaled(lead_scale)
    drive = GaussianInteger(0, -2 * lead.imag)
    diagonals = []
    for b in permittivities:
        interior = GaussianInteger(
            2 * scale - (wave // b.denominator) * b.numerator,
            -(wave // LOSS_DENOMINATOR),
        )
        diagonals.append((interior, interior - lead))
    return scale, drive, diagonals


def residual_row(site, cells, scale, drive, diagonals):
    interior, edge = diagonals
    row = [(site, edge if site in (0, cells - 1) else interior)]
    if site > 0:
        row.append((site - 1, GaussianInteger(-scale)))
    if site < cells - 1:
        row.append((site + 1, GaussianInteger(-scale)))
    if site == 0:
        row.append((cells, drive.scaled(-1)))
    return row


def build_certificate(
    cells=3,
    lo=Fraction(599999, 100000),
    hi=Fraction(6, 1),
    degree=1,
    quant=20000,
    delta=5e-5,
):
    scale, drive, (first, low, high) = slab_coefficients(Fraction(1), lo, hi)
    m_dim = cells + 1
    count = degree + 1

    var_idx = {}
    nv_mat = 0
    for p in range(m_dim):
        var_idx[(p, p, "re")] = nv_mat
        nv_mat += 1
    for p in range(m_dim):
        for q in range(p + 1, m_dim):
            var_idx[(p, q, "re")] = nv_mat
            nv_mat += 1
            var_idx[(p, q, "im")] = nv_mat
            nv_mat += 1
    total_vars = count * nv_mat

    # Exact homogeneous linear system for A_j Y(b) B_j(b)^dagger == 0 identically in b.
    rows = []
    for site in range(cells):
        row1 = residual_row(site, cells, scale, drive, first)
        row_lo = residual_row(site, cells, scale, drive, low)
        row_hi = residual_row(site, cells, scale, drive, high)
        for j in range(count + 1):
            eq_re, eq_im = {}, {}

            def add_contrib(mat_j, r_a, r_b, mult):
                base = mat_j * nv_mat
                for p, f_a in r_a:
                    for q, f_b in r_b:
                        coef = (f_a * f_b.conjugate()).scaled(mult)
                        a, b = coef.real, coef.imag
                        if p == q:
                            idx = base + var_idx[(p, p, "re")]
                            eq_re[idx] = eq_re.get(idx, 0) + a
                            eq_im[idx] = eq_im.get(idx, 0) + b
                        elif p < q:
                            ir = base + var_idx[(p, q, "re")]
                            ii = base + var_idx[(p, q, "im")]
                            eq_re[ir] = eq_re.get(ir, 0) + a
                            eq_re[ii] = eq_re.get(ii, 0) - b
                            eq_im[ir] = eq_im.get(ir, 0) + b
                            eq_im[ii] = eq_im.get(ii, 0) + a
                        else:
                            ir = base + var_idx[(q, p, "re")]
                            ii = base + var_idx[(q, p, "im")]
                            eq_re[ir] = eq_re.get(ir, 0) + a
                            eq_re[ii] = eq_re.get(ii, 0) + b
                            eq_im[ir] = eq_im.get(ir, 0) + b
                            eq_im[ii] = eq_im.get(ii, 0) - a

            if j < count:
                add_contrib(j, row1, row_lo, count - j)
            if j > 0:
                add_contrib(j - 1, row1, row_hi, j)
            for eq in (eq_re, eq_im):
                eq = {k: v for k, v in eq.items() if v != 0}
                if eq:
                    rows.append(eq)

    # Exact rational RREF to compute an exact nullspace basis.
    mat = [[Fraction(0)] * total_vars for _ in range(len(rows))]
    for r_i, eq in enumerate(rows):
        for c_i, val in eq.items():
            mat[r_i][c_i] = Fraction(val)

    pivots = []
    r = 0
    for c in range(total_vars):
        piv = next((i for i in range(r, len(mat)) if mat[i][c] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        mat[r] = [x / pv for x in mat[r]]
        for i in range(len(mat)):
            if i != r and mat[i][c] != 0:
                fac = mat[i][c]
                mat[i] = [mat[i][k] - fac * mat[r][k] for k in range(total_vars)]
        pivots.append(c)
        r += 1
        if r == len(mat):
            break

    pivot_set = set(pivots)
    free_cols = [c for c in range(total_vars) if c not in pivot_set]
    basis_frac = []
    for fc in free_cols:
        vec = [Fraction(0)] * total_vars
        vec[fc] = Fraction(1)
        for row_i, pc in enumerate(pivots):
            vec[pc] = -mat[row_i][fc]
        basis_frac.append(vec)

    k = len(free_cols)
    b_float = np.array([[float(x) for x in col] for col in basis_frac], dtype=np.float64).T
    col_norms = np.linalg.norm(b_float, axis=0)
    b_norm = b_float / col_norms[None, :]

    beta = cp.Variable(k)
    y_vec = b_norm @ beta
    t_obj = cp.Variable()
    cons = []
    for j in range(count):
        base = j * nv_mat
        re_y = cp.Variable((m_dim, m_dim), symmetric=True)
        im_y = cp.Variable((m_dim, m_dim))
        for p in range(m_dim):
            cons.append(re_y[p, p] == y_vec[base + var_idx[(p, p, "re")]])
            cons.append(im_y[p, p] == 0)
            for q in range(p + 1, m_dim):
                cons.append(re_y[p, q] == y_vec[base + var_idx[(p, q, "re")]])
                cons.append(im_y[p, q] == y_vec[base + var_idx[(p, q, "im")]])
                cons.append(im_y[q, p] == -im_y[p, q])
        blk = cp.bmat([[re_y, -im_y], [im_y, re_y]])
        cons.append(blk >> delta * np.eye(2 * m_dim))
        cons.append(re_y[cells, cells] == 1.0)
        cons.append(re_y[0, 0] + re_y[cells, cells] - 2.0 * re_y[0, cells] >= t_obj)

    prob = cp.Problem(cp.Maximize(t_obj), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)

    alpha_val = beta.value / col_norms
    alpha_rat = [Fraction(int(round(a * quant)), quant) for a in alpha_val]
    y_rat = [Fraction(0)] * total_vars
    for r_i, ar in enumerate(alpha_rat):
        if ar != 0:
            col = basis_frac[r_i]
            for idx in range(total_vars):
                if col[idx] != 0:
                    y_rat[idx] += ar * col[idx]

    def c_mul(a, b):
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def c_conj(a):
        return (a[0], -a[1])

    def c_div_real(a, denom):
        return (a[0] / denom, a[1] / denom)

    # Exact rational Hermitian LDL^dagger factorization.
    decomps = []
    for j in range(count):
        base = j * nv_mat
        a_mat = [[(Fraction(0), Fraction(0)) for _ in range(m_dim)] for _ in range(m_dim)]
        for p in range(m_dim):
            a_mat[p][p] = (y_rat[base + var_idx[(p, p, "re")]], Fraction(0))
            for q in range(p + 1, m_dim):
                re = y_rat[base + var_idx[(p, q, "re")]]
                im = y_rat[base + var_idx[(p, q, "im")]]
                a_mat[p][q] = (re, im)
                a_mat[q][p] = (re, -im)
        l_mat = [[(Fraction(1 if i == c else 0), Fraction(0)) for c in range(m_dim)] for i in range(m_dim)]
        d_diag = [Fraction(0)] * m_dim
        for c in range(m_dim):
            s = a_mat[c][c]
            for k2 in range(c):
                lk = l_mat[c][k2]
                s = (s[0] - d_diag[k2] * (lk[0] ** 2 + lk[1] ** 2), s[1])
            assert s[1] == 0 and s[0] > 0, f"Pivot not positive at j={j}, c={c}"
            d_diag[c] = s[0]
            for i in range(c + 1, m_dim):
                t = a_mat[i][c]
                for k2 in range(c):
                    prod = c_mul(l_mat[i][k2], c_conj(l_mat[c][k2]))
                    t = (t[0] - d_diag[k2] * prod[0], t[1] - d_diag[k2] * prod[1])
                l_mat[i][c] = c_div_real(t, d_diag[c])
        terms_j = []
        for c in range(m_dim):
            col_v = [l_mat[i][c] for i in range(m_dim)]
            den = 1
            for re, im in col_v:
                den = lcm(den, re.denominator, im.denominator)
            u_vec = [[int(re * den), int(im * den)] for re, im in col_v]
            g = 0
            for re, im in u_vec:
                g = gcd(g, abs(re), abs(im))
            if g > 1:
                u_vec = [[re // g, im // g] for re, im in u_vec]
                w_frac = d_diag[c] * Fraction(g * g, den * den)
            else:
                w_frac = d_diag[c] / Fraction(den * den)
            terms_j.append((w_frac, u_vec))
        decomps.append(terms_j)

    w_den = 1
    for terms_j in decomps:
        for w_frac, _ in terms_j:
            w_den = lcm(w_den, w_frac.denominator)
    int_weights = [int(w_frac * w_den) for terms_j in decomps for w_frac, _ in terms_j]
    w_gcd = 0
    for w in int_weights:
        w_gcd = gcd(w_gcd, w)

    bernstein = []
    for terms_j in decomps:
        blist = []
        for w_frac, u_vec in terms_j:
            blist.append({"weight": int(w_frac * w_den) // w_gcd, "vector": u_vec})
        bernstein.append(blist)

    return {
        "cells": cells,
        "permittivity_interval": [[lo.numerator, lo.denominator], [hi.numerator, hi.denominator]],
        "bernstein": bernstein,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate a Gaussian-integer Bernstein certificate for PC-5024.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "generated" / "certificate.json",
        help="Output JSON path (default: generated/certificate.json).",
    )
    args = parser.parse_args()

    cert = build_certificate()
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cert, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
