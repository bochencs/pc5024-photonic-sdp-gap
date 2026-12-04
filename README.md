# PC-5024: Exact Certified Uniform SDP Relaxation Gap for Binary Dielectric Slabs

## Result

For an $N = 3$-cell one-dimensional finite-difference binary dielectric slab on the permittivity interval $b \in [599999/100000,\; 6] = [5.99999,\; 6.0]$, we construct an exact Gaussian-integer degree-1 Bernstein positive semidefinite matrix polynomial $Y(b) = (1 - t)Y_0 + tY_1$ satisfying every Maxwell rank-relaxation equality $A_j Y(b) B_j(b)^\dagger \equiv 0$ identically as a polynomial in $b$.

This certifies the uniform additive relaxation gap
$$U(b) - P^*(b) \ge 0.032757 \qquad (\mathbf{32,757\text{ ppm}}\text{ of incident power})$$
for every real $b \in [5.99999,\; 6.0]$, strictly excluding any rank-one SDP optimum across the interval and improving the published trivial bound of $0\text{ ppm}$ (**L3**).

## Method

1. Formulate the polynomial identities $A_j Y(b) B_j(b)^\dagger \equiv 0$ as an exact homogeneous linear system over $\mathbb{Q}$ in the Hermitian coordinates of $(Y_0, Y_1)$.
2. Compute an exact rational nullspace basis via fraction-exact RREF.
3. Solve a strictly positive definite SDP ($Y_j \succeq \delta I$, $\delta = 5 \times 10^{-5}$) over the nullspace coordinates using Clarabel to maximize $L = \min_j f Y_j f^\dagger / (Y_j)_{**}$.
4. Round the nullspace coordinates to exact rationals, compute exact rational Hermitian $LDL^\dagger$ factorizations of $Y_0$ and $Y_1$, and clear denominators to obtain positive integer weights and Gaussian-integer Gram vectors.

## Files

- `submission/certificate.json` — exact Gaussian-integer Bernstein certificate.
- `solve.py` — standalone script that reproduces `submission/certificate.json`.
- `check_output.txt` — verifier JSON verdict.

## Verification

```bash
python3 solve.py
python3 -I /path/to/PC-005024/tests/verifier/check.py submission
```

## Reference

- S. Gertler et al., *Science Advances* (2025), DOI: `10.1126/sciadv.adl3237` ([arXiv:2303.17691](https://arxiv.org/abs/2303.17691), Eqs. (5)–(6), (14)–(15)).
