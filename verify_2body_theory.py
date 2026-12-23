"""
Symbolic Proof (SymPy) of the 1PN Lorentz-Boost Invariance Condition (Golubenkov-Smorodinskii Theorem)
for an arbitrary 2-body Newtonian central potential V(r) and arbitrary mediating field spin s in {0, 1, 2}.

Checks whether the action S = int L dt is invariant (delta L = d(Lambda)/dt + O(1/c^4))
under the 1PN Lorentz boost evaluated at equal coordinate time t:
  delta x_a = -eps * t + (1/c^2) * (eps . x_a) * v_a
  delta v_a = -eps + (1/c^2) * [ (eps . v_a) * v_a + (eps . x_a) * a_a ]
along the leading Newtonian equations of motion m_a * a_a = -grad_a V(r).
"""

import sympy as sp


def main():
    t, c, m1, m2 = sp.symbols("t c m1 m2", positive=True)
    # Work in 2D without loss of generality: boost eps = (eps_x, 0)
    eps_x = sp.Symbol("eps_x", real=True)
    x1, y1, x2, y2 = sp.symbols("x1 y1 x2 y2", real=True)
    vx1, vy1, vx2, vy2 = sp.symbols("vx1 vy1 vx2 vy2", real=True)

    rx = x1 - x2
    ry = y1 - y2
    r = sp.sqrt(rx**2 + ry**2)
    u = sp.Symbol("u", positive=True)
    V_u = sp.Function("V")(u)
    V = V_u.subs(u, r)
    dV = sp.diff(V_u, u).subs(u, r)

    # Newtonian accelerations a_a = -(1/m_a) grad_a V(r)
    ax1 = -(dV * rx / r) / m1
    ay1 = -(dV * ry / r) / m1
    ax2 = +(dV * rx / r) / m2
    ay2 = +(dV * ry / r) / m2

    # General parameterization of O(1/c^2) 2-body interaction Lagrangian:
    # L_int_2 = (1 / (2 c^2)) * [ c1 * V * (v1 . v2) + c2 * r * V'(r) * (v1 . n)(v2 . n)
    #                             + kappa * V * |v1 - v2|^2 ]
    c1, c2, kappa = sp.symbols("c1 c2 kappa", real=True)

    v1_sq = vx1**2 + vy1**2
    v2_sq = vx2**2 + vy2**2
    v1_dot_v2 = vx1 * vx2 + vy1 * vy2
    v1_dot_n = (vx1 * rx + vy1 * ry) / r
    v2_dot_n = (vx2 * rx + vy2 * ry) / r
    vrel_sq = (vx1 - vx2)**2 + (vy1 - vy2)**2

    L = (
        sp.Rational(1, 2) * (m1 * v1_sq + m2 * v2_sq)
        + sp.Rational(1, 8) / c**2 * (m1 * v1_sq**2 + m2 * v2_sq**2)
        - V
        + (sp.Rational(1, 2) / c**2) * (
            c1 * V * v1_dot_v2
            + c2 * r * dV * v1_dot_n * v2_dot_n
            + kappa * V * vrel_sq
        )
    )

    # Infinitesimal 1PN Lorentz boost along x-axis by eps_x:
    dx1 = -eps_x * t + (eps_x * x1 * vx1) / c**2
    dy1 = (eps_x * x1 * vy1) / c**2
    dx2 = -eps_x * t + (eps_x * x2 * vx2) / c**2
    dy2 = (eps_x * x2 * vy2) / c**2

    dvx1 = -eps_x + eps_x * (vx1**2 + x1 * ax1) / c**2
    dvy1 = eps_x * (vx1 * vy1 + x1 * ay1) / c**2
    dvx2 = -eps_x + eps_x * (vx2**2 + x2 * ax2) / c**2
    dvy2 = eps_x * (vx2 * vy2 + x2 * ay2) / c**2

    delta_L = (
        sp.diff(L, x1) * dx1 + sp.diff(L, y1) * dy1
        + sp.diff(L, x2) * dx2 + sp.diff(L, y2) * dy2
        + sp.diff(L, vx1) * dvx1 + sp.diff(L, vy1) * dvy1
        + sp.diff(L, vx2) * dvx2 + sp.diff(L, vy2) * dvy2
    )

    # Keep terms up to O(1/c^2) (drop O(1/c^4))
    delta_L_1pn = sp.series(delta_L, c, sp.oo, 3).removeO()

    # Exact total time derivative d(Lambda)/dt along Newtonian trajectories:
    # Lambda = -eps_x * (m1 * x1 + m2 * x2) + (eps_x / (2 c^2)) * [ m1 * x1 * v1^2 + m2 * x2 * v2^2 - (x1 + x2) * V(r) ]
    Lambda = (
        -eps_x * (m1 * x1 + m2 * x2)
        + (eps_x / (2 * c**2)) * (m1 * x1 * v1_sq + m2 * x2 * v2_sq - (x1 + x2) * V)
    )
    dLambda_dt = (
        sp.diff(Lambda, x1) * vx1 + sp.diff(Lambda, y1) * vy1
        + sp.diff(Lambda, x2) * vx2 + sp.diff(Lambda, y2) * vy2
        + sp.diff(Lambda, vx1) * ax1 + sp.diff(Lambda, vy1) * ay1
        + sp.diff(Lambda, vx2) * ax2 + sp.diff(Lambda, vy2) * ay2
    )

    residual = sp.simplify(delta_L_1pn - dLambda_dt)
    print("General residual (delta L - dLambda/dt) at O(1/c^2):")
    print(" ", residual)

    res_gs = sp.simplify(residual.subs({c1: 1, c2: -1}))
    print("\nResidual when (c1 = +1, c2 = -1) for ANY V(r) and ANY spin parameter kappa:")
    print(" ", res_gs)
    assert res_gs == 0, "Lorentz invariance proof failed!"
    print("\nEXACT THEOREM VERIFIED: delta L - dLambda/dt == 0 identically for arbitrary V(r) and arbitrary kappa(spin)!")


if __name__ == "__main__":
    main()
