"""
Exact Analytical 2-Body Relativistic Simulator across Arbitary Potentials V(r) and Field Spins s in {0, 1, 2}.

Unified 2-Body Relativistic Lagrangian (Golubenkov-Smorodinskii / Darwin / EIH linear-in-V class):
  L = K_SR(m1, v1) + K_SR(m2, v2) - V(r)
      + (1 / (2 c^2)) * [ V(r) (v1 . v2) - r V'(r) (v1 . n)(v2 . n) + kappa(s) V(r) |v1 - v2|^2 ]
      + L_self_grav(s=2)

where:
  - s = 0 (Spin-0 Scalar / Meson field):       kappa = +1
  - s = 1 (Spin-1 Vector / Electromagnetic):   kappa =  0  (exact Darwin Lagrangian for V = -alpha/r)
  - s = 2 (Spin-2 Tensor / 1PN EIH Gravity):   kappa = -3  (plus nonlinear EIH static term -(m1+m2)/(2 m1 m2 c^2) V(r)^2)
"""

from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass
from typing import Callable, Dict


SPIN_KAPPA = {
    0: +1.0,  # Spin-0 Scalar field
    1: 0.0,   # Spin-1 Vector field (Electromagnetism / Darwin)
    2: -3.0,  # Spin-2 Tensor field (General Relativity / EIH)
}

SPIN_JP_NAMES = {
    0: "スピン0 (スカラー場 / 核力・中間子型)",
    1: "スピン1 (ベクトル場 / 電磁気・Darwin型)",
    2: "スピン2 (テンソル場 / 一般相対論重力・EIH型)",
}


@dataclass
class RadialPotential:
    """Provides V(r), V'(r), and V''(r) for exact analytical 2-body Euler-Lagrange dynamics."""
    name: str
    jp_name: str
    is_monomial: bool
    v_fn: Callable[[float | np.ndarray], float | np.ndarray]
    dv_fn: Callable[[float | np.ndarray], float | np.ndarray]
    ddv_fn: Callable[[float | np.ndarray], float | np.ndarray]


def make_pure_spring(k: float = 0.35) -> RadialPotential:
    """Pure monomial spring (r0 = 0): V(r) = 0.5 * k * r^2  =>  r V'(r) == 2 V(r) identically (degenerate!)."""
    return RadialPotential(
        name="pure_spring",
        jp_name="自然長ゼロの純粋バネ V=½kr² (単項式: rV'≡2V)",
        is_monomial=True,
        v_fn=lambda r: 0.5 * k * (r ** 2),
        dv_fn=lambda r: k * r,
        ddv_fn=lambda r: np.full_like(np.asarray(r, dtype=float), k),
    )


def make_natural_spring(k: float = 0.55, r0: float = 0.95, v_offset: float = -0.18) -> RadialPotential:
    """
    Natural-length spring (r0 != 0): V(r) = 0.5 * k * (r - r0)^2 + v_offset.
    Non-monomial: V(r) and r*V'(r) = k*r*(r - r0) are linearly independent across r!
    """
    return RadialPotential(
        name="natural_spring",
        jp_name="自然長つきバネ V=½k(r-r₀)²+V₀ (非単項式: VとrV'が独立)",
        is_monomial=False,
        v_fn=lambda r: 0.5 * k * ((r - r0) ** 2) + v_offset,
        dv_fn=lambda r: k * (r - r0),
        ddv_fn=lambda r: np.full_like(np.asarray(r, dtype=float), k),
    )


def make_coulomb_2body(alpha: float = 0.32) -> RadialPotential:
    """Attractive Inverse-Square 1/r binary: V(r) = -alpha / r (monomial: r V'(r) == -V(r))."""
    return RadialPotential(
        name="coulomb_1r",
        jp_name="逆2乗則 1/r 連星ポテンシャル (未知テスト①)",
        is_monomial=True,
        v_fn=lambda r: -alpha / r,
        dv_fn=lambda r: +alpha / (r ** 2),
        ddv_fn=lambda r: -2.0 * alpha / (r ** 3),
    )


def make_yukawa_2body(alpha: float = 0.42, mu: float = 0.85) -> RadialPotential:
    """Attractive Yukawa screened potential: V(r) = -alpha * exp(-mu * r) / r."""
    def v_fn(r):
        return -alpha * np.exp(-mu * r) / r

    def dv_fn(r):
        return alpha * np.exp(-mu * r) * (1.0 + mu * r) / (r ** 2)

    def ddv_fn(r):
        return -alpha * np.exp(-mu * r) * (2.0 + 2.0 * mu * r + (mu * r) ** 2) / (r ** 3)

    return RadialPotential(
        name="yukawa",
        jp_name="湯川遮蔽ポテンシャル -αe^(-μr)/r (未知テスト②)",
        is_monomial=False,
        v_fn=v_fn,
        dv_fn=dv_fn,
        ddv_fn=ddv_fn,
    )


def make_morse_2body(De: float = 0.28, a: float = 1.15, re: float = 1.05) -> RadialPotential:
    """Anharmonic Morse molecular binary potential: V(r) = De * ((1 - exp(-a*(r - re)))^2 - 1)."""
    def v_fn(r):
        u = np.exp(-a * (r - re))
        return De * ((1.0 - u) ** 2 - 1.0)

    def dv_fn(r):
        u = np.exp(-a * (r - re))
        return 2.0 * De * a * (1.0 - u) * u

    def ddv_fn(r):
        u = np.exp(-a * (r - re))
        return 2.0 * De * (a ** 2) * u * (2.0 * u - 1.0)

    return RadialPotential(
        name="morse",
        jp_name="モース分子間ポテンシャル (未知テスト③)",
        is_monomial=False,
        v_fn=v_fn,
        dv_fn=dv_fn,
        ddv_fn=ddv_fn,
    )


def simulate_two_body(
    pot: RadialPotential,
    x1_0: np.ndarray,
    x2_0: np.ndarray,
    v1_0: np.ndarray,
    v2_0: np.ndarray,
    t_eval: np.ndarray,
    mode: str = "relativistic",  # "newton", "single_particle_sr", "relativistic"
    spin: int = 1,
    m1: float = 1.0,
    m2: float = 1.0,
    c: float = 1.0,
    include_eih_nonlinear: bool = False,
) -> Dict[str, np.ndarray]:
    """
    High-precision DOP853 2-body simulator with analytical Euler-Lagrange equations
    and exact Legendre-transform Hamiltonian conservation check.
    """
    kappa = SPIN_KAPPA[spin]
    I2 = np.eye(2)
    y0 = np.concatenate([x1_0, x2_0, v1_0, v2_0]).astype(np.float64)

    def eff_potential(r: float):
        V = float(pot.v_fn(r))
        dV = float(pot.dv_fn(r))
        ddV = float(pot.ddv_fn(r))
        if include_eih_nonlinear and spin == 2 and mode == "relativistic":
            # Static EIH 1PN self-gravity correction: V_eff(r) = V(r) + ((m1+m2)/(2 m1 m2 c^2)) V(r)^2
            fac = (m1 + m2) / (2.0 * m1 * m2 * (c ** 2))
            V_stat = V + fac * (V ** 2)
            dV_stat = dV + 2.0 * fac * V * dV
        else:
            V_stat = V
            dV_stat = dV
        return V, dV, ddV, V_stat, dV_stat

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        x1, x2, v1, v2 = y[0:2], y[2:4], y[4:6], y[6:8]
        r_vec = x1 - x2
        r = float(np.linalg.norm(r_vec))
        n = r_vec / r
        V, dV, ddV, _V_stat, dV_stat = eff_potential(r)

        if mode == "newton":
            F1 = -dV * n
            return np.concatenate([v1, v2, F1 / m1, -F1 / m2])

        # Relativistic single-particle kinetic Hessians
        def kin_hess(m: float, v: np.ndarray):
            v2 = min(float(np.dot(v, v)), (0.9999 * c) ** 2)
            g = 1.0 / np.sqrt(1.0 - v2 / (c ** 2))
            return m * (g * I2 + (g ** 3 / (c ** 2)) * np.outer(v, v))

        K1_hess = kin_hess(m1, v1)
        K2_hess = kin_hess(m2, v2)

        if mode == "single_particle_sr":
            F1 = -dV * n
            a1 = np.linalg.solve(K1_hess, F1)
            a2 = np.linalg.solve(K2_hess, -F1)
            return np.concatenate([v1, v2, a1, a2])

        # Full 2-Body Relativistic Lagrangian Euler-Lagrange equations:
        # L_int,2 = 0.5 * A(r) * (v1^2 + v2^2) + v1^T B(r_vec) v2
        # A(r) = (kappa / c^2) * V(r)
        # B(r_vec) = b0(r) * I2 + b1(r) * n n^T
        #   where b0(r) = ((1 - 2*kappa) / (2 c^2)) * V(r),  b1(r) = -(1 / (2 c^2)) * r * V'(r)
        inv_c2 = 1.0 / (c ** 2)
        A = kappa * inv_c2 * V
        dA = kappa * inv_c2 * dV

        b0 = 0.5 * (1.0 - 2.0 * kappa) * inv_c2 * V
        db0 = 0.5 * (1.0 - 2.0 * kappa) * inv_c2 * dV

        b1 = -0.5 * inv_c2 * r * dV
        db1 = -0.5 * inv_c2 * (dV + r * ddV)

        nnT = np.outer(n, n)
        B = b0 * I2 + b1 * nnT

        M11 = K1_hess + A * I2
        M22 = K2_hess + A * I2
        M = np.block([[M11, B], [B, M22]])

        v12 = v1 - v2
        r_dot = float(np.dot(n, v12))
        n_dot = (v12 - r_dot * n) / r

        A_dot = dA * r_dot
        B_dot = (db0 * r_dot) * I2 + (db1 * r_dot) * nnT + b1 * (np.outer(n_dot, n) + np.outer(n, n_dot))

        v1_n = float(np.dot(v1, n))
        v2_n = float(np.dot(v2, n))
        v1_perp = v1 - v1_n * n
        v2_perp = v2 - v2_n * n

        radial_coeff = (
            -dV_stat
            + 0.5 * dA * (float(np.dot(v1, v1)) + float(np.dot(v2, v2)))
            + db0 * float(np.dot(v1, v2))
            + db1 * v1_n * v2_n
        )
        grad_r_L = radial_coeff * n + (b1 / r) * (v2_n * v1_perp + v1_n * v2_perp)

        rhs1 = grad_r_L - A_dot * v1 - B_dot @ v2
        rhs2 = -grad_r_L - A_dot * v2 - B_dot @ v1
        acc = np.linalg.solve(M, np.concatenate([rhs1, rhs2]))
        return np.concatenate([v1, v2, acc[:2], acc[2:]])

    sol = solve_ivp(
        rhs,
        (float(t_eval[0]), float(t_eval[-1])),
        y0,
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(f"2-body integration failed ({pot.name}, {mode}, s={spin}): {sol.message}")

    x1 = sol.y[0:2].T
    x2 = sol.y[2:4].T
    v1 = sol.y[4:6].T
    v2 = sol.y[6:8].T

    # Compute exact conserved Hamiltonian H = v1.p1 + v2.p2 - L to verify conservation
    r_vec = x1 - x2
    r = np.linalg.norm(r_vec, axis=-1)
    n = r_vec / r[:, None]
    V_arr = np.asarray(pot.v_fn(r), dtype=float)
    dV_arr = np.asarray(pot.dv_fn(r), dtype=float)
    if include_eih_nonlinear and spin == 2 and mode == "relativistic":
        V_stat_arr = V_arr + ((m1 + m2) / (2.0 * m1 * m2 * (c ** 2))) * (V_arr ** 2)
    else:
        V_stat_arr = V_arr

    if mode == "newton":
        H = 0.5 * m1 * np.sum(v1 ** 2, axis=-1) + 0.5 * m2 * np.sum(v2 ** 2, axis=-1) + V_arr
    else:
        g1 = 1.0 / np.sqrt(1.0 - np.sum(v1 ** 2, axis=-1) / (c ** 2))
        g2 = 1.0 / np.sqrt(1.0 - np.sum(v2 ** 2, axis=-1) / (c ** 2))
        H_kin = (g1 - 1.0) * m1 * (c ** 2) + (g2 - 1.0) * m2 * (c ** 2)
        if mode == "single_particle_sr":
            H = H_kin + V_arr
        else:
            # Since L_int,2 is homogeneous degree 2 in velocities, v.dL_int2/dv - L_int2 == +L_int2!
            v1_dot_v2 = np.sum(v1 * v2, axis=-1)
            v1_n = np.sum(v1 * n, axis=-1)
            v2_n = np.sum(v2 * n, axis=-1)
            vrel2 = np.sum((v1 - v2) ** 2, axis=-1)
            L_int2 = (0.5 / (c ** 2)) * (
                V_arr * v1_dot_v2 - r * dV_arr * v1_n * v2_n + kappa * V_arr * vrel2
            )
            H = H_kin + V_stat_arr + L_int2

    return {
        "t": t_eval,
        "x1": x1,
        "x2": x2,
        "v1": v1,
        "v2": v2,
        "r": r,
        "V": V_arr,
        "r_dV": r * dV_arr,
        "energy": H,
        "energy_drift": float(np.max(np.abs(H - H[0]))),
    }
