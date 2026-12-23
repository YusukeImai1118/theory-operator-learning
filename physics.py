"""
Exact Newtonian and Special Relativistic 2D Trajectory Simulator.
Units: Natural relativistic units with rest mass m = 1.0, speed of light c = 1.0.
"""

from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass
from typing import Callable, Tuple, Dict


@dataclass
class PotentialSystem:
    name: str
    jp_name: str
    potential_fn: Callable[[np.ndarray], float | np.ndarray]
    force_fn: Callable[[np.ndarray], np.ndarray]  # F(x) = -grad V(x)


def make_harmonic_potential(k: float = 1.0) -> PotentialSystem:
    """2D Isotropic Harmonic Oscillator: V(x) = 0.5 * k * |x|^2"""
    def V(x: np.ndarray) -> np.ndarray:
        return 0.5 * k * np.sum(x ** 2, axis=-1)

    def F(x: np.ndarray) -> np.ndarray:
        return -k * x

    return PotentialSystem(
        name="harmonic",
        jp_name="2次元調和振動子 (学習データ系)",
        potential_fn=V,
        force_fn=F,
    )


def make_coulomb_potential(alpha: float = 0.6, eps: float = 1e-6) -> PotentialSystem:
    """2D Attractive Inverse-Square Potential: V(x) = -alpha / |x|"""
    def V(x: np.ndarray) -> np.ndarray:
        r = np.sqrt(np.sum(x ** 2, axis=-1) + eps ** 2)
        return -alpha / r

    def F(x: np.ndarray) -> np.ndarray:
        r2 = np.sum(x ** 2, axis=-1, keepdims=True) + eps ** 2
        r3 = r2 ** 1.5
        return -alpha * x / r3

    return PotentialSystem(
        name="coulomb_kepler",
        jp_name="逆2乗則クーロン/ケプラー場 (未知テスト①: 歳差運動)",
        potential_fn=V,
        force_fn=F,
    )


def make_two_center_potential(
    alpha1: float = 0.35,
    alpha2: float = 0.25,
    d: float = 0.65,
    beta: float = 0.15,
    eps: float = 0.18,
) -> PotentialSystem:
    """Asymmetric Two-Center + Quartic Confinement (non-central, non-rotationally invariant)."""
    c1 = np.array([-d, 0.0])
    c2 = np.array([d, 0.15])

    def V(x: np.ndarray) -> np.ndarray:
        r1 = np.sqrt(np.sum((x - c1) ** 2, axis=-1) + eps ** 2)
        r2 = np.sqrt(np.sum((x - c2) ** 2, axis=-1) + eps ** 2)
        r4 = np.sum(x ** 2, axis=-1) ** 2
        return -alpha1 / r1 - alpha2 / r2 + 0.25 * beta * r4

    def F(x: np.ndarray) -> np.ndarray:
        d1 = x - c1
        d2 = x - c2
        r1_3 = (np.sum(d1 ** 2, axis=-1, keepdims=True) + eps ** 2) ** 1.5
        r2_3 = (np.sum(d2 ** 2, axis=-1, keepdims=True) + eps ** 2) ** 1.5
        r2 = np.sum(x ** 2, axis=-1, keepdims=True)
        return -alpha1 * d1 / r1_3 - alpha2 * d2 / r2_3 - beta * r2 * x

    return PotentialSystem(
        name="two_center",
        jp_name="非対称2中心＋4次閉じ込め場 (未知テスト②: 非中心力カオス系)",
        potential_fn=V,
        force_fn=F,
    )


def make_rutherford_potential(alpha: float = 0.35, eps: float = 1e-6) -> PotentialSystem:
    """Repulsive Inverse-Square Scattering: V(x) = +alpha / |x|"""
    def V(x: np.ndarray) -> np.ndarray:
        r = np.sqrt(np.sum(x ** 2, axis=-1) + eps ** 2)
        return alpha / r

    def F(x: np.ndarray) -> np.ndarray:
        r2 = np.sum(x ** 2, axis=-1, keepdims=True) + eps ** 2
        r3 = r2 ** 1.5
        return alpha * x / r3

    return PotentialSystem(
        name="rutherford",
        jp_name="ラザフォード反発散乱場 (未知テスト③: 非束縛散乱軌道)",
        potential_fn=V,
        force_fn=F,
    )


def sr_acceleration(x: np.ndarray, v: np.ndarray, force_fn: Callable[[np.ndarray], np.ndarray], m: float = 1.0, c: float = 1.0) -> np.ndarray:
    """
    Exact Special Relativistic acceleration from L = -m c^2 sqrt(1 - v^2/c^2) - V(x):
      dp/dt = F(x),  p = gamma * m * v
      => a = (1 / (gamma * m)) * (F - (v . F / c^2) * v)
    """
    F = force_fn(x)
    v2 = np.sum(v ** 2, axis=-1, keepdims=True)
    v2 = np.clip(v2, 0.0, (0.999999 * c) ** 2)
    inv_gamma = np.sqrt(1.0 - v2 / (c ** 2))
    v_dot_F = np.sum(v * F, axis=-1, keepdims=True)
    return (inv_gamma / m) * (F - (v_dot_F / (c ** 2)) * v)


def simulate_orbit(
    system: PotentialSystem,
    x0: np.ndarray,
    v0: np.ndarray,
    t_eval: np.ndarray,
    relativistic: bool = True,
    m: float = 1.0,
    c: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Simulate 2D trajectory with high-order DOP853 solver."""
    y0 = np.concatenate([x0, v0]).astype(np.float64)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        pos = y[:2]
        vel = y[2:]
        if relativistic:
            acc = sr_acceleration(pos, vel, system.force_fn, m=m, c=c)
        else:
            acc = system.force_fn(pos) / m
        return np.concatenate([vel, acc])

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
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    pos = sol.y[:2].T  # (T, 2)
    vel = sol.y[2:].T  # (T, 2)
    pot = system.potential_fn(pos)
    force = system.force_fn(pos)

    if relativistic:
        v2 = np.clip(np.sum(vel ** 2, axis=-1), 0.0, 0.999999 ** 2)
        gamma = 1.0 / np.sqrt(1.0 - v2 / (c ** 2))
        energy = (gamma - 1.0) * m * (c ** 2) + pot
    else:
        energy = 0.5 * m * np.sum(vel ** 2, axis=-1) + pot

    return {
        "t": t_eval,
        "x": pos,
        "v": vel,
        "V": pot,
        "F": force,
        "energy": energy,
    }


def simulate_two_body_darwin_vs_instantaneous(
    t_eval: np.ndarray,
    x1_0: np.ndarray,
    v1_0: np.ndarray,
    x2_0: np.ndarray,
    v2_0: np.ndarray,
    alpha: float = 0.45,
    c: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Demonstrates Level-2 Multi-Body Wall (Currie-Jordan-Sudarshan / Retardation effect):
    Compares:
      1) Naive Single-Particle Relativistic Lift: instantaneous Coulomb force F_12 = -grad V(|x1(t) - x2(t)|)
         with single-particle relativistic inertia (gamma, gamma^3), ignoring field propagation delay.
      2) Retarded Relativistic 2-Body Dynamics (Darwin Lagrangian to O(v^2/c^2) + full SR kinetic):
         L_Darwin = -m1 c^2 sqrt(1 - v1^2/c^2) - m2 c^2 sqrt(1 - v2^2/c^2) + alpha / r
                    - (alpha / (2 c^2 r)) * [ v1.v2 + ((v1.n)(v2.n)) ]
         (attractive opposite-charge electromagnetic binary with magnetic + retarded electric field coupling).
    """
    y0 = np.concatenate([x1_0, x2_0, v1_0, v2_0]).astype(np.float64)

    def rhs_instantaneous(_t: float, y: np.ndarray) -> np.ndarray:
        x1, x2, v1, v2 = y[0:2], y[2:4], y[4:6], y[6:8]
        r_vec = x1 - x2
        r = np.linalg.norm(r_vec) + 1e-8
        F1 = -alpha * r_vec / (r ** 3)
        F2 = -F1

        def single_sr_acc(v, F):
            v2 = min(float(np.dot(v, v)), 0.99999 ** 2)
            inv_g = np.sqrt(1.0 - v2 / (c ** 2))
            return inv_g * (F - (np.dot(v, F) / (c ** 2)) * v)

        a1 = single_sr_acc(v1, F1)
        a2 = single_sr_acc(v2, F2)
        return np.concatenate([v1, v2, a1, a2])

    def rhs_darwin_retarded(_t: float, y: np.ndarray) -> np.ndarray:
        """Exact Euler-Lagrange of the 2-body Darwin Lagrangian (attractive binary)."""
        x1, x2, v1, v2 = y[0:2], y[2:4], y[4:6], y[6:8]
        r_vec = x1 - x2
        r = np.linalg.norm(r_vec)
        n = r_vec / r
        I2 = np.eye(2)
        nnT = np.outer(n, n)
        # Coupling tensor B(r) = (alpha / (2 c^2 r)) * (I + n n^T)
        # For attractive charges q1*q2 = -alpha:
        # L_int = +alpha / r - (alpha / (2 c^2 r)) * v1^T (I + n n^T) v2
        B = -(alpha / (2.0 * (c ** 2) * r)) * (I2 + nnT)

        def kinetic_hess(v):
            v2 = min(float(np.dot(v, v)), 0.99999 ** 2)
            g = 1.0 / np.sqrt(1.0 - v2 / (c ** 2))
            return g * I2 + (g ** 3 / (c ** 2)) * np.outer(v, v)

        M11 = kinetic_hess(v1)
        M22 = kinetic_hess(v2)
        # Total 4x4 mass matrix M = [[M11, B], [B, M22]]
        M = np.block([[M11, B], [B, M22]])

        # Compute dL/dx1 and convective terms d(B v2)/dt via finite-diff of grad_v, grad_x for exactness
        eps = 1e-7
        def L_int(z1, z2, u1, u2):
            rv = z1 - z2
            dist = np.linalg.norm(rv)
            nv = rv / dist
            ret = -(alpha / (2.0 * (c ** 2) * dist)) * (np.dot(u1, u2) + np.dot(u1, nv) * np.dot(u2, nv))
            return alpha / dist + ret

        # dL/dx1, dL/dx2
        dL_dx1 = np.zeros(2)
        for i in range(2):
            e = np.zeros(2); e[i] = eps
            dL_dx1[i] = (L_int(x1 + e, x2, v1, v2) - L_int(x1 - e, x2, v1, v2)) / (2 * eps)
        dL_dx2 = -dL_dx1

        # d/dt (B(x1 - x2)) * v2  where x_dot = v
        rv_plus = (x1 + eps * v1) - (x2 + eps * v2)
        rv_minus = (x1 - eps * v1) - (x2 - eps * v2)
        def B_mat(rv):
            dist = np.linalg.norm(rv)
            nv = rv / dist
            return -(alpha / (2.0 * (c ** 2) * dist)) * (I2 + np.outer(nv, nv))

        dB_dt = (B_mat(rv_plus) - B_mat(rv_minus)) / (2 * eps)
        rhs1 = dL_dx1 - dB_dt @ v2
        rhs2 = dL_dx2 - dB_dt @ v1
        acc = np.linalg.solve(M, np.concatenate([rhs1, rhs2]))
        return np.concatenate([v1, v2, acc[:2], acc[2:]])

    sol_inst = solve_ivp(rhs_instantaneous, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval, method="DOP853", rtol=1e-9, atol=1e-11)
    sol_ret = solve_ivp(rhs_darwin_retarded, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval, method="DOP853", rtol=1e-9, atol=1e-11)

    return (
        {"t": t_eval, "x1": sol_inst.y[0:2].T, "x2": sol_inst.y[2:4].T},
        {"t": t_eval, "x1": sol_ret.y[0:2].T, "x2": sol_ret.y[2:4].T},
    )
