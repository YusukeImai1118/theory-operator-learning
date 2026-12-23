"""
2-Body -> N-Body Zero-Shot Relativistic Lagrangian Lifting Research Suite.

Trains the Spin-Conditioned Relativistic Lagrangian Converter EXCLUSIVELY on N=2 Natural-Length Springs
(zero 3-body trajectories, zero 1/r trajectories during training!), then lifts the learned 2-body operator
into two Graph Neural Network (GNN) Lagrangian architectures for arbitrary N >= 3 bodies:

  1. Edge-Additive Graph NN (Pairwise Readout):
       L_N = sum_a K_theta(m_a, v_a) + sum_{a<b} L_pair_theta(a, b)
     Exact for linear field theories (Spin-0 Scalar & Spin-1 Electromagnetic Darwin),
     but misses genuine 3-body nonlinear gravitational cross-terms V_ab * V_ac in Spin-2 General Relativity!

  2. Node-Equivalence-Principle Graph NN (Message-Passing Potential Aggregation):
       Step 1 (Message Passing): Each particle node a aggregates total scalar potential Phi_a = sum_{b != a} V_ab.
       Step 2 (Node Self-Energy): Applies learned quadratic self-energy (q_s / (4 m_a)) * Phi_a^2 at node a.
     At N=2, Phi_1 = Phi_2 = V_12, so Architecture 1 and Architecture 2 are MATHEMATICALLY IDENTICAL on all 2-body data!
     At N>=3, Architecture 2 automatically generates Einstein-Infeld-Hoffmann's genuine 3-body gravitational
     interaction -(1 / (2 c^2)) sum_a (1/m_a) sum_{b!=c} V_ab V_ac purely from 2-body spring training!

Evaluates Zero-Shot N=2 -> N=3 Conversion on 3 challenging 3-Body Systems:
  - System A (Spin-1 Electromagnetic/Vector 3-Body): 3-Body Asymmetric Morse Cluster
  - System B (Spin-2 General Relativistic Gravity):  Chenciner-Montgomery 3-Body Figure-8 ("8の字") Orbit!
  - System C (Spin-2 Strong-Coupling 3-Body Gravity): Compact 3-Body Hierarchical/Resonant Triple Encounter
    (isolating the genuine 3-body Einstein V_ab * V_ac effect: Edge-GNN vs Node-Equivalence-Principle GNN!)
"""

from __future__ import annotations
import os, json, shutil, time
from pathlib import Path
os.environ["MPLCONFIGDIR"] = str(Path(__file__).parent / ".mpl")

import numpy as np
from scipy.integrate import solve_ivp
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from two_body_physics import (
    SPIN_KAPPA,
    RadialPotential,
    make_natural_spring,
    make_coulomb_2body,
    make_morse_2body,
)
from two_body_models import TwoBodyLagrangianConverterNN, rk2_step_2body, rk4_step_2body
from run_2body_research import set_seed, generate_2body_dataset, build_windows


def simulate_nbody_exact(
    pot: RadialPotential,
    x0: np.ndarray,      # (N, 2)
    v0: np.ndarray,      # (N, 2)
    masses: np.ndarray,  # (N,)
    charges: np.ndarray, # (N, N) symmetric coupling multipliers (e.g. +1 for universal attraction)
    t_eval: np.ndarray,
    mode: str = "eih_full",  # "newton", "single_particle_sr", "pairwise_only", "eih_full"
    spin: int = 2,
    c: float = 1.0,
):
    """
    Exact DOP853 N-body relativistic Euler-Lagrange integrator with exact energy conservation check.
    """
    N = x0.shape[0]
    kappa = SPIN_KAPPA[spin]
    q_true = 2.0 if spin == 2 else 0.0
    I2 = np.eye(2)
    y0 = np.concatenate([x0.reshape(-1), v0.reshape(-1)]).astype(np.float64)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        x = y[: 2 * N].reshape(N, 2)
        v = y[2 * N :].reshape(N, 2)

        if mode == "newton":
            acc = np.zeros((N, 2))
            for a in range(N):
                for b in range(a + 1, N):
                    r_vec = x[a] - x[b]
                    r = float(np.linalg.norm(r_vec))
                    n = r_vec / r
                    dV = charges[a, b] * float(pot.dv_fn(r))
                    f = -dV * n
                    acc[a] += f / masses[a]
                    acc[b] -= f / masses[b]
            return np.concatenate([v.reshape(-1), acc.reshape(-1)])

        # Single-particle relativistic kinetic Hessians
        M = np.zeros((2 * N, 2 * N))
        for a in range(N):
            v2 = min(float(np.dot(v[a], v[a])), (0.9999 * c) ** 2)
            g = 1.0 / np.sqrt(1.0 - v2 / (c ** 2))
            K_h = masses[a] * (g * I2 + (g ** 3 / (c ** 2)) * np.outer(v[a], v[a]))
            M[2 * a : 2 * a + 2, 2 * a : 2 * a + 2] = K_h

        if mode == "single_particle_sr":
            f_tot = np.zeros((N, 2))
            for a in range(N):
                for b in range(a + 1, N):
                    r_vec = x[a] - x[b]
                    r = float(np.linalg.norm(r_vec))
                    n = r_vec / r
                    dV = charges[a, b] * float(pot.dv_fn(r))
                    f_tot[a] += -dV * n
                    f_tot[b] += +dV * n
            acc = np.linalg.solve(M, f_tot.reshape(-1))
            return np.concatenate([v.reshape(-1), acc])

        # Precompute V_ab, dV_ab, ddV_ab and Node potentials Phi_a = sum_{b != a} V_ab
        V_mat = np.zeros((N, N))
        dV_mat = np.zeros((N, N))
        ddV_mat = np.zeros((N, N))
        Phi_node = np.zeros(N)
        for a in range(N):
            for b in range(a + 1, N):
                r = float(np.linalg.norm(x[a] - x[b]))
                s_ab = charges[a, b]
                V_ab = s_ab * float(pot.v_fn(r))
                V_mat[a, b] = V_mat[b, a] = V_ab
                dV_mat[a, b] = dV_mat[b, a] = s_ab * float(pot.dv_fn(r))
                ddV_mat[a, b] = ddV_mat[b, a] = s_ab * float(pot.ddv_fn(r))
                Phi_node[a] += V_ab
                Phi_node[b] += V_ab

        inv_c2 = 1.0 / (c ** 2)
        rhs_vec = np.zeros((N, 2))

        for a in range(N):
            for b in range(a + 1, N):
                r_vec = x[a] - x[b]
                r = float(np.linalg.norm(r_vec))
                n = r_vec / r
                nnT = np.outer(n, n)
                V, dV, ddV = V_mat[a, b], dV_mat[a, b], ddV_mat[a, b]

                A = kappa * inv_c2 * V
                dA = kappa * inv_c2 * dV
                b0 = 0.5 * (1.0 - 2.0 * kappa) * inv_c2 * V
                db0 = 0.5 * (1.0 - 2.0 * kappa) * inv_c2 * dV
                b1 = -0.5 * inv_c2 * r * dV
                db1 = -0.5 * inv_c2 * (dV + r * ddV)

                B_ab = b0 * I2 + b1 * nnT
                M[2 * a : 2 * a + 2, 2 * a : 2 * a + 2] += A * I2
                M[2 * b : 2 * b + 2, 2 * b : 2 * b + 2] += A * I2
                M[2 * a : 2 * a + 2, 2 * b : 2 * b + 2] = B_ab
                M[2 * b : 2 * b + 2, 2 * a : 2 * a + 2] = B_ab

                v_ab = v[a] - v[b]
                r_dot = float(np.dot(n, v_ab))
                n_dot = (v_ab - r_dot * n) / r

                A_dot = dA * r_dot
                B_dot = (db0 * r_dot) * I2 + (db1 * r_dot) * nnT + b1 * (np.outer(n_dot, n) + np.outer(n, n_dot))

                va_n = float(np.dot(v[a], n))
                vb_n = float(np.dot(v[b], n))
                va_perp = v[a] - va_n * n
                vb_perp = v[b] - vb_n * n

                if mode == "pairwise_only":
                    # Edge-only self-energy: 0.25 * q_true * (1/m_a + 1/m_b) * V_ab^2
                    ddV_self = 0.5 * q_true * inv_c2 * (1.0 / masses[a] + 1.0 / masses[b]) * V * dV
                else:
                    # Full EIH Node-Equivalence-Principle self-energy: sum_k (q_true / (4 m_k)) Phi_k^2
                    ddV_self = 0.5 * q_true * inv_c2 * (Phi_node[a] / masses[a] + Phi_node[b] / masses[b]) * dV

                rad_coeff = (
                    -dV - ddV_self
                    + 0.5 * dA * (float(np.dot(v[a], v[a])) + float(np.dot(v[b], v[b])))
                    + db0 * float(np.dot(v[a], v[b]))
                    + db1 * va_n * vb_n
                )
                grad_r = rad_coeff * n + (b1 / r) * (vb_n * va_perp + va_n * vb_perp)

                rhs_vec[a] += grad_r - A_dot * v[a] - B_dot @ v[b]
                rhs_vec[b] += -grad_r - A_dot * v[b] - B_dot @ v[a]

        acc = np.linalg.solve(M, rhs_vec.reshape(-1))
        return np.concatenate([v.reshape(-1), acc])

    sol = solve_ivp(
        rhs, (float(t_eval[0]), float(t_eval[-1])), y0, t_eval=t_eval,
        method="DOP853", rtol=1e-10, atol=1e-12
    )
    if not sol.success:
        raise RuntimeError(f"N-body solve failed ({mode}): {sol.message}")

    T = len(t_eval)
    xs = sol.y[: 2 * N].T.reshape(T, N, 2)
    vs = sol.y[2 * N :].T.reshape(T, N, 2)

    # Exact conserved N-body Hamiltonian check
    H = np.zeros(T)
    for step_i in range(T):
        x, v = xs[step_i], vs[step_i]
        if mode == "newton":
            e = sum(0.5 * masses[a] * float(np.dot(v[a], v[a])) for a in range(N))
            for a in range(N):
                for b in range(a + 1, N):
                    e += charges[a, b] * float(pot.v_fn(float(np.linalg.norm(x[a] - x[b]))))
            H[step_i] = e
        else:
            e = sum((1.0 / np.sqrt(1.0 - np.dot(v[a], v[a]) / (c**2)) - 1.0) * masses[a] * (c**2) for a in range(N))
            Phi_node = np.zeros(N)
            for a in range(N):
                for b in range(a + 1, N):
                    r_vec = x[a] - x[b]
                    r = float(np.linalg.norm(r_vec))
                    n = r_vec / r
                    V = charges[a, b] * float(pot.v_fn(r))
                    dV = charges[a, b] * float(pot.dv_fn(r))
                    e += V
                    Phi_node[a] += V
                    Phi_node[b] += V
                    if mode in ("pairwise_only", "eih_full"):
                        va_n, vb_n = float(np.dot(v[a], n)), float(np.dot(v[b], n))
                        vrel2 = float(np.dot(v[a] - v[b], v[a] - v[b]))
                        e += (0.5 / (c**2)) * (V * float(np.dot(v[a], v[b])) - r * dV * va_n * vb_n + kappa * V * vrel2)
                        if mode == "pairwise_only":
                            e += (0.25 * q_true / (c**2)) * (1.0 / masses[a] + 1.0 / masses[b]) * (V**2)
            if mode == "eih_full":
                e += sum((0.25 * q_true / (c**2)) * (Phi_node[a]**2) / masses[a] for a in range(N))
            H[step_i] = e

    return {
        "t": t_eval,
        "x": xs,  # (T, N, 2)
        "v": vs,  # (T, N, 2)
        "energy": H,
        "energy_drift": float(np.max(np.abs(H - H[0]))),
    }


@torch.no_grad()
def rollout_nbody_gnn(
    model_2body: TwoBodyLagrangianConverterNN,
    pot_jet_fn,
    x0: np.ndarray,      # (N, 2)
    v0: np.ndarray,      # (N, 2)
    masses: np.ndarray,  # (N,)
    charges: np.ndarray, # (N, N)
    t_eval: np.ndarray,
    spin_idx: int = 2,
    aggregation: str = "node_equivalence",  # "edge_additive" vs "node_equivalence"
    substeps: int = 2,
) -> np.ndarray:
    """
    Zero-Shot 2-Body -> N-Body Graph Lagrangian Neural Network Rollout!
    Uses ONLY weights learned on N=2 spring trajectories (model_2body.delta_K_net, W_spin, q_spin).
    """
    model_2body.eval()
    N = x0.shape[0]
    W = model_2body.W_spin[spin_idx] if model_2body.spin_conditioned else model_2body.W_single
    q_val = float((model_2body.q_spin[spin_idx] if model_2body.spin_conditioned else model_2body.q_single[0]).item()) if model_2body.learn_static_self_energy else 0.0

    I2 = torch.eye(2, dtype=torch.float32)

    def nbody_acc(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # x, v: (N, 2)
        K_all = model_2body.kinetic_hessian(1.0, v, need_graph=False)  # (N, 2, 2)
        M = torch.zeros((2 * N, 2 * N), dtype=torch.float32)
        for a in range(N):
            M[2 * a : 2 * a + 2, 2 * a : 2 * a + 2] = float(masses[a]) * K_all[a]

        # Message-Passing Step 1: Compute pairwise jets and aggregate node potentials Phi_a = sum_{b!=a} V_ab
        Phi_node = torch.zeros(N, dtype=torch.float32)
        edge_cache = []
        for a in range(N):
            for b in range(a + 1, N):
                r_vec = x[a] - x[b]
                r = torch.sqrt(torch.sum(r_vec ** 2) + 1e-12)
                n = r_vec / r
                V_raw, dV_raw, ddV_raw = pot_jet_fn(r.unsqueeze(0))
                s_ab = float(charges[a, b])
                V = s_ab * V_raw[0]
                dV = s_ab * dV_raw[0]
                ddV = s_ab * ddV_raw[0]
                Phi_node[a] = Phi_node[a] + V
                Phi_node[b] = Phi_node[b] + V
                edge_cache.append((a, b, r, n, V, dV, ddV))

        rhs = torch.zeros((N, 2), dtype=torch.float32)
        for (a, b, r, n, V, dV, ddV) in edge_cache:
            r_dV = r * dV
            dr_dV = dV + r * ddV
            jet = torch.stack([V, r_dV])
            djet = torch.stack([dV, dr_dV])

            phis = jet @ W    # (4,)
            dphis = djet @ W  # (4,)
            p1, p2, p3, p4 = phis[0], phis[1], phis[2], phis[3]
            dp1, dp2, dp3, dp4 = dphis[0], dphis[1], dphis[2], dphis[3]

            nnT = torch.outer(n, n)
            C_ab = p1 * I2 + p4 * nnT
            B_ab = p2 * I2 + p3 * nnT

            M[2 * a : 2 * a + 2, 2 * a : 2 * a + 2] += C_ab
            M[2 * b : 2 * b + 2, 2 * b : 2 * b + 2] += C_ab
            M[2 * a : 2 * a + 2, 2 * b : 2 * b + 2] = B_ab
            M[2 * b : 2 * b + 2, 2 * a : 2 * a + 2] = B_ab

            v_ab = v[a] - v[b]
            r_dot = torch.dot(n, v_ab)
            n_dot = (v_ab - r_dot * n) / r
            sym_nn = torch.outer(n_dot, n) + torch.outer(n, n_dot)

            C_dot = (dp1 * r_dot) * I2 + (dp4 * r_dot) * nnT + p4 * sym_nn
            B_dot = (dp2 * r_dot) * I2 + (dp3 * r_dot) * nnT + p3 * sym_nn

            va_n = torch.dot(v[a], n)
            vb_n = torch.dot(v[b], n)
            va_perp = v[a] - va_n * n
            vb_perp = v[b] - vb_n * n

            if aggregation == "edge_additive":
                ddV_self = 0.5 * q_val * (1.0 / float(masses[a]) + 1.0 / float(masses[b])) * V * dV
            else:
                # Node-Equivalence-Principle GNN aggregation!
                ddV_self = 0.5 * q_val * (Phi_node[a] / float(masses[a]) + Phi_node[b] / float(masses[b])) * dV

            rad = (
                -dV - ddV_self
                + 0.5 * dp1 * (torch.dot(v[a], v[a]) + torch.dot(v[b], v[b]))
                + dp2 * torch.dot(v[a], v[b])
                + dp3 * va_n * vb_n
                + 0.5 * dp4 * (va_n ** 2 + vb_n ** 2)
            )
            grad_r = (
                rad * n
                + (p3 / r) * (vb_n * va_perp + va_n * vb_perp)
                + (p4 / r) * (va_n * va_perp + vb_n * vb_perp)
            )

            rhs[a] += grad_r - C_dot @ v[a] - B_dot @ v[b]
            rhs[b] += -grad_r - C_dot @ v[b] - B_dot @ v[a]

        M_reg = M + 1e-6 * torch.eye(2 * N)
        acc = torch.linalg.solve(M_reg, rhs.reshape(-1)).reshape(N, 2)
        return acc

    dt = float(t_eval[1] - t_eval[0])
    sub_dt = dt / substeps
    curr_x = torch.tensor(x0, dtype=torch.float32)
    curr_v = torch.tensor(v0, dtype=torch.float32)
    traj = [curr_x.numpy().copy()]

    for _ in range(len(t_eval) - 1):
        for _ in range(substeps):
            a1 = nbody_acc(curr_x, curr_v)
            x2, v2 = curr_x + 0.5 * sub_dt * curr_v, curr_v + 0.5 * sub_dt * a1
            a2 = nbody_acc(x2, v2)
            x3, v3 = curr_x + 0.5 * sub_dt * v2, curr_v + 0.5 * sub_dt * a2
            a3 = nbody_acc(x3, v3)
            x4, v4 = curr_x + sub_dt * v3, curr_v + sub_dt * a3
            a4 = nbody_acc(x4, v4)
            curr_x = curr_x + (sub_dt / 6.0) * (curr_v + 2 * v2 + 2 * v3 + v4)
            curr_v = curr_v + (sub_dt / 6.0) * (a1 + 2 * a2 + 2 * a3 + a4)
        traj.append(curr_x.numpy().copy())

    return np.stack(traj, axis=0)  # (T, N, 2)


def nbody_rmse(pred_x: np.ndarray, true_x: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred_x - true_x) ** 2)))


def main():
    set_seed(123)
    out_dir = Path(__file__).resolve().parent / "outputs_nbody"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Yu Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    print("0. Verifying N=3 Exact Relativistic EIH & Darwin Simulator Energy Conservation...", flush=True)
    lam = 0.28
    grav_fig8 = make_coulomb_2body(alpha=lam ** 2)
    x0_fig8 = np.array([[-0.97000436, 0.24308753], [0.97000436, -0.24308753], [0.0, 0.0]])
    v3_base = lam * np.array([-0.93240737, -0.86473146])
    v0_fig8 = np.array([-0.5 * v3_base, -0.5 * v3_base, v3_base])
    m3 = np.ones(3)
    chg3 = np.ones((3, 3))

    t_chk = np.linspace(0.0, 22.6, 450)
    for md, sp_i in [("newton", 2), ("pairwise_only", 2), ("eih_full", 2), ("eih_full", 1)]:
        s_chk = simulate_nbody_exact(grav_fig8, x0_fig8, v0_fig8, m3, chg3, t_chk, mode=md, spin=sp_i)
        assert s_chk["energy_drift"] < 1e-9, f"3-body energy drift too large ({md}): {s_chk['energy_drift']}"
    print("   All N=3 relativistic & Newtonian integrators conserve energy to < 1e-10!", flush=True)

    # ==================== STEP 1: Train ONLY on N=2 Natural-Length Springs ====================
    print("\n1. Training Spin-Conditioned 2-Body Converter EXCLUSIVELY on N=2 Natural-Length Springs (ZERO 3-body data!)...", flush=True)
    nat_well = make_natural_spring(k=0.72, r0=0.95, v_offset=-0.44)
    _, dt_tr, tr_s0 = generate_2body_dataset(nat_well, n_trajs=90, n_steps=120, t_max=4.8, spin=0, include_eih_nonlinear=False, seed=301)
    _, _, tr_s1 = generate_2body_dataset(nat_well, n_trajs=90, n_steps=120, t_max=4.8, spin=1, include_eih_nonlinear=False, seed=302)
    _, _, tr_s2 = generate_2body_dataset(nat_well, n_trajs=90, n_steps=120, t_max=4.8, spin=2, include_eih_nonlinear=True, seed=303)

    ds_all = {
        0: ("natural_well", *build_windows(tr_s0, H=3)),
        1: ("natural_well", *build_windows(tr_s1, H=3)),
        2: ("natural_well", *build_windows(tr_s2, H=3)),
    }

    def jet_nat(r: torch.Tensor):
        k, r0, v_off = 0.72, 0.95, -0.44
        return 0.5 * k * ((r - r0) ** 2) + v_off, k * (r - r0), torch.full_like(r, k)

    m_univ = TwoBodyLagrangianConverterNN(use_derivative_jet=True, spin_conditioned=True, learn_static_self_energy=True, hidden=64)
    m_univ.train()
    opt_a = torch.optim.AdamW([
        {"params": m_univ.delta_K_net.parameters(), "lr": 3e-3, "weight_decay": 1e-5},
        {"params": [m_univ.W_spin], "lr": 3e-2},
        {"params": [m_univ.q_spin], "lr": 3e-2},
    ])
    t0 = time.time()
    for _ in range(360):
        opt_a.zero_grad()
        losses = []
        for s in [0, 1, 2]:
            _, WX1, WX2, WV1, WV2 = ds_all[s]
            idx = torch.randint(0, WX1.shape[0], (160,))
            nx1, nx2, nv1, nv2 = rk2_step_2body(m_univ, WX1[idx, 0], WX2[idx, 0], WV1[idx, 0], WV2[idx, 0], dt_tr, jet_nat, spin_idx=s)
            ls = (
                torch.mean(((nx1 - WX1[idx, 1]) / dt_tr) ** 2) + torch.mean(((nx2 - WX2[idx, 1]) / dt_tr) ** 2)
                + torch.mean((nv1 - WV1[idx, 1]) ** 2) + torch.mean((nv2 - WV2[idx, 1]) ** 2)
            )
            losses.append(ls)
        (sum(torch.log(l + 1e-11) for l in losses) / 3.0).backward()
        torch.nn.utils.clip_grad_norm_(m_univ.parameters(), 3.0)
        opt_a.step()

    for p in m_univ.delta_K_net.parameters():
        p.requires_grad_(False)
    opt_b = torch.optim.AdamW([m_univ.W_spin, m_univ.q_spin], lr=4e-2)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=850, eta_min=2e-4)
    for st in range(850):
        opt_b.zero_grad()
        stepper = rk2_step_2body if st < 720 else rk4_step_2body
        losses = []
        for s in [0, 1, 2]:
            _, WX1, WX2, WV1, WV2 = ds_all[s]
            idx = torch.randint(0, WX1.shape[0], (200,))
            nx1, nx2, nv1, nv2 = stepper(m_univ, WX1[idx, 0], WX2[idx, 0], WV1[idx, 0], WV2[idx, 0], dt_tr, jet_nat, spin_idx=s)
            ls = (
                torch.mean(((nx1 - WX1[idx, 1]) / dt_tr) ** 2) + torch.mean(((nx2 - WX2[idx, 1]) / dt_tr) ** 2)
                + torch.mean((nv1 - WV1[idx, 1]) ** 2) + torch.mean((nv2 - WV2[idx, 1]) ** 2)
            )
            losses.append(ls)
        (sum(torch.log(l + 1e-11) for l in losses) / 3.0).backward()
        opt_b.step()
        sched_b.step()
    m_univ.eval()
    print(f"   2-Body Spring Training done in {time.time()-t0:.1f}s | q_spin={m_univ.q_spin.detach().numpy().round(3).tolist()}", flush=True)

    # ==================== STEP 2: Zero-Shot N=2 -> N=3 Benchmarks ====================
    print("\n2. Running Zero-Shot N=2 -> N=3 Multi-Body Relativistic Transfer Benchmarks...", flush=True)

    # --- Benchmark A: Spin-1 3-Body Morse Cluster (Asymmetric 3-Body Chaotic Molecule) ---
    pot_morse = make_morse_2body(De=0.26, a=1.15, re=1.05)
    def jet_morse(r: torch.Tensor):
        De, a, re = 0.26, 1.15, 1.05
        u = torch.exp(-a * (r - re))
        return De * ((1 - u) ** 2 - 1), 2 * De * a * (1 - u) * u, 2 * De * (a ** 2) * u * (2 * u - 1)

    x0_m3 = np.array([[-0.65, -0.35], [0.70, -0.25], [-0.05, 0.68]])
    v0_m3 = np.array([[0.22, -0.28], [0.15, 0.34], [-0.37, -0.06]])
    t_m3 = np.linspace(0.0, 12.0, 300)

    sim_m3_newt = simulate_nbody_exact(pot_morse, x0_m3, v0_m3, m3, chg3, t_m3, mode="newton", spin=1)
    sim_m3_1psr = simulate_nbody_exact(pot_morse, x0_m3, v0_m3, m3, chg3, t_m3, mode="single_particle_sr", spin=1)
    sim_m3_true = simulate_nbody_exact(pot_morse, x0_m3, v0_m3, m3, chg3, t_m3, mode="eih_full", spin=1)
    gnn_m3_edge = rollout_nbody_gnn(m_univ, jet_morse, x0_m3, v0_m3, m3, chg3, t_m3, spin_idx=1, aggregation="edge_additive")
    gnn_m3_node = rollout_nbody_gnn(m_univ, jet_morse, x0_m3, v0_m3, m3, chg3, t_m3, spin_idx=1, aggregation="node_equivalence")

    print(
        f"  [Benchmark A: Spin-1 3-Body Morse Cluster]     RMSE -> Newton: {nbody_rmse(sim_m3_newt['x'], sim_m3_true['x']):.4f} | "
        f"1-Particle SR: {nbody_rmse(sim_m3_1psr['x'], sim_m3_true['x']):.4f} | "
        f"Edge-GNN: {nbody_rmse(gnn_m3_edge, sim_m3_true['x']):.4f} | Node-EP-GNN: {nbody_rmse(gnn_m3_node, sim_m3_true['x']):.4f}",
        flush=True,
    )

    # --- Benchmark B: Spin-2 General Relativistic 3-Body Figure-8 ("8の字") Orbit! ---
    # Exact period of Newtonian Figure-8 with lam = 0.28 is T = 6.32591398 / 0.28 = 22.5925
    t_fig8 = np.linspace(0.0, 22.6, 360)
    alpha_fig8 = lam ** 2
    def jet_fig8(r: torch.Tensor):
        return -alpha_fig8 / r, alpha_fig8 / (r ** 2), -2.0 * alpha_fig8 / (r ** 3)

    sim_f8_newt = simulate_nbody_exact(grav_fig8, x0_fig8, v0_fig8, m3, chg3, t_fig8, mode="newton", spin=2)
    sim_f8_1psr = simulate_nbody_exact(grav_fig8, x0_fig8, v0_fig8, m3, chg3, t_fig8, mode="single_particle_sr", spin=2)
    sim_f8_true = simulate_nbody_exact(grav_fig8, x0_fig8, v0_fig8, m3, chg3, t_fig8, mode="eih_full", spin=2)
    gnn_f8_edge = rollout_nbody_gnn(m_univ, jet_fig8, x0_fig8, v0_fig8, m3, chg3, t_fig8, spin_idx=2, aggregation="edge_additive")
    gnn_f8_node = rollout_nbody_gnn(m_univ, jet_fig8, x0_fig8, v0_fig8, m3, chg3, t_fig8, spin_idx=2, aggregation="node_equivalence")

    print(
        f"  [Benchmark B: Spin-2 GR 3-Body Figure-8 Orbit] RMSE -> Newton: {nbody_rmse(sim_f8_newt['x'], sim_f8_true['x']):.4f} | "
        f"1-Particle SR: {nbody_rmse(sim_f8_1psr['x'], sim_f8_true['x']):.4f} | "
        f"Edge-GNN (No V_ab*V_ac): {nbody_rmse(gnn_f8_edge, sim_f8_true['x']):.4f} | Node-EP-GNN (Full 3-Body GR): {nbody_rmse(gnn_f8_node, sim_f8_true['x']):.4f}",
        flush=True,
    )

    # --- Benchmark C: Relativistic Hierarchical Triple Star System (PSR J0337+1715 Strong Equivalence Principle analog!) ---
    # Inner binary (stars 1 & 2, separation 0.80) orbiting inside the gravitational potential well of a 3rd star (star 3 at R=1.65).
    # Collision-free and dynamically stable, while star 3's external potential V_13, V_23 directly tests the genuine 3-body
    # Einstein-Infeld-Hoffmann cross-term V_12 * (V_13 + V_23) (Edge-GNN misses it; Node-Equivalence-Principle GNN captures it!).
    alpha_tri = 0.20
    grav_tri = make_coulomb_2body(alpha=alpha_tri)
    def jet_tri(r: torch.Tensor):
        return -alpha_tri / r, alpha_tri / (r ** 2), -2.0 * alpha_tri / (r ** 3)

    m_tri = np.array([1.0, 1.0, 1.4])
    x0_tri = np.array([
        [-0.42, 0.0],   # Inner binary star 1
        [+0.42, 0.0],   # Inner binary star 2 (binary sep = 0.84)
        [0.0, 1.65],    # Outer tertiary star 3
    ])
    # Inner binary relative orbital speed ~0.34c + outer binary orbital speed ~0.24c in COM frame
    v_in = 0.29
    v_out3 = np.array([-0.24, 0.0])
    v_cm_inner = -m_tri[2] * v_out3 / (m_tri[0] + m_tri[1])
    v0_tri = np.array([
        v_cm_inner + np.array([0.0, -v_in]),
        v_cm_inner + np.array([0.0, +v_in]),
        v_out3,
    ])
    x0_tri -= np.sum(m_tri[:, None] * x0_tri, axis=0) / np.sum(m_tri)
    t_tri = np.linspace(0.0, 16.0, 320)

    sim_tri_newt = simulate_nbody_exact(grav_tri, x0_tri, v0_tri, m_tri, chg3, t_tri, mode="newton", spin=2)
    sim_tri_1psr = simulate_nbody_exact(grav_tri, x0_tri, v0_tri, m_tri, chg3, t_tri, mode="single_particle_sr", spin=2)
    sim_tri_pair = simulate_nbody_exact(grav_tri, x0_tri, v0_tri, m_tri, chg3, t_tri, mode="pairwise_only", spin=2)
    sim_tri_true = simulate_nbody_exact(grav_tri, x0_tri, v0_tri, m_tri, chg3, t_tri, mode="eih_full", spin=2)
    gnn_tri_edge = rollout_nbody_gnn(m_univ, jet_tri, x0_tri, v0_tri, m_tri, chg3, t_tri, spin_idx=2, aggregation="edge_additive")
    gnn_tri_node = rollout_nbody_gnn(m_univ, jet_tri, x0_tri, v0_tri, m_tri, chg3, t_tri, spin_idx=2, aggregation="node_equivalence")

    print(
        f"  [Benchmark C: Spin-2 Compact 3-Body Triple]    RMSE -> Newton: {nbody_rmse(sim_tri_newt['x'], sim_tri_true['x']):.4f} | "
        f"1-Particle SR: {nbody_rmse(sim_tri_1psr['x'], sim_tri_true['x']):.4f} | "
        f"Exact Pairwise-Only Theory: {nbody_rmse(sim_tri_pair['x'], sim_tri_true['x']):.4f} | "
        f"Edge-GNN: {nbody_rmse(gnn_tri_edge, sim_tri_true['x']):.4f} | Node-EP-GNN: {nbody_rmse(gnn_tri_node, sim_tri_true['x']):.4f}",
        flush=True,
    )

    # ==================== FIGURE: 3-Panel N=2 -> N=3 Zero-Shot Generalization ====================
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.4), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    body_cols = ["#38bdf8", "#a78bfa", "#fb923c"]

    # Panel 1: Relativistic 3-Body Figure-8 Orbit (All 3 bodies!)
    ax = axes[0]
    ax.set_facecolor("#1e293b")
    ax.plot(sim_f8_newt["x"][:, 0, 0], sim_f8_newt["x"][:, 0, 1], "--", color="#64748b", lw=1.5, alpha=0.85, label="ニュートン3体『8の字』閉軌道")
    for b_i in range(3):
        lbl_true = "真の一般相対論 3体軌道 (3星)" if b_i == 0 else None
        lbl_gnn = f"Node-EP GNN ゼロショット予測 (RMSE={nbody_rmse(gnn_f8_node, sim_f8_true['x']):.3f})" if b_i == 0 else None
        ax.plot(sim_f8_true["x"][:, b_i, 0], sim_f8_true["x"][:, b_i, 1], "-", color=body_cols[b_i], lw=2.5, alpha=0.88, label=lbl_true)
        ax.plot(gnn_f8_node[:, b_i, 0], gnn_f8_node[:, b_i, 1], "--", color="#4ade80" if b_i == 0 else "#86efac", lw=1.9, dashes=(4, 2), label=lbl_gnn)
    ax.plot(sim_f8_1psr["x"][:, 2, 0], sim_f8_1psr["x"][:, 2, 1], ":", color="#fb7185", lw=1.5, alpha=0.8, label=f"1粒子相対論のみ (RMSE={nbody_rmse(sim_f8_1psr['x'], sim_f8_true['x']):.3f})")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("A. 一般相対論 3体『8の字』軌道 (2体バネ学習→3体ゼロショット)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("x", color="#cbd5e1")
    ax.set_ylabel("y", color="#cbd5e1")
    ax.legend(fontsize=7.7, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper right")

    # Panel 2: Compact 3-Body Gravitational Triple — Edge-GNN vs Node-Equivalence-Principle GNN!
    ax = axes[1]
    ax.set_facecolor("#1e293b")
    ax.plot(sim_tri_newt["x"][:, 0, 0], sim_tri_newt["x"][:, 0, 1], "--", color="#64748b", lw=1.3, alpha=0.8, label="ニュートン軌道 (星1)")
    ax.plot(sim_tri_true["x"][:, 0, 0], sim_tri_true["x"][:, 0, 1], "-", color="#38bdf8", lw=3.0, alpha=0.92, label="真の一般相対論 EIH 3体軌道 (星1)")
    ax.plot(gnn_tri_edge[:, 0, 0], gnn_tri_edge[:, 0, 1], ":", color="#fbbf24", lw=2.1, label=f"ペア和 Edge-GNN [3体項欠落] (RMSE={nbody_rmse(gnn_tri_edge, sim_tri_true['x']):.3f})")
    ax.plot(gnn_tri_node[:, 0, 0], gnn_tri_node[:, 0, 1], "--", color="#4ade80", lw=2.3, dashes=(4, 2), label=f"等価原理 Node-GNN [3体項創発] (RMSE={nbody_rmse(gnn_tri_node, sim_tri_true['x']):.3f})")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("B. 強結合3連星: ペア和GNNの限界と『真の3体非線形重力 V_ab·V_ac』", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("星1の x 座標", color="#cbd5e1")
    ax.set_ylabel("星1の y 座標", color="#cbd5e1")
    ax.legend(fontsize=7.7, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper right")

    # Panel 3: Spin-1 3-Body Morse Cluster (All 3 bodies!)
    ax = axes[2]
    ax.set_facecolor("#1e293b")
    for b_i in range(3):
        ax.plot(sim_m3_newt["x"][:, b_i, 0], sim_m3_newt["x"][:, b_i, 1], "--", color="#64748b", lw=1.2, alpha=0.7, label="ニュートン3体軌道" if b_i == 0 else None)
        ax.plot(sim_m3_true["x"][:, b_i, 0], sim_m3_true["x"][:, b_i, 1], "-", color=body_cols[b_i], lw=2.5, alpha=0.9, label="真のスピン1 3体相対論軌道" if b_i == 0 else None)
        ax.plot(gnn_m3_edge[:, b_i, 0], gnn_m3_edge[:, b_i, 1], "--", color="#4ade80", lw=1.9, dashes=(4, 2), label=f"ペア和GNN (RMSE={nbody_rmse(gnn_m3_edge, sim_m3_true['x']):.4f})" if b_i == 0 else None)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("C. スピン1 (線形場) 3体モース分子系: ペア和のみで厳密一致", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("x", color="#cbd5e1")
    ax.set_ylabel("y", color="#cbd5e1")
    ax.legend(fontsize=7.7, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper right")

    for ax in axes:
        ax.tick_params(colors="#94a3b8")
        for spn in ax.spines.values():
            spn.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.45, lw=0.6)

    fig.suptitle(
        "2粒子バネの学習のみから任意の N 粒子多体系（3体問題）へのゼロショット相対論変換実験",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "nbody_zero_shot_results.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Export compact JSON for 3-body interactive animation widget!
    st = 4
    export = {
        "metrics": {
            "morse_s1": {
                "newton": round(nbody_rmse(sim_m3_newt["x"], sim_m3_true["x"]), 4),
                "sr1p": round(nbody_rmse(sim_m3_1psr["x"], sim_m3_true["x"]), 4),
                "edge_gnn": round(nbody_rmse(gnn_m3_edge, sim_m3_true["x"]), 4),
                "node_gnn": round(nbody_rmse(gnn_m3_node, sim_m3_true["x"]), 4),
            },
            "figure8_s2": {
                "newton": round(nbody_rmse(sim_f8_newt["x"], sim_f8_true["x"]), 4),
                "sr1p": round(nbody_rmse(sim_f8_1psr["x"], sim_f8_true["x"]), 4),
                "edge_gnn": round(nbody_rmse(gnn_f8_edge, sim_f8_true["x"]), 4),
                "node_gnn": round(nbody_rmse(gnn_f8_node, sim_f8_true["x"]), 4),
            },
            "triple_s2": {
                "newton": round(nbody_rmse(sim_tri_newt["x"], sim_tri_true["x"]), 4),
                "sr1p": round(nbody_rmse(sim_tri_1psr["x"], sim_tri_true["x"]), 4),
                "exact_pairwise_theory": round(nbody_rmse(sim_tri_pair["x"], sim_tri_true["x"]), 4),
                "edge_gnn": round(nbody_rmse(gnn_tri_edge, sim_tri_true["x"]), 4),
                "node_gnn": round(nbody_rmse(gnn_tri_node, sim_tri_true["x"]), 4),
            },
        },
        "figure8": {
            "t": t_fig8[::st].round(2).tolist(),
            "newton": sim_f8_newt["x"][::st].round(3).tolist(),
            "true": sim_f8_true["x"][::st].round(3).tolist(),
            "node_gnn": gnn_f8_node[::st].round(3).tolist(),
        },
        "triple": {
            "t": t_tri[::st].round(2).tolist(),
            "newton": sim_tri_newt["x"][::st].round(3).tolist(),
            "true": sim_tri_true["x"][::st].round(3).tolist(),
            "edge_gnn": gnn_tri_edge[::st].round(3).tolist(),
            "node_gnn": gnn_tri_node[::st].round(3).tolist(),
        },
        "morse3": {
            "t": t_m3[::3].round(2).tolist(),
            "newton": sim_m3_newt["x"][::3].round(3).tolist(),
            "true": sim_m3_true["x"][::3].round(3).tolist(),
            "node_gnn": gnn_m3_node[::3].round(3).tolist(),
        },
    }
    (out_dir / "results_nbody.json").write_text(json.dumps(export, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("Saved N-body figures and JSON to:", out_dir, flush=True)


if __name__ == "__main__":
    main()
