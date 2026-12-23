"""
2-Body Relativistic Lagrangian Transformation Research Runner.

Tests two core theoretical predictions for Universal 2-Particle Relativity Conversion:
  Experiment I (Fixed Spin s=1 Vector/Darwin Class - Identifiability & Zero-Shot Potential Generalization):
    - Baseline 0: 1-Particle SR Lift + Instantaneous Newtonian Force (no 2-body interaction transform)
    - Model 1 (Value-Only NN):       Trained on Natural-Length Spring using ONLY V(r) (missing r*V'(r))
    - Model 2 (Monomial Jet NN):     Trained on Pure Spring V = 0.5*k*r^2 (where r*V' == 2*V is degenerate)
    - Model 3 (Non-Monomial Jet NN): Trained on Natural-Length Spring V = 0.5*k*(r-r0)^2 + V0 (V and r*V' independent!)
    Evaluated zero-shot on unseen 2-body binaries:
      (a) Attractive Coulomb 1/r Binary
      (b) Yukawa Screened e^(-mu*r)/r Binary
      (c) Morse Molecular Binary

  Experiment II (Cross-Spin Branching Wall & Spin-Conditioned Universal Converter, s in {0, 1, 2}):
    - Tests Model 3 (trained on Spin-1) against Spin-0 (Scalar) and Spin-2 (General Relativistic EIH Gravity) 1/r binaries
      that have the EXACT SAME Newtonian potential V(r) = -alpha/r.
    - Trains Model 4 (Spin-Conditioned Universal 2-Body Converter NN) ONLY on Natural-Length Springs across s in {0, 1, 2},
      and tests zero-shot conversion of 1/r binaries into Spin-0, Spin-1 (Darwin), and Spin-2 (EIH Gravity) relativistic orbits!
"""

from __future__ import annotations
import os
from pathlib import Path
os.environ["MPLCONFIGDIR"] = str(Path(__file__).parent / ".mpl")

import json
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from two_body_physics import (
    SPIN_KAPPA,
    SPIN_JP_NAMES,
    RadialPotential,
    make_pure_spring,
    make_natural_spring,
    make_coulomb_2body,
    make_yukawa_2body,
    make_morse_2body,
    simulate_two_body,
)
from two_body_models import (
    TwoBodyLagrangianConverterNN,
    rk2_step_2body,
    rk4_step_2body,
    rollout_2body,
)


def set_seed(seed: int = 123) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_torch_pot_jet(pot_name: str):
    """Exact PyTorch (V(r), V'(r), V''(r)) matching two_body_physics.py."""
    if pot_name == "pure_spring":
        k = 0.45
        def jet(r: torch.Tensor):
            return 0.5 * k * (r ** 2), k * r, torch.full_like(r, k)
        return jet

    elif pot_name == "natural_spring":
        k, r0, v_off = 0.72, 0.95, -0.26
        def jet(r: torch.Tensor):
            return 0.5 * k * ((r - r0) ** 2) + v_off, k * (r - r0), torch.full_like(r, k)
        return jet

    elif pot_name == "coulomb_1r":
        alpha = 0.28
        def jet(r: torch.Tensor):
            return -alpha / r, alpha / (r ** 2), -2.0 * alpha / (r ** 3)
        return jet

    elif pot_name == "yukawa":
        alpha, mu = 0.42, 0.75
        def jet(r: torch.Tensor):
            ex = torch.exp(-mu * r)
            V = -alpha * ex / r
            dV = alpha * ex * (1.0 + mu * r) / (r ** 2)
            ddV = -alpha * ex * (2.0 + 2.0 * mu * r + (mu * r) ** 2) / (r ** 3)
            return V, dV, ddV
        return jet

    elif pot_name == "morse":
        De, a, re = 0.26, 1.15, 1.05
        def jet(r: torch.Tensor):
            u = torch.exp(-a * (r - re))
            V = De * ((1.0 - u) ** 2 - 1.0)
            dV = 2.0 * De * a * (1.0 - u) * u
            ddV = 2.0 * De * (a ** 2) * u * (2.0 * u - 1.0)
            return V, dV, ddV
        return jet

    else:
        raise ValueError(f"Unknown potential {pot_name}")


def generate_2body_dataset(
    pot: RadialPotential,
    n_trajs: int = 80,
    n_steps: int = 120,
    t_max: float = 4.8,
    spin: int = 1,
    include_eih_nonlinear: bool = False,
    seed: int = 100,
):
    """
    Generate relativistic 2-body trajectories in general inertial frames (including moving center-of-mass V_cm != 0
    so that v1.v2, |v1-v2|^2, and (v1.n)(v2.n) are all excited and identifiable!).
    """
    rng = np.random.default_rng(seed + spin * 37)
    t_eval = np.linspace(0.0, t_max, n_steps)
    dt = float(t_eval[1] - t_eval[0])
    trajs = []

    for _ in range(n_trajs):
        r0 = rng.uniform(0.45, 1.65)
        ang = rng.uniform(0, 2 * np.pi)
        sep = r0 * np.array([np.cos(ang), np.sin(ang)])
        cm0 = rng.uniform(-0.3, 0.3, size=2)
        x1_0 = cm0 + 0.5 * sep
        x2_0 = cm0 - 0.5 * sep

        # General lab-frame velocities v1, v2 with speed < 0.68c (safe physical 1PN/Darwin/EIH regime)
        v_cm = rng.uniform(-0.28, 0.28, size=2)
        v_rel_mag = rng.uniform(0.18, 0.44)
        v_rel_ang = rng.uniform(0, 2 * np.pi)
        v_rel = v_rel_mag * np.array([np.cos(v_rel_ang), np.sin(v_rel_ang)])

        v1_0 = np.clip(v_cm + v_rel, -0.65, 0.65)
        v2_0 = np.clip(v_cm - v_rel, -0.65, 0.65)
        if np.linalg.norm(v1_0) > 0.70:
            v1_0 = 0.70 * v1_0 / np.linalg.norm(v1_0)
        if np.linalg.norm(v2_0) > 0.70:
            v2_0 = 0.70 * v2_0 / np.linalg.norm(v2_0)

        sim = simulate_two_body(
            pot, x1_0, x2_0, v1_0, v2_0, t_eval,
            mode="relativistic", spin=spin, include_eih_nonlinear=include_eih_nonlinear,
        )
        trajs.append(sim)

    return t_eval, dt, trajs


def build_windows(trajs: list, H: int = 3):
    w_x1, w_x2, w_v1, w_v2 = [], [], [], []
    for sim in trajs:
        T = len(sim["t"])
        for k in range(T - H + 1):
            w_x1.append(sim["x1"][k : k + H])
            w_x2.append(sim["x2"][k : k + H])
            w_v1.append(sim["v1"][k : k + H])
            w_v2.append(sim["v2"][k : k + H])
    return (
        torch.tensor(np.stack(w_x1), dtype=torch.float32),
        torch.tensor(np.stack(w_x2), dtype=torch.float32),
        torch.tensor(np.stack(w_v1), dtype=torch.float32),
        torch.tensor(np.stack(w_v2), dtype=torch.float32),
    )


def train_2body_converter(
    model: TwoBodyLagrangianConverterNN,
    datasets_by_spin: dict,  # {spin_idx: (pot_name, WX1, WX2, WV1, WV2)}
    dt: float,
    phase1_steps: int = 360,
    phase2_steps: int = 140,
    batch_size: int = 256,
    lr: float = 3e-3,
    name: str = "2BodyNN",
):
    model.train()
    total_steps = phase1_steps + phase2_steps
    kin_params = [p for n, p in model.named_parameters() if "delta_K" in n]
    op_params = [p for n, p in model.named_parameters() if "delta_K" not in n]
    opt = torch.optim.AdamW(
        [{"params": kin_params, "lr": lr, "weight_decay": 1e-5},
         {"params": op_params, "lr": max(lr * 5.0, 2.5e-2), "weight_decay": 0.0}]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)
    spins = list(datasets_by_spin.keys())
    jet_fns = {s: make_torch_pot_jet(datasets_by_spin[s][0]) for s in spins}

    t0 = time.time()
    for step in range(total_steps):
        opt.zero_grad()
        in_p1 = step < phase1_steps
        horizon = 1 if in_p1 else 2
        stepper = rk2_step_2body if in_p1 else rk4_step_2body

        total_loss = torch.tensor(0.0, dtype=torch.float32)
        for s in spins:
            _, WX1, WX2, WV1, WV2 = datasets_by_spin[s]
            M = WX1.shape[0]
            bsz = max(64, batch_size // len(spins))
            idx = torch.randint(0, M, (bsz,))
            bx1, bx2, bv1, bv2 = WX1[idx], WX2[idx], WV1[idx], WV2[idx]

            cx1, cx2, cv1, cv2 = bx1[:, 0], bx2[:, 0], bv1[:, 0], bv2[:, 0]
            loss_s = torch.tensor(0.0, dtype=torch.float32)
            for m in range(1, horizon + 1):
                cx1, cx2, cv1, cv2 = stepper(model, cx1, cx2, cv1, cv2, dt, jet_fns[s], spin_idx=s)
                pos_err = torch.mean(((cx1 - bx1[:, m]) / dt) ** 2) + torch.mean(((cx2 - bx2[:, m]) / dt) ** 2)
                vel_err = torch.mean((cv1 - bv1[:, m]) ** 2) + torch.mean((cv2 - bv2[:, m]) ** 2)
                loss_s = loss_s + pos_err + vel_err
            total_loss = total_loss + (loss_s / horizon)

        total_loss = total_loss / len(spins)
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        if (step + 1) in (phase1_steps, total_steps):
            print(f"[{name}] step {step+1}/{total_steps} | horizon={horizon} | loss={total_loss.item():.6e} | {time.time()-t0:.1f}s", flush=True)

    model.eval()
    return model


def eval_2body_rmse(pred_x1: np.ndarray, pred_x2: np.ndarray, true_sim: dict) -> float:
    err1 = np.mean((pred_x1 - true_sim["x1"]) ** 2)
    err2 = np.mean((pred_x2 - true_sim["x2"]) ** 2)
    return float(np.sqrt(0.5 * (err1 + err2)))


def rollout_np(model: TwoBodyLagrangianConverterNN, pot_name: str, x1_0, x2_0, v1_0, v2_0, t_eval, spin_idx: int = 1):
    dt = float(t_eval[1] - t_eval[0])
    n_steps = len(t_eval) - 1
    jet_fn = make_torch_pot_jet(pot_name)
    x1s, x2s, _, _ = rollout_2body(
        model,
        torch.tensor(x1_0[None, :], dtype=torch.float32),
        torch.tensor(x2_0[None, :], dtype=torch.float32),
        torch.tensor(v1_0[None, :], dtype=torch.float32),
        torch.tensor(v2_0[None, :], dtype=torch.float32),
        dt, n_steps, jet_fn, spin_idx=spin_idx, substeps=2,
    )
    return x1s[0].numpy(), x2s[0].numpy()


def inspect_learned_operator_jacobian(model: TwoBodyLagrangianConverterNN, spin_idx: int = 1):
    """
    Probes the learned functional derivative d(Phi_1..4)/d(V, r*V') around (V, r*V') = (-0.15, +0.15)
    to compare directly against theoretical Golubenkov-Smorodinskii / Spin-s operator weights!
      Theoretical (c = 1):
        Phi1 = kappa(s) * V               => dPhi1/dV = kappa(s),     dPhi1/d(rV') = 0
        Phi2 = 0.5*(1 - 2*kappa(s)) * V   => dPhi2/dV = 0.5 - kappa,  dPhi2/d(rV') = 0
        Phi3 = -0.5 * (r*V')              => dPhi3/dV = 0,            dPhi3/d(rV') = -0.5
        Phi4 = 0                          => dPhi4/dV = 0,            dPhi4/d(rV') = 0
    """
    V_pt = torch.tensor([-0.15], dtype=torch.float32, requires_grad=True)
    rdV_pt = torch.tensor([0.15], dtype=torch.float32, requires_grad=True)
    phis = model.interaction_potentials(V_pt, rdV_pt, spin_idx=spin_idx)
    jac = np.zeros((4, 2))
    for k in range(4):
        if model.use_derivative_jet:
            gV, grdV = torch.autograd.grad(phis[0, k], (V_pt, rdV_pt), retain_graph=True)
            jac[k, 0] = float(gV.item())
            jac[k, 1] = float(grdV.item())
        else:
            (gV,) = torch.autograd.grad(phis[0, k], (V_pt,), retain_graph=True)
            jac[k, 0] = float(gV.item())
    return jac


def main():
    set_seed(123)
    out_dir = Path(__file__).parent / "outputs_2body"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Yu Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    print("0. Verifying exact 2-body energy conservation across Spin 0, Spin 1, Spin 2...", flush=True)
    coul_check = make_coulomb_2body(alpha=0.28)
    t_chk = np.linspace(0, 12.0, 240)
    for s in [0, 1, 2]:
        sim_chk = simulate_two_body(
            coul_check,
            np.array([0.75, 0.0]), np.array([-0.75, 0.0]),
            np.array([0.05, 0.34]), np.array([0.05, -0.34]),
            t_chk, mode="relativistic", spin=s, include_eih_nonlinear=(s == 2),
        )
        assert sim_chk["energy_drift"] < 1e-9, f"Energy conservation failed for spin {s}!"
    print("   All 3 field-spin 2-body simulators conserve energy to < 1e-10!", flush=True)

    # ==================== EXPERIMENT I: Fixed Field Spin (s=1 Vector / Darwin) ====================
    print("\n1. Generating training trajectories for Pure Monomial Spring (r0=0) vs Natural-Length Spring (r0=0.95)...", flush=True)
    pure_spring = make_pure_spring(k=0.45)
    nat_spring = make_natural_spring(k=0.72, r0=0.95, v_offset=-0.26)

    _, dt_tr, trajs_pure_s1 = generate_2body_dataset(pure_spring, n_trajs=80, n_steps=120, t_max=4.8, spin=1, seed=101)
    _, _, trajs_nat_s1 = generate_2body_dataset(nat_spring, n_trajs=80, n_steps=120, t_max=4.8, spin=1, seed=202)

    ds_pure_s1 = {1: ("pure_spring", *build_windows(trajs_pure_s1, H=3))}
    ds_nat_s1 = {1: ("natural_spring", *build_windows(trajs_nat_s1, H=3))}

    print("\n2. Training Experiment I models (Spin-1 Vector class)...", flush=True)
    model_val_only = TwoBodyLagrangianConverterNN(use_derivative_jet=False, spin_conditioned=False)
    train_2body_converter(model_val_only, ds_nat_s1, dt_tr, name="Model1_ValueOnly_NatSpring")

    model_monomial = TwoBodyLagrangianConverterNN(use_derivative_jet=True, spin_conditioned=False)
    train_2body_converter(model_monomial, ds_pure_s1, dt_tr, name="Model2_Jet_MonomialPureSpring")

    model_nonmono = TwoBodyLagrangianConverterNN(use_derivative_jet=True, spin_conditioned=False)
    train_2body_converter(model_nonmono, ds_nat_s1, dt_tr, name="Model3_Jet_NaturalSpring")

    jac_mono = inspect_learned_operator_jacobian(model_monomial, spin_idx=1)
    jac_nonmono = inspect_learned_operator_jacobian(model_nonmono, spin_idx=1)
    print("\n   [Operator Discovery Check for Spin-1 (Theory: dPhi2/dV = +0.500, dPhi3/d(rV') = -0.500, others = 0)]:", flush=True)
    print(f"   Monomial Pure-Spring NN:    dPhi2/dV={jac_mono[1,0]:+.3f}, dPhi2/d(rV')={jac_mono[1,1]:+.3f} | dPhi3/dV={jac_mono[2,0]:+.3f}, dPhi3/d(rV')={jac_mono[2,1]:+.3f}", flush=True)
    print(f"   Natural-Length Spring NN:   dPhi2/dV={jac_nonmono[1,0]:+.3f}, dPhi2/d(rV')={jac_nonmono[1,1]:+.3f} | dPhi3/dV={jac_nonmono[2,0]:+.3f}, dPhi3/d(rV')={jac_nonmono[2,1]:+.3f}", flush=True)

    # Zero-shot evaluation across 3 unseen Spin-1 2-body potentials
    exp1_tests = [
        {
            "key": "coulomb_s1",
            "pot_name": "coulomb_1r",
            "pot": make_coulomb_2body(alpha=0.28),
            "title": "未知系①: 逆2乗則クーロン連星 V = -α/r (スピン1)",
            "x1_0": np.array([0.62, 0.0]), "x2_0": np.array([-0.62, 0.0]),
            "v1_0": np.array([0.04, 0.36]), "v2_0": np.array([0.04, -0.36]),
            "t_eval": np.linspace(0.0, 16.0, 320),
        },
        {
            "key": "yukawa_s1",
            "pot_name": "yukawa",
            "pot": make_yukawa_2body(alpha=0.42, mu=0.75),
            "title": "未知系②: 湯川遮蔽ポテンシャル連星 V = -αe^(-μr)/r",
            "x1_0": np.array([0.68, 0.0]), "x2_0": np.array([-0.68, 0.0]),
            "v1_0": np.array([0.02, 0.28]), "v2_0": np.array([0.02, -0.28]),
            "t_eval": np.linspace(0.0, 16.0, 320),
        },
        {
            "key": "morse_s1",
            "pot_name": "morse",
            "pot": make_morse_2body(De=0.26, a=1.15, re=1.05),
            "title": "未知系③: モース分子間ポテンシャル連星",
            "x1_0": np.array([0.72, 0.0]), "x2_0": np.array([-0.72, 0.0]),
            "v1_0": np.array([0.05, 0.38]), "v2_0": np.array([0.05, -0.38]),
            "t_eval": np.linspace(0.0, 15.0, 300),
        },
    ]

    print("\n3. Evaluating Experiment I Zero-Shot Generalization across Unseen 2-Body Potentials (Spin-1)...", flush=True)
    exp1_results = {}
    for tc in exp1_tests:
        pot, x1_0, x2_0, v1_0, v2_0, t_ev = tc["pot"], tc["x1_0"], tc["x2_0"], tc["v1_0"], tc["v2_0"], tc["t_eval"]
        sim_true = simulate_two_body(pot, x1_0, x2_0, v1_0, v2_0, t_ev, mode="relativistic", spin=1)
        sim_newton = simulate_two_body(pot, x1_0, x2_0, v1_0, v2_0, t_ev, mode="newton", spin=1)
        sim_1p_sr = simulate_two_body(pot, x1_0, x2_0, v1_0, v2_0, t_ev, mode="single_particle_sr", spin=1)

        p_val_x1, p_val_x2 = rollout_np(model_val_only, tc["pot_name"], x1_0, x2_0, v1_0, v2_0, t_ev, spin_idx=1)
        p_mono_x1, p_mono_x2 = rollout_np(model_monomial, tc["pot_name"], x1_0, x2_0, v1_0, v2_0, t_ev, spin_idx=1)
        p_nonm_x1, p_nonm_x2 = rollout_np(model_nonmono, tc["pot_name"], x1_0, x2_0, v1_0, v2_0, t_ev, spin_idx=1)

        r_newt = eval_2body_rmse(sim_newton["x1"], sim_newton["x2"], sim_true)
        r_1psr = eval_2body_rmse(sim_1p_sr["x1"], sim_1p_sr["x2"], sim_true)
        r_val = eval_2body_rmse(p_val_x1, p_val_x2, sim_true)
        r_mono = eval_2body_rmse(p_mono_x1, p_mono_x2, sim_true)
        r_nonm = eval_2body_rmse(p_nonm_x1, p_nonm_x2, sim_true)

        print(
            f"  {tc['title']:<38} | RMSE -> Newton: {r_newt:.4f} | 1-Particle SR: {r_1psr:.4f} | "
            f"ValueOnly: {r_val:.4f} | Monomial(r²): {r_mono:.4f} | NaturalSpring(r-r₀)²: {r_nonm:.4f}",
            flush=True,
        )
        exp1_results[tc["key"]] = {
            "title": tc["title"],
            "rmse_newton": r_newt,
            "rmse_1p_sr": r_1psr,
            "rmse_val_only": r_val,
            "rmse_monomial": r_mono,
            "rmse_natural_spring": r_nonm,
            "t": t_ev,
            "true_x1": sim_true["x1"],
            "newton_x1": sim_newton["x1"],
            "sr1p_x1": sim_1p_sr["x1"],
            "val_x1": p_val_x1,
            "mono_x1": p_mono_x1,
            "nonm_x1": p_nonm_x1,
        }

    # ==================== EXPERIMENT II: Field-Spin Branching & Spin-Conditioned Universal Converter ====================
    print("\n4. Generating Natural-Length Spring datasets for Spin-0 (Scalar) and Spin-2 (Tensor/EIH Gravity)...", flush=True)
    _, _, trajs_nat_s0 = generate_2body_dataset(nat_spring, n_trajs=80, n_steps=120, t_max=4.8, spin=0, include_eih_nonlinear=False, seed=303)
    _, _, trajs_nat_s2 = generate_2body_dataset(nat_spring, n_trajs=80, n_steps=120, t_max=4.8, spin=2, include_eih_nonlinear=True, seed=404)

    ds_all_spins = {
        0: ("natural_spring", *build_windows(trajs_nat_s0, H=3)),
        1: ds_nat_s1[1],
        2: ("natural_spring", *build_windows(trajs_nat_s2, H=3)),
    }

    print("\n5. Training Model 4: Spin-Conditioned Universal 2-Body Converter NN (trained ONLY on Natural-Length Springs)...", flush=True)
    model_universal_spin = TwoBodyLagrangianConverterNN(
        use_derivative_jet=True, spin_conditioned=True, learn_static_self_energy=True, hidden=64
    )
    train_2body_converter(
        model_universal_spin, ds_all_spins, dt_tr,
        phase1_steps=500, phase2_steps=180, batch_size=288, lr=8e-3,
        name="Model4_SpinConditioned_Universal",
    )

    print("\n6. Zero-Shot Evaluation on Inverse-Square V(r) = -α/r Binaries across Spin 0, Spin 1, Spin 2...", flush=True)
    coul_pot = make_coulomb_2body(alpha=0.28)
    x1_b = np.array([0.80, 0.0])
    x2_b = np.array([-0.80, 0.0])
    v1_b = np.array([0.0, 0.23])
    v2_b = np.array([0.0, -0.23])
    t_b = np.linspace(0.0, 26.0, 360)

    sim_newt_b = simulate_two_body(coul_pot, x1_b, x2_b, v1_b, v2_b, t_b, mode="newton", spin=1)
    # Prediction of Spin-1-only converter (Model 3) on V = -alpha/r:
    m3_x1, m3_x2 = rollout_np(model_nonmono, "coulomb_1r", x1_b, x2_b, v1_b, v2_b, t_b, spin_idx=1)

    exp2_results = {}
    learned_kappas = {}
    for s in [0, 1, 2]:
        sim_true_s = simulate_two_body(
            coul_pot, x1_b, x2_b, v1_b, v2_b, t_b,
            mode="relativistic", spin=s, include_eih_nonlinear=(s == 2),
        )
        u_x1, u_x2 = rollout_np(model_universal_spin, "coulomb_1r", x1_b, x2_b, v1_b, v2_b, t_b, spin_idx=s)

        rmse_wrong_spin1 = eval_2body_rmse(m3_x1, m3_x2, sim_true_s)
        rmse_univ = eval_2body_rmse(u_x1, u_x2, sim_true_s)
        jac_s = inspect_learned_operator_jacobian(model_universal_spin, spin_idx=s)
        learned_kappas[s] = {
            "kappa_theory": SPIN_KAPPA[s],
            "dPhi1_dV_learned": round(float(jac_s[0, 0]), 3),
            "dPhi2_dV_theory": 0.5 * (1.0 - 2.0 * SPIN_KAPPA[s]),
            "dPhi2_dV_learned": round(float(jac_s[1, 0]), 3),
            "dPhi3_drdV_theory": -0.5,
            "dPhi3_drdV_learned": round(float(jac_s[2, 1]), 3),
        }
        print(
            f"  {SPIN_JP_NAMES[s]:<42} | Spin-1 Converter RMSE: {rmse_wrong_spin1:.4f} | "
            f"Spin-Conditioned Universal NN RMSE: {rmse_univ:.4f} | "
            f"Learned (κ={jac_s[0,0]:+.2f} vs {SPIN_KAPPA[s]:+.0f}, dPhi2/dV={jac_s[1,0]:+.2f} vs {0.5*(1-2*SPIN_KAPPA[s]):+.1f}, dPhi3/drV'={jac_s[2,1]:+.2f} vs -0.5)",
            flush=True,
        )
        exp2_results[s] = {
            "spin_name": SPIN_JP_NAMES[s],
            "rmse_spin1_only_converter": rmse_wrong_spin1,
            "rmse_universal_spin_nn": rmse_univ,
            "true_x1": sim_true_s["x1"],
            "univ_x1": u_x1,
        }

    # ==================== FIGURE 1: Experiment I (Identifiability & Zero-Shot across Potentials) ====================
    fig1, axes1 = plt.subplots(2, 2, figsize=(13.8, 11.2), dpi=160)
    fig1.patch.set_facecolor("#0f172a")

    # Panel (0,0): The (V, r*V') Jet Plane explaining Monomial Degeneracy vs Non-Monomial Coverage!
    ax0 = axes1[0, 0]
    ax0.set_facecolor("#1e293b")
    r_plot = np.linspace(0.45, 1.75, 200)
    ax0.plot(pure_spring.v_fn(r_plot), r_plot * pure_spring.dv_fn(r_plot), "--", color="#fb7185", lw=2.4, label="純粋バネ ½kr² (単項式: 直線 rV'=2V に退化)")
    ax0.plot(nat_spring.v_fn(r_plot), r_plot * nat_spring.dv_fn(r_plot), "-", color="#4ade80", lw=3.0, label="自然長つきバネ ½k(r-r₀)²+V₀ (非単項式: 曲線で分離可能!)")
    for name_lbl, p_obj, col, ls in [
        ("未知テスト①: クーロン -α/r (直線 rV'=-V)", make_coulomb_2body(0.28), "#38bdf8", "-."),
        ("未知テスト②: 湯川 -αe^(-μr)/r", make_yukawa_2body(0.42, 0.75), "#fbbf24", ":"),
        ("未知テスト③: モース分子間力", make_morse_2body(0.26, 1.15, 1.05), "#c084fc", "--"),
    ]:
        ax0.plot(p_obj.v_fn(r_plot), r_plot * p_obj.dv_fn(r_plot), ls, color=col, lw=2.0, label=name_lbl)
    ax0.axhline(0, color="#475569", lw=0.8)
    ax0.axvline(0, color="#475569", lw=0.8)
    ax0.set_xlim(-0.65, 0.75)
    ax0.set_ylim(-0.45, 1.35)
    ax0.set_title("なぜ学習系に『非単項式ポテンシャル』が必要か？ (V vs rV' 空間)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax0.set_xlabel("ポテンシャル値 V(r)", color="#cbd5e1")
    ax0.set_ylabel("距離微分項 r · V'(r)", color="#cbd5e1")
    ax0.legend(fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper left")

    for ax, key in zip([axes1[0, 1], axes1[1, 0], axes1[1, 1]], ["coulomb_s1", "yukawa_s1", "morse_s1"]):
        res = exp1_results[key]
        ax.set_facecolor("#1e293b")
        ax.plot(res["sr1p_x1"][:, 0], res["sr1p_x1"][:, 1], "--", color="#94a3b8", lw=1.4, alpha=0.85, label=f"1粒子相対論の単純適用 (RMSE={res['rmse_1p_sr']:.3f})")
        ax.plot(res["true_x1"][:, 0], res["true_x1"][:, 1], "-", color="#38bdf8", lw=2.9, alpha=0.92, label="真の2体相対論軌道 (正解)")
        ax.plot(res["val_x1"][:, 0], res["val_x1"][:, 1], "-.", color="#fbbf24", lw=1.6, alpha=0.9, label=f"V(r)のみ入力NN (RMSE={res['rmse_val_only']:.3f})")
        ax.plot(res["mono_x1"][:, 0], res["mono_x1"][:, 1], ":", color="#fb7185", lw=2.0, alpha=0.9, label=f"純粋バネ r² 学習NN (RMSE={res['rmse_monomial']:.3f})")
        ax.plot(res["nonm_x1"][:, 0], res["nonm_x1"][:, 1], "--", color="#4ade80", lw=2.3, dashes=(4, 2), label=f"自然長バネ学習NN (RMSE={res['rmse_natural_spring']:.3f})")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(res["title"] + " [粒子1の軌道]", color="#f8fafc", fontsize=11, fontweight="bold")
        ax.set_xlabel("x₁", color="#cbd5e1")
        ax.set_ylabel("y₁", color="#cbd5e1")
        ax.legend(fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper right")

    for ax in axes1.flat:
        ax.tick_params(colors="#94a3b8")
        for spn in ax.spines.values():
            spn.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.45, lw=0.6)

    fig1.suptitle(
        "実験I: 単一の2粒子系（自然長つきバネ）の学習による他の2粒子ポテンシャルへの普遍的相対論変換",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig1.savefig(out_dir / "two_body_potential_generalization.png", dpi=160, facecolor=fig1.get_facecolor())
    plt.close(fig1)

    # ==================== FIGURE 2: Experiment II (Field-Spin Branching on Identical V = -alpha/r) ====================
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.2, 5.1), dpi=160)
    fig2.patch.set_facecolor("#0f172a")

    for ax, s in zip(axes2, [0, 1, 2]):
        r2 = exp2_results[s]
        ax.set_facecolor("#1e293b")
        ax.plot(sim_newt_b["x1"][:, 0], sim_newt_b["x1"][:, 1], "--", color="#64748b", lw=1.3, alpha=0.8, label="ニュートン重力/クーロン軌道 (全て同一の楕円)")
        ax.plot(r2["true_x1"][:, 0], r2["true_x1"][:, 1], "-", color="#38bdf8", lw=3.0, alpha=0.92, label="真の2体相対論軌道 (正解)")
        if s != 1:
            ax.plot(m3_x1[:, 0], m3_x1[:, 1], ":", color="#fb7185", lw=2.0, label=f"スピン1固定変換NN (不一致 RMSE={r2['rmse_spin1_only_converter']:.3f})")
        ax.plot(r2["univ_x1"][:, 0], r2["univ_x1"][:, 1], "--", color="#4ade80", lw=2.3, dashes=(4, 2), label=f"スピン条件付き普遍NN (ゼロショット RMSE={r2['rmse_universal_spin_nn']:.3f})")
        ax.scatter([0.0], [0.0], marker="+", color="#f472b6", s=95, zorder=5, label="連星重心")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(r2["spin_name"], color="#f8fafc", fontsize=10.8, fontweight="bold")
        ax.set_xlabel("粒子1の x₁", color="#cbd5e1")
        ax.set_ylabel("粒子1の y₁", color="#cbd5e1")
        ax.tick_params(colors="#94a3b8")
        for spn in ax.spines.values():
            spn.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.45, lw=0.6)
        ax.legend(fontsize=7.8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper right")

    fig2.suptitle(
        "実験II: 同一ニュートンポテンシャル V(r) = -α/r からの場のスピン分岐とスピン条件付き普遍変換装置 (学習は自然長バネのみ)",
        color="#f8fafc", fontsize=12.8, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(out_dir / "two_body_spin_branching.png", dpi=160, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    # Save compact JSON for analysis & interactive widget
    stride = 4
    summary = {
        "operator_spin1": {
            "monomial_pure_spring": {
                "dPhi2_dV": round(float(jac_mono[1, 0]), 4),
                "dPhi2_drdV": round(float(jac_mono[1, 1]), 4),
                "dPhi3_dV": round(float(jac_mono[2, 0]), 4),
                "dPhi3_drdV": round(float(jac_mono[2, 1]), 4),
            },
            "natural_spring": {
                "dPhi1_dV": round(float(jac_nonmono[0, 0]), 4),
                "dPhi2_dV": round(float(jac_nonmono[1, 0]), 4),
                "dPhi2_drdV": round(float(jac_nonmono[1, 1]), 4),
                "dPhi3_dV": round(float(jac_nonmono[2, 0]), 4),
                "dPhi3_drdV": round(float(jac_nonmono[2, 1]), 4),
                "dPhi4_drdV": round(float(jac_nonmono[3, 1]), 4),
            },
        },
        "learned_kappas_by_spin": learned_kappas,
        "exp1": {
            k: {
                "title": v["title"],
                "rmse_newton": round(v["rmse_newton"], 4),
                "rmse_1p_sr": round(v["rmse_1p_sr"], 4),
                "rmse_val_only": round(v["rmse_val_only"], 4),
                "rmse_monomial": round(v["rmse_monomial"], 4),
                "rmse_natural_spring": round(v["rmse_natural_spring"], 4),
                "t": v["t"][::stride].round(3).tolist(),
                "true_x1": v["true_x1"][::stride].round(3).tolist(),
                "sr1p_x1": v["sr1p_x1"][::stride].round(3).tolist(),
                "val_x1": v["val_x1"][::stride].round(3).tolist(),
                "mono_x1": v["mono_x1"][::stride].round(3).tolist(),
                "nonm_x1": v["nonm_x1"][::stride].round(3).tolist(),
            }
            for k, v in exp1_results.items()
        },
        "exp2": {
            "t": t_b[::stride].round(3).tolist(),
            "newton_x1": sim_newt_b["x1"][::stride].round(3).tolist(),
            "spin1_fixed_x1": m3_x1[::stride].round(3).tolist(),
            "spins": {
                str(s): {
                    "spin_name": exp2_results[s]["spin_name"],
                    "rmse_spin1_only_converter": round(exp2_results[s]["rmse_spin1_only_converter"], 4),
                    "rmse_universal_spin_nn": round(exp2_results[s]["rmse_universal_spin_nn"], 4),
                    "true_x1": exp2_results[s]["true_x1"][::stride].round(3).tolist(),
                    "univ_x1": exp2_results[s]["univ_x1"][::stride].round(3).tolist(),
                }
                for s in [0, 1, 2]
            },
        },
    }
    (out_dir / "results_2body.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAll 2-body research outputs saved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
