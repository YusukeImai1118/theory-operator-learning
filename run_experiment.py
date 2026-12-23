"""
Main Experiment Runner:
Can a Neural Network universally construct Special Relativity from Newtonian Mechanics
by learning solely from individual trajectories of a SINGLE force field (2D Harmonic Oscillator)?

Compares:
  1. DirectTrajectoryNN (Sequence-to-sequence trajectory transformer)
  2. UnconstrainedODENN (Black-box vector field Neural ODE without action principle)
  3. LagrangianConverterNN (Universal Lagrangian Relativity Converter via Euler-Lagrange Hessian)

Evaluates:
  - Test 0 (In-Distribution): Unseen 2D Harmonic Oscillator trajectories
  - Test 1 (Zero-Shot Force Field 1): Attractive Coulomb/Kepler 1/r (Sommerfeld rosette precession)
  - Test 2 (Zero-Shot Force Field 2): Asymmetric Two-Center non-central potential
  - Test 3 (Zero-Shot Force Field 3): Unbound Rutherford hyperbolic scattering
  - Discovered Physics Inspection: Learned K_theta(v), G_theta(v), longitudinal mass gamma^3, transverse mass gamma
  - Level-2 Multi-Body Wall Test: 2-Body binary with retarded Darwin interaction vs instantaneous single-particle lift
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

from physics import (
    make_harmonic_potential,
    make_coulomb_potential,
    make_two_center_potential,
    make_rutherford_potential,
    simulate_orbit,
    simulate_two_body_darwin_vs_instantaneous,
)
from models import (
    DirectTrajectoryNN,
    UnconstrainedODENN,
    LagrangianConverterNN,
    rk2_step,
    rk4_step,
    rollout_ode,
)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_torch_system_fns(system_name: str):
    """Exact Newtonian force F(x) = -grad V(x) and scalar V(x) in PyTorch for ODE integration."""
    if system_name == "harmonic":
        k = 1.0
        def V_fn(x: torch.Tensor) -> torch.Tensor:
            return 0.5 * k * torch.sum(x ** 2, dim=-1)
        def F_fn(x: torch.Tensor) -> torch.Tensor:
            return -k * x
        return F_fn, V_fn

    elif system_name == "coulomb_kepler":
        alpha = 0.42
        eps = 1e-6
        def V_fn(x: torch.Tensor) -> torch.Tensor:
            r = torch.sqrt(torch.sum(x ** 2, dim=-1) + eps ** 2)
            return -alpha / r
        def F_fn(x: torch.Tensor) -> torch.Tensor:
            r2 = torch.sum(x ** 2, dim=-1, keepdim=True) + eps ** 2
            return -alpha * x / (r2 ** 1.5)
        return F_fn, V_fn

    elif system_name == "two_center":
        alpha1, alpha2, d, beta, eps = 0.30, 0.22, 0.60, 0.15, 0.25
        def V_fn(x: torch.Tensor) -> torch.Tensor:
            c1 = torch.tensor([-d, 0.0], dtype=x.dtype, device=x.device)
            c2 = torch.tensor([d, 0.15], dtype=x.dtype, device=x.device)
            r1 = torch.sqrt(torch.sum((x - c1) ** 2, dim=-1) + eps ** 2)
            r2 = torch.sqrt(torch.sum((x - c2) ** 2, dim=-1) + eps ** 2)
            r4 = torch.sum(x ** 2, dim=-1) ** 2
            return -alpha1 / r1 - alpha2 / r2 + 0.25 * beta * r4
        def F_fn(x: torch.Tensor) -> torch.Tensor:
            c1 = torch.tensor([-d, 0.0], dtype=x.dtype, device=x.device)
            c2 = torch.tensor([d, 0.15], dtype=x.dtype, device=x.device)
            d1 = x - c1
            d2 = x - c2
            r1_3 = (torch.sum(d1 ** 2, dim=-1, keepdim=True) + eps ** 2) ** 1.5
            r2_3 = (torch.sum(d2 ** 2, dim=-1, keepdim=True) + eps ** 2) ** 1.5
            r2 = torch.sum(x ** 2, dim=-1, keepdim=True)
            return -alpha1 * d1 / r1_3 - alpha2 * d2 / r2_3 - beta * r2 * x
        return F_fn, V_fn

    elif system_name == "rutherford":
        alpha = 0.35
        eps = 1e-6
        def V_fn(x: torch.Tensor) -> torch.Tensor:
            r = torch.sqrt(torch.sum(x ** 2, dim=-1) + eps ** 2)
            return alpha / r
        def F_fn(x: torch.Tensor) -> torch.Tensor:
            r2 = torch.sum(x ** 2, dim=-1, keepdim=True) + eps ** 2
            return alpha * x / (r2 ** 1.5)
        return F_fn, V_fn

    else:
        raise ValueError(f"Unknown system {system_name}")


def generate_harmonic_dataset(n_trajs: int = 72, n_steps: int = 150, t_max: float = 6.0, seed: int = 42):
    """
    Generate paired (Newtonian, Special Relativistic) trajectories ONLY for the 2D Harmonic Oscillator.
    Covers speeds from ~0.12c up to ~0.92c across diverse angles, eccentricities, and energies.
    """
    rng = np.random.default_rng(seed)
    ho_sys = make_harmonic_potential(k=1.0)
    t_eval = np.linspace(0.0, t_max, n_steps)
    dt = float(t_eval[1] - t_eval[0])

    newton_trajs = []
    sr_trajs = []

    for i in range(n_trajs):
        theta_pos = rng.uniform(0, 2 * np.pi)
        r0 = rng.uniform(0.25, 1.55)
        x0 = r0 * np.array([np.cos(theta_pos), np.sin(theta_pos)])

        # Diverse speed magnitudes and angles relative to position (from radial to circular)
        speed0 = rng.uniform(0.12, 0.86)
        angle_offset = rng.uniform(0, 2 * np.pi)
        v0 = speed0 * np.array([np.cos(theta_pos + angle_offset), np.sin(theta_pos + angle_offset)])

        sim_N = simulate_orbit(ho_sys, x0, v0, t_eval, relativistic=False)
        sim_SR = simulate_orbit(ho_sys, x0, v0, t_eval, relativistic=True)

        newton_trajs.append(sim_N)
        sr_trajs.append(sim_SR)

    return t_eval, dt, newton_trajs, sr_trajs


def train_direct_trajectory_nn(
    t_eval: np.ndarray,
    newton_trajs: list,
    sr_trajs: list,
    epochs: int = 450,
    lr: float = 2e-3,
) -> DirectTrajectoryNN:
    """Train sequence-to-sequence trajectory converter on Harmonic Oscillator pairs."""
    T = len(t_eval)
    t_norm = (t_eval / t_eval[-1]).reshape(1, T, 1)

    X_list, Y_list = [], []
    for sim_N, sim_SR in zip(newton_trajs, sr_trajs):
        feat = np.concatenate([t_norm[0], sim_N["x"], sim_N["v"]], axis=-1)  # (T, 5)
        X_list.append(feat)
        Y_list.append(sim_SR["x"])

    X = torch.tensor(np.stack(X_list), dtype=torch.float32)  # (N, T, 5)
    Y = torch.tensor(np.stack(Y_list), dtype=torch.float32)  # (N, T, 2)

    model = DirectTrajectoryNN(d_model=64, nhead=4, num_layers=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for ep in range(epochs):
        opt.zero_grad()
        pred = model(X)
        loss = torch.mean((pred - Y) ** 2)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    return model


def train_ode_model(
    model: UnconstrainedODENN | LagrangianConverterNN,
    sr_trajs: list,
    dt: float,
    phase1_steps: int = 350,
    phase2_steps: int = 200,
    batch_size: int = 256,
    lr: float = 3e-3,
    name: str = "Model",
):
    """
    Train ODE-based converter PURELY on observed Harmonic Oscillator trajectory states (x(t_k), v(t_k))
    via differentiable Runge-Kutta trajectory shooting (no ground-truth accelerations given!).
    Phase 1: 1-step RK2 midpoint transition loss (fast global convergence).
    Phase 2: 3-step RK4 multi-step trajectory rollout loss (high-accuracy phase & energy refinement).
    """
    model.train()
    F_ho, V_ho = make_torch_system_fns("harmonic")

    # Build window dataset of length H=4 states (start + 3 future steps)
    H = 4
    win_x, win_v = [], []
    for sim_SR in sr_trajs:
        x_arr = sim_SR["x"]  # (T, 2)
        v_arr = sim_SR["v"]  # (T, 2)
        T = len(x_arr)
        for k in range(T - H + 1):
            win_x.append(x_arr[k : k + H])
            win_v.append(v_arr[k : k + H])

    WX = torch.tensor(np.stack(win_x), dtype=torch.float32)  # (M, H, 2)
    WV = torch.tensor(np.stack(win_v), dtype=torch.float32)  # (M, H, 2)
    M = WX.shape[0]

    total_steps = phase1_steps + phase2_steps
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

    t0 = time.time()
    for step in range(total_steps):
        idx = torch.randint(0, M, (batch_size,))
        bx = WX[idx]  # (B, H, 2)
        bv = WV[idx]  # (B, H, 2)

        opt.zero_grad()
        in_phase1 = step < phase1_steps
        horizon = 1 if in_phase1 else 3
        stepper = rk2_step if in_phase1 else rk4_step
        curr_x = bx[:, 0]
        curr_v = bv[:, 0]
        loss = torch.tensor(0.0, dtype=torch.float32)

        for m in range(1, horizon + 1):
            curr_x, curr_v = stepper(model, curr_x, curr_v, dt, F_ho, V_ho)
            loss = loss + torch.mean(((curr_x - bx[:, m]) / dt) ** 2) + torch.mean((curr_v - bv[:, m]) ** 2)

        loss = loss / horizon
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if (step + 1) in (100, phase1_steps, total_steps):
            print(f"[{name}] step {step+1}/{total_steps} | horizon={horizon} | loss={loss.item():.6e} | elapsed={time.time()-t0:.1f}s", flush=True)

    model.eval()
    return model


def evaluate_direct_nn_on_orbit(model: DirectTrajectoryNN, sim_N: dict, train_T: int = 150) -> np.ndarray:
    """Evaluate DirectTrajectoryNN on an arbitrary Newtonian trajectory."""
    model.eval()
    t = sim_N["t"]
    T = len(t)
    t_norm = (t / t[-1]).reshape(T, 1)
    feat = np.concatenate([t_norm, sim_N["x"], sim_N["v"]], axis=-1)
    with torch.no_grad():
        inp = torch.tensor(feat[None, ...], dtype=torch.float32)
        pred = model(inp)[0].numpy()
    return pred


def evaluate_ode_nn_on_orbit(
    model: UnconstrainedODENN | LagrangianConverterNN,
    system_name: str,
    x0: np.ndarray,
    v0: np.ndarray,
    t_eval: np.ndarray,
    substeps: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Roll out learned ODE / Euler-Lagrange dynamics from initial condition (x0, v0) under ANY force field."""
    model.eval()
    F_fn, V_fn = make_torch_system_fns(system_name)
    dt = float(t_eval[1] - t_eval[0])
    n_steps = len(t_eval) - 1
    x0_t = torch.tensor(x0[None, :], dtype=torch.float32)
    v0_t = torch.tensor(v0[None, :], dtype=torch.float32)
    with torch.no_grad():
        xs, vs = rollout_ode(model, x0_t, v0_t, dt, n_steps, F_fn, V_fn, substeps=substeps)
    return xs[0].detach().numpy(), vs[0].detach().numpy()


def configure_japanese_matplotlib():
    """Set Japanese-capable font on Windows so plots render Japanese labels cleanly."""
    for font_name in ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]:
        try:
            plt.rcParams["font.family"] = font_name
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False


def main():
    set_seed(42)
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_japanese_matplotlib()

    print("1. Generating 2D Harmonic Oscillator training dataset (ONLY force field seen during training)...")
    t_train, dt_train, newton_train, sr_train = generate_harmonic_dataset(n_trajs=72, n_steps=150, t_max=6.0, seed=42)
    all_train_speeds = np.concatenate([ np.linalg.norm(s["v"], axis=-1) for s in sr_train ])
    v_max_train = float(np.max(all_train_speeds))
    print(f"   Generated 72 trajectories | Max relativistic speed in training set: {v_max_train:.3f} c")

    print("\n2. Training 3 Neural Network models exclusively on Harmonic Oscillator trajectories...", flush=True)
    t0 = time.time()
    direct_nn = train_direct_trajectory_nn(t_train, newton_train, sr_train, epochs=200, lr=2.5e-3)
    print(f"[DirectTrajectoryNN] finished in {time.time()-t0:.1f}s", flush=True)

    ode_nn = UnconstrainedODENN(hidden=64)
    train_ode_model(ode_nn, sr_train, dt_train, phase1_steps=350, phase2_steps=200, lr=3e-3, name="UnconstrainedODENN")

    lagrangian_nn = LagrangianConverterNN(hidden=64)
    train_ode_model(lagrangian_nn, sr_train, dt_train, phase1_steps=350, phase2_steps=200, lr=3e-3, name="LagrangianConverterNN")

    print("\n3. Evaluating Zero-Shot Generalization across 4 distinct physical systems...")
    scenarios = [
        {
            "key": "harmonic_test",
            "sys_key": "harmonic",
            "system": make_harmonic_potential(k=1.0),
            "title": "① 学習と同じ力場: 2次元バネ調和振動子 (未知初期条件)",
            "short_title": "① 調和振動子 (同種ポテンシャル)",
            "x0": np.array([1.35, 0.0]),
            "v0": np.array([0.0, 0.68]),
            "t_eval": np.linspace(0.0, 10.0, 250),
        },
        {
            "key": "coulomb_precession",
            "sys_key": "coulomb_kepler",
            "system": make_coulomb_potential(alpha=0.42),
            "title": "② 未知の力場1: 逆2乗則クーロン/ケプラー場 (相対論的歳差運動)",
            "short_title": "② 逆2乗則 1/r (ゼロショット歳差運動)",
            "x0": np.array([1.50, 0.0]),
            "v0": np.array([0.0, 0.38]),
            "t_eval": np.linspace(0.0, 24.0, 480),
        },
        {
            "key": "two_center_chaos",
            "sys_key": "two_center",
            "system": make_two_center_potential(alpha1=0.30, alpha2=0.22, d=0.60, beta=0.15, eps=0.25),
            "title": "③ 未知の力場2: 非対称2中心＋4次ポテンシャル (非中心力)",
            "short_title": "③ 非対称2中心場 (ゼロショット非中心力)",
            "x0": np.array([0.0, 1.15]),
            "v0": np.array([0.58, -0.15]),
            "t_eval": np.linspace(0.0, 11.0, 275),
        },
        {
            "key": "rutherford_scattering",
            "sys_key": "rutherford",
            "system": make_rutherford_potential(alpha=0.35),
            "title": "④ 未知の力場3: ラザフォード反発散乱 (非束縛・高速度散乱)",
            "short_title": "④ ラザフォード散乱 (ゼロショット非束縛系)",
            "x0": np.array([-2.2, 0.55]),
            "v0": np.array([0.78, 0.0]),
            "t_eval": np.linspace(0.0, 6.0, 180),
        },
    ]

    eval_results = {}
    for sc in scenarios:
        sys_obj = sc["system"]
        x0, v0, t_eval = sc["x0"], sc["v0"], sc["t_eval"]
        sim_N = simulate_orbit(sys_obj, x0, v0, t_eval, relativistic=False)
        sim_SR = simulate_orbit(sys_obj, x0, v0, t_eval, relativistic=True)

        pred_direct = evaluate_direct_nn_on_orbit(direct_nn, sim_N)
        pred_ode_x, pred_ode_v = evaluate_ode_nn_on_orbit(ode_nn, sc["sys_key"], x0, v0, t_eval, substeps=2)
        pred_lag_x, pred_lag_v = evaluate_ode_nn_on_orbit(lagrangian_nn, sc["sys_key"], x0, v0, t_eval, substeps=2)

        true_x = sim_SR["x"]
        rmse_newton = float(np.sqrt(np.mean((sim_N["x"] - true_x) ** 2)))
        rmse_direct = float(np.sqrt(np.mean((pred_direct - true_x) ** 2)))
        rmse_ode = float(np.sqrt(np.mean((pred_ode_x - true_x) ** 2)))
        rmse_lag = float(np.sqrt(np.mean((pred_lag_x - true_x) ** 2)))

        # Compute true SR energy drift along ODE & Lagrangian rollouts
        def sr_energy_along(pos, vel):
            v2 = np.clip(np.sum(vel ** 2, axis=-1), 0.0, 0.99999 ** 2)
            g = 1.0 / np.sqrt(1.0 - v2)
            return (g - 1.0) + sys_obj.potential_fn(pos)

        e_true = sim_SR["energy"]
        e_ode = sr_energy_along(pred_ode_x, pred_ode_v)
        e_lag = sr_energy_along(pred_lag_x, pred_lag_v)
        edrift_ode = float(np.max(np.abs(e_ode - e_true[0])))
        edrift_lag = float(np.max(np.abs(e_lag - e_true[0])))

        max_v_sr = float(np.max(np.linalg.norm(sim_SR["v"], axis=-1)))
        max_F_sr = float(np.max(np.linalg.norm(sim_SR["F"], axis=-1)))

        print(
            f"  {sc['short_title']:<32} | max(v)={max_v_sr:.2f}c, max|F|={max_F_sr:.2f} | "
            f"RMSE -> Newton: {rmse_newton:.4f}, DirectNN: {rmse_direct:.4f}, "
            f"BlackBoxODE: {rmse_ode:.4f} (dE={edrift_ode:.4f}), LagrangianNN: {rmse_lag:.4f} (dE={edrift_lag:.5f})"
        )

        # Subsample to ~120 points for compact JSON interactive widget export
        stride = max(1, len(t_eval) // 120)
        eval_results[sc["key"]] = {
            "title": sc["title"],
            "short_title": sc["short_title"],
            "rmse_newton": rmse_newton,
            "rmse_direct": rmse_direct,
            "rmse_ode": rmse_ode,
            "rmse_lagrangian": rmse_lag,
            "edrift_ode": edrift_ode,
            "edrift_lagrangian": edrift_lag,
            "max_v_sr": max_v_sr,
            "max_F_sr": max_F_sr,
            "t": t_eval[::stride].round(4).tolist(),
            "x_newton": sim_N["x"][::stride].round(4).tolist(),
            "x_sr": true_x[::stride].round(4).tolist(),
            "x_direct": pred_direct[::stride].round(4).tolist(),
            "x_ode": pred_ode_x[::stride].round(4).tolist(),
            "x_lagrangian": pred_lag_x[::stride].round(4).tolist(),
            "full": {
                "t": t_eval,
                "x_newton": sim_N["x"],
                "x_sr": true_x,
                "x_direct": pred_direct,
                "x_ode": pred_ode_x,
                "x_lagrangian": pred_lag_x,
            },
        }

    print("\n4. Inspecting whether LagrangianConverterNN rediscovered Einstein's Special Relativity formulas...")
    v_grid = np.linspace(0.0, 0.94, 120)
    v_vec = torch.tensor(np.stack([v_grid, np.zeros_like(v_grid)], axis=-1), dtype=torch.float32)

    with torch.no_grad():
        K_learned = lagrangian_nn.kinetic(v_vec).numpy()
        G_learned = lagrangian_nn.coupling(v_vec).numpy()

    hess_K, _, _, _ = lagrangian_nn.euler_lagrange_terms(v_vec, need_grad_graph=False)
    hess_K_np = hess_K.detach().numpy()
    M_long_learned = hess_K_np[:, 0, 0]   # d^2 K / dv_x^2 along v = (v, 0) -> theoretical gamma^3
    M_trans_learned = hess_K_np[:, 1, 1]  # d^2 K / dv_y^2 along v = (v, 0) -> theoretical gamma

    K_newton = 0.5 * (v_grid ** 2)
    K_sr_true = 1.0 - np.sqrt(1.0 - v_grid ** 2)  # -mc^2 sqrt(1 - v^2/c^2) + mc^2
    gamma_true = 1.0 / np.sqrt(1.0 - v_grid ** 2)
    gamma3_true = gamma_true ** 3

    in_domain = v_grid <= v_max_train
    k_rel_err = float(np.mean(np.abs(K_learned[in_domain] - K_sr_true[in_domain])) / np.mean(K_sr_true[in_domain]))
    g_max_dev = float(np.max(np.abs(G_learned[in_domain] - 1.0)))
    m_long_rel_err = float(np.mean(np.abs(M_long_learned[in_domain] - gamma3_true[in_domain]) / gamma3_true[in_domain]))
    m_trans_rel_err = float(np.mean(np.abs(M_trans_learned[in_domain] - gamma_true[in_domain]) / gamma_true[in_domain]))

    print(f"   Learned K_theta(v) vs (1 - sqrt(1 - v^2)) relative error (v <= {v_max_train:.2f}c): {k_rel_err*100:.2f}%")
    print(f"   Learned G_theta(v) vs 1.000 max deviation: {g_max_dev:.4f}")
    print(f"   Learned Longitudinal Mass M_|| vs gamma^3 mean rel error: {m_long_rel_err*100:.2f}%")
    print(f"   Learned Transverse Mass M_perp vs gamma mean rel error:   {m_trans_rel_err*100:.2f}%")

    print("\n5. Running Level-2 Multi-Body Wall experiment (2-body Darwin retarded interaction vs instantaneous lift)...")
    t_2b = np.linspace(0.0, 14.0, 350)
    inst_2b, ret_2b = simulate_two_body_darwin_vs_instantaneous(
        t_2b,
        x1_0=np.array([0.65, 0.0]),
        v1_0=np.array([0.0, 0.40]),
        x2_0=np.array([-0.65, 0.0]),
        v2_0=np.array([0.0, -0.40]),
        alpha=0.45,
    )
    two_body_rmse_gap = float(np.sqrt(np.mean((inst_2b["x1"] - ret_2b["x1"]) ** 2)))
    print(f"   2-Body Instantaneous Single-Particle Lift vs Retarded Darwin 2-Body RMSE gap: {two_body_rmse_gap:.4f}")

    # ==================== FIGURE 1: 4-Panel Orbit Comparison ====================
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax, sc in zip(axes.flat, scenarios):
        res = eval_results[sc["key"]]
        f = res["full"]
        ax.set_facecolor("#1e293b")
        ax.plot(f["x_newton"][:, 0], f["x_newton"][:, 1], "--", color="#94a3b8", lw=1.4, alpha=0.8, label="ニュートン軌道 (入力系)")
        ax.plot(f["x_sr"][:, 0], f["x_sr"][:, 1], "-", color="#38bdf8", lw=2.8, alpha=0.9, label="真の特殊相対論軌道 (正解)")
        ax.plot(f["x_direct"][:, 0], f["x_direct"][:, 1], ":", color="#fb7185", lw=1.9, alpha=0.9, label=f"軌道直接変換NN (RMSE={res['rmse_direct']:.3f})")
        ax.plot(f["x_ode"][:, 0], f["x_ode"][:, 1], "-.", color="#fbbf24", lw=1.7, alpha=0.9, label=f"構造なしODE-NN (RMSE={res['rmse_ode']:.3f})")
        ax.plot(f["x_lagrangian"][:, 0], f["x_lagrangian"][:, 1], "--", color="#4ade80", lw=2.2, dashes=(4, 2), label=f"ラグランジアン変換NN (RMSE={res['rmse_lagrangian']:.3f})")

        # Mark initial point & force center(s)
        ax.scatter([sc["x0"][0]], [sc["x0"][1]], color="#ffffff", s=45, zorder=6, edgecolors="#0f172a")
        if sc["sys_key"] == "two_center":
            ax.scatter([-0.60, 0.60], [0.0, 0.15], marker="*", color="#f472b6", s=110, zorder=5, label="力場中心 (2中心)")
        else:
            ax.scatter([0.0], [0.0], marker="*", color="#f472b6", s=120, zorder=5, label="力場中心")

        ax.set_title(sc["title"], color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("x", color="#cbd5e1")
        ax.set_ylabel("y", color="#cbd5e1")
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.45, lw=0.6)
        ax.set_aspect("equal", adjustable="datalim")
        leg = ax.legend(loc="upper right", fontsize=8.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    fig.suptitle(
        "単一の力場（バネ調和振動子）の個別軌道のみから学習した『相対論変換装置』のゼロショット汎化実験",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig1_path = out_dir / "comparison_orbits.png"
    fig.savefig(fig1_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    # ==================== FIGURE 2: Rediscovered Relativistic Laws & 2-Body Wall ====================
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=160)
    fig2.patch.set_facecolor("#0f172a")

    # Panel A: Kinetic Lagrangian K(v)
    ax = axes2[0]
    ax.set_facecolor("#1e293b")
    ax.plot(v_grid, K_newton, "--", color="#94a3b8", lw=1.8, label="ニュートン運動項  1/2 m v²")
    ax.plot(v_grid, K_sr_true, "-", color="#38bdf8", lw=3.0, label="アインシュタイン理論値  mc²(1 - √(1 - v²/c²))")
    ax.plot(v_grid, K_learned, "--", color="#4ade80", lw=2.3, dashes=(4, 2), label="NNが軌道から発見した K_θ(v)")
    ax.axvline(v_max_train, color="#f472b6", ls=":", lw=1.5, label=f"学習データの最大速度 ({v_max_train:.2f}c)")
    ax.set_title("A. 運動ラグランジアン項の自律発見", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xlabel("速度 |v| / c", color="#cbd5e1")
    ax.set_ylabel("K(v)", color="#cbd5e1")
    ax.legend(fontsize=8.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel B: Relativistic Mass Anisotropy (gamma^3 vs gamma)
    ax = axes2[1]
    ax.set_facecolor("#1e293b")
    ax.plot(v_grid, np.ones_like(v_grid), "--", color="#94a3b8", lw=1.5, label="ニュートン慣性質量 (= 1)")
    ax.plot(v_grid, gamma3_true, "-", color="#38bdf8", lw=2.8, label="理論 縦質量 γ³ = (1 - v²/c²)⁻³ᐟ²")
    ax.plot(v_grid, M_long_learned, "--", color="#4ade80", lw=2.2, dashes=(4, 2), label="NN発見 ∂²K_θ/∂v_∥² (縦慣性)")
    ax.plot(v_grid, gamma_true, "-", color="#a78bfa", lw=2.5, label="理論 横質量 γ = (1 - v²/c²)⁻¹ᐟ²")
    ax.plot(v_grid, M_trans_learned, ":", color="#fde047", lw=2.2, label="NN発見 ∂²K_θ/∂v_⊥² (横慣性)")
    ax.axvline(v_max_train, color="#f472b6", ls=":", lw=1.5)
    ax.set_ylim(0.5, 14.0)
    ax.set_title("B. 光速壁 (c=1) と縦・横質量の異方性の創発", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xlabel("速度 |v| / c", color="#cbd5e1")
    ax.set_ylabel("有効慣性テンソル固有値", color="#cbd5e1")
    ax.legend(fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel C: Level-2 Wall - 2-Body Instantaneous Lift vs Retarded Darwin Interaction
    ax = axes2[2]
    ax.set_facecolor("#1e293b")
    ax.plot(inst_2b["x1"][:, 0], inst_2b["x1"][:, 1], "--", color="#fbbf24", lw=1.8, label="1粒子変換の単純適用 (同時刻クーロン力)")
    ax.plot(ret_2b["x1"][:, 0], ret_2b["x1"][:, 1], "-", color="#38bdf8", lw=2.4, label="真の多体相対論 (遅延伝播・Darwin相互作用)")
    ax.scatter([0.0], [0.0], marker="+", color="#f472b6", s=90, label="重心")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("C. 多体系の壁: 相互作用の遅延伝播によるズレ", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xlabel("粒子1の x 座標", color="#cbd5e1")
    ax.set_ylabel("粒子1の y 座標", color="#cbd5e1")
    ax.legend(fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    for ax in axes2:
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.45, lw=0.6)

    plt.tight_layout()
    fig2_path = out_dir / "learned_relativity_laws.png"
    fig2.savefig(fig2_path, dpi=160, facecolor=fig2.get_facecolor())
    plt.close(fig2)

    # Export clean JSON summary (without numpy arrays)
    export_data = {
        "v_max_train": round(v_max_train, 4),
        "law_discovery": {
            "k_rel_err_pct": round(k_rel_err * 100, 3),
            "g_max_dev": round(g_max_dev, 4),
            "m_long_rel_err_pct": round(m_long_rel_err * 100, 3),
            "m_trans_rel_err_pct": round(m_trans_rel_err * 100, 3),
            "v_grid": v_grid[::2].round(4).tolist(),
            "K_newton": K_newton[::2].round(4).tolist(),
            "K_sr_true": K_sr_true[::2].round(4).tolist(),
            "K_learned": K_learned[::2].round(4).tolist(),
            "gamma3_true": gamma3_true[::2].round(4).tolist(),
            "M_long_learned": M_long_learned[::2].round(4).tolist(),
            "gamma_true": gamma_true[::2].round(4).tolist(),
            "M_trans_learned": M_trans_learned[::2].round(4).tolist(),
        },
        "two_body_wall": {
            "rmse_gap": round(two_body_rmse_gap, 4),
            "x1_instantaneous": inst_2b["x1"][::3].round(4).tolist(),
            "x1_retarded_darwin": ret_2b["x1"][::3].round(4).tolist(),
        },
        "scenarios": {
            k: {kk: vv for kk, vv in v.items() if kk != "full"}
            for k, v in eval_results.items()
        },
    }
    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps(export_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved figures and results to: {out_dir}")


if __name__ == "__main__":
    main()
