"""
Phase 4 Runner: Non-Perturbative Strong-Field Relativity Conversion
Trains ONLY on smooth, singularity-free Harmonic Spring Bowl trajectories Phi(x) = Phi_0 + 1/2 k |x|^2
(no 1/r, no horizon, no ISCO, no black hole), and evaluates ZERO-SHOT on:
  1. Metric Tensor Rediscovery: A_theta(Phi), B_theta(Phi), curved light-cone speed c_eff(Phi),
     and emergent extrapolation of the Black Hole Event Horizon Phi_H = -2 c^2 (r_Schw = 2 GM/c^2).
  2. Benchmark A (Strong-Field Black Hole Zoom-Whirl Orbit): Multi-loop whirl inside ISCO (R_peri ~ 4.83 M).
  3. Benchmark B (ISCO Breakdown & Catastrophic Event Horizon Plunge): Spiral across R_ISCO = 6 M and
     asymptotic gravitational time-dilation freeze onto the Event Horizon r_iso = 0.5 M (R = 2 M).
  4. Benchmark C (Ultra-Relativistic Photon-Sphere Boomerang Lensing): v_inf ~ 0.84c (>180 deg U-turn).
  5. Benchmark D (Non-Perturbative 2-Body Equal-Mass Binary Black Hole Plunge/Whirl via Buonanno-Damour EOB).
"""
import json
import os
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["MPLCONFIGDIR"] = os.path.join(_ROOT, ".mpl")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from nonperturbative_models import (
    MetricConverterNN,
    UnstructuredNonPerturbativeNN,
    exact_metric_AB_np,
    make_fast_numpy_metric_fn,
    simulate_1pn_1body,
    simulate_2body_1pn_eih_com,
    simulate_2body_eob,
    simulate_exact_gr_1body,
    simulate_learned_metric_1body,
    simulate_newton_1body,
    simulate_unstructured_1body,
)

plt.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_spring_bowl_dataset(n_trajs=96, n_steps=10, seed=42):
    """
    Generates training trajectories EXCLUSIVELY in smooth Harmonic Spring Bowls:
      Phi_bowl(x) = Phi_0 + 0.5 * k * |x|^2
    No 1/r singularity, no event horizon, no ISCO!
    Half start near bowl center (r0 ~ 0.08) moving outward and half at larger r0 moving inward,
    so Phi in [-1.78, -0.02] is uniformly covered!
    """
    rng = np.random.default_rng(seed)
    phi0_list = np.linspace(-1.78, -0.04, n_trajs)
    rng.shuffle(phi0_list)

    x_data, v_data, dt_data, phi0_arr, k_arr = [], [], [], [], []
    max_coord_v = 0.0
    min_phi_visited = 0.0

    for idx, phi0 in enumerate(phi0_list):
        r_scale = rng.uniform(0.35, 0.75)
        dphi_target = min(0.32, 0.80 * abs(phi0))
        k_val = 2.0 * dphi_target / (r_scale * r_scale)
        theta0 = rng.uniform(0.0, 2.0 * np.pi)
        # Alternate starting near bowl bottom vs bowl rim so deep Phi_0 is densely visited!
        r0 = (0.12 * r_scale) if (idx % 2 == 0) else r_scale
        x0 = np.array([r0 * np.cos(theta0), r0 * np.sin(theta0)], dtype=np.float64)

        phi_init = phi0 + 0.5 * k_val * (r0 * r0)
        A_init, B_init, _, _ = exact_metric_AB_np(phi_init)
        c_eff_init = np.sqrt(A_init / B_init)

        # Sample moderate local proper velocity beta_loc in [0.15, 0.70] (coord |v| <= 0.55c)
        beta_loc = rng.uniform(0.15, 0.70)
        v_mag = min(beta_loc * c_eff_init, 0.55)
        vel_angle = theta0 + (rng.uniform(-0.35 * np.pi, 0.35 * np.pi) if (idx % 2 == 0) else rng.uniform(0.55 * np.pi, 1.15 * np.pi))
        v0 = np.array([v_mag * np.cos(vel_angle), v_mag * np.sin(vel_angle)], dtype=np.float64)

        phi_mid = phi0 + 0.4 * dphi_target
        omega_eff = np.sqrt(max(1.0 + 0.5 * phi_mid, 0.04) / ((1.0 - 0.5 * phi_mid) ** 6) * k_val)
        T_seg = 1.05 / omega_eff
        t_eval = np.linspace(0.0, T_seg, n_steps + 1)

        def bowl_fn(x, p0=phi0, kv=k_val):
            return p0 + 0.5 * kv * np.dot(x, x), kv * x

        xs, vs, edrift = simulate_exact_gr_1body(bowl_fn, x0, v0, t_eval)
        assert edrift < 1e-9, f"Bowl integrator drift too large: {edrift}"
        phis_traj = phi0 + 0.5 * k_val * np.sum(xs * xs, axis=-1)
        min_phi_visited = min(min_phi_visited, float(np.min(phis_traj)))
        max_coord_v = max(max_coord_v, float(np.max(np.linalg.norm(vs, axis=-1))))

        x_data.append(xs)
        v_data.append(vs)
        dt_data.append(T_seg / float(n_steps))
        phi0_arr.append(phi0)
        k_arr.append(k_val)

    print(f"[Dataset] Generated {n_trajs} Harmonic Spring Bowl trajectories | Phi visited in [{min_phi_visited:.3f}, -0.01] | max coord |v| = {max_coord_v:.3f}c")
    return (
        torch.tensor(np.array(x_data), dtype=torch.float32),
        torch.tensor(np.array(v_data), dtype=torch.float32),
        torch.tensor(np.array(dt_data)[:, None], dtype=torch.float32),
        torch.tensor(np.array(phi0_arr)[:, None], dtype=torch.float32),
        torch.tensor(np.array(k_arr)[:, None], dtype=torch.float32),
        max_coord_v,
    )


def train_nonperturbative_model(model, x_true, v_true, dt, phi0, k_val, epochs=1100, lr=3e-3, label="Model"):
    t0 = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    n_steps = x_true.shape[1] - 1
    x0 = x_true[:, 0, :]
    v0 = v_true[:, 0, :]

    # Per-trajectory RMS normalization so strongly redshifted deep-potential bowls (|v| ~ 0.015)
    # receive equal gradient weight alongside weak-field bowls (|v| ~ 0.45)!
    dx_scale = torch.sqrt(((x_true - x_true[:, :1, :]) ** 2).mean(dim=(1, 2), keepdim=True) + 1e-8)
    v_scale = torch.sqrt((v_true ** 2).mean(dim=(1, 2), keepdim=True) + 1e-8)

    def phi_fn(x):
        return phi0 + 0.5 * k_val * (x * x).sum(dim=-1, keepdim=True)

    def phi_and_grad_fn(x):
        phi = phi0 + 0.5 * k_val * (x * x).sum(dim=-1, keepdim=True)
        grad_phi = k_val * x
        return phi, grad_phi

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        x_pred, v_pred = model.rollout_rk4(x0, v0, dt, n_steps, phi_fn, phi_and_grad_fn, substeps=1)
        loss_x = (((x_pred[:, 1:, :] - x_true[:, 1:, :]) / dx_scale) ** 2).mean()
        loss_v = (((v_pred[:, 1:, :] - v_true[:, 1:, :]) / v_scale) ** 2).mean()
        loss = loss_x + 0.6 * loss_v
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if ep in (1, 250, 550, 850, epochs):
            print(f"  [{label}] Epoch {ep:4d}/{epochs} | norm_loss = {loss.item():.6e} ({time.time()-t0:.1f}s)")


def black_hole_phi_and_grad(x, M=1.0):
    """Schwarzschild Black Hole Newtonian potential Phi(x) = -M / |x| in isotropic coordinates."""
    r = max(float(np.linalg.norm(x)), 0.5000005 * M)
    phi = -M / r
    grad_phi = (M / (r ** 3)) * x
    return phi, grad_phi


def schw_J_to_iso_v0(r_iso0, J, M=1.0):
    """Exact tangential coordinate speed v0 at r_iso0 for conserved angular momentum J = r_iso0 * p0."""
    phi0 = -M / r_iso0
    A0, B0, _, _ = exact_metric_AB_np(phi0)
    p0 = J / r_iso0
    return float(np.sqrt(A0 / B0) * p0 / np.sqrt(B0 + p0 * p0))


def iso_to_schw_coords(xs, M=1.0):
    """Maps isotropic coordinates x_iso to Schwarzschild areal radius coordinates x_Schw = (R / r_iso) x_iso."""
    r_iso = np.maximum(np.linalg.norm(xs, axis=-1, keepdims=True), 0.5 * M)
    scale = (1.0 + M / (2.0 * r_iso)) ** 2
    return xs * scale


def rmse_valid(pred, target):
    if np.any(np.isnan(pred)):
        return float("inf")
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = os.path.join(_ROOT, "outputs_nonperturbative")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Step 1: Generating Smooth Harmonic Spring Bowl Training Set (ZERO Black Hole Data!) ===")
    x_tr, v_tr, dt_tr, phi0_tr, k_tr, max_v_tr = make_spring_bowl_dataset(n_trajs=96, n_steps=10, seed=42)

    print("\n=== Step 2: Training Non-Perturbative MetricConverterNN vs UnstructuredNonPerturbativeNN ===")
    metric_nn = MetricConverterNN(hidden_dim=48)
    train_nonperturbative_model(metric_nn, x_tr, v_tr, dt_tr, phi0_tr, k_tr, epochs=900, lr=3.5e-3, label="MetricConverterNN")
    torch.save(metric_nn.state_dict(), os.path.join(out_dir, "metric_nn.pt"))

    unstruct_nn = UnstructuredNonPerturbativeNN(hidden_dim=48)
    train_nonperturbative_model(unstruct_nn, x_tr, v_tr, dt_tr, phi0_tr, k_tr, epochs=900, lr=3.5e-3, label="UnstructuredMLP")
    torch.save(unstruct_nn.state_dict(), os.path.join(out_dir, "unstruct_nn.pt"))

    # =========================================================================
    # Step 3: Inspect Emergent Metric Functions A_theta(Phi), B_theta(Phi), Light Cone & Event Horizon!
    # =========================================================================
    print("\n=== Step 3: Inspecting Discovered Spacetime Metric & Extrapolated Event Horizon ===")
    metric_nn.eval()
    phi_grid = np.linspace(-2.25, 0.0, 226)
    with torch.no_grad():
        pt_grid = torch.tensor(phi_grid[:, None], dtype=torch.float32)
        alpha_pred, beta_pred = metric_nn.alpha_beta(pt_grid)
        A_pred, B_pred = metric_nn.metric_AB(pt_grid)
        alpha_np = alpha_pred.numpy()[:, 0]
        A_np = A_pred.numpy()[:, 0]
        B_np = B_pred.numpy()[:, 0]

    # True functions on [-2.0, 0.0]
    phi_phys = np.clip(phi_grid, -2.0, 0.0)
    A_true = ((1.0 + 0.5 * phi_phys) / (1.0 - 0.5 * phi_phys)) ** 2
    B_true = (1.0 - 0.5 * phi_phys) ** 4
    A_true[phi_grid < -2.0] = 0.0

    # 1PN effective metric equivalents: L_1PN ~ 1 - sqrt(A_1PN - B_1PN v^2) -> A_1PN = 1 + 2 Phi + 2 Phi^2, B_1PN = 1 - 2 Phi
    A_1pn = 1.0 + 2.0 * phi_grid + 2.0 * (phi_grid ** 2)
    B_1pn = np.maximum(1.0 - 2.0 * phi_grid, 0.0)

    c_eff_true = np.where(phi_grid >= -2.0, np.sqrt(A_true / B_true), 0.0)
    c_eff_pred = np.sqrt(A_np / B_np)

    # Measure accuracy on training range [-1.76, 0.0] and full horizon range [-2.0, 0.0]
    mask_tr = phi_grid >= -1.76
    mask_bh = phi_grid >= -2.00
    err_A_tr = float(np.mean(np.abs(A_np[mask_tr] - A_true[mask_tr])))
    err_B_rel_tr = float(np.mean(np.abs(B_np[mask_tr] - B_true[mask_tr]) / B_true[mask_tr]) * 100.0)
    err_ceff_bh = float(np.mean(np.abs(c_eff_pred[mask_bh] - c_eff_true[mask_bh])))

    # Find extrapolated Event Horizon root where alpha_theta(Phi_H) = 0 (or minimum of A_theta)
    # Search fine grid in [-2.5, -0.5]
    phi_fine = np.linspace(-2.5, -0.5, 4001)
    with torch.no_grad():
        al_fine, _ = metric_nn.alpha_beta(torch.tensor(phi_fine[:, None], dtype=torch.float32))
        al_fine = al_fine.numpy()[:, 0]
    idx_min = int(np.argmin(np.abs(al_fine)))
    phi_H_learned = float(phi_fine[idx_min])
    r_iso_H_learned = 1.0 / abs(phi_H_learned)
    # Convert r_iso_H_learned to Schwarzschild areal radius using learned spatial metric sqrt(B_theta(Phi_H)) * r_iso_H!
    with torch.no_grad():
        _, B_at_H = metric_nn.metric_AB(torch.tensor([[phi_H_learned]], dtype=torch.float32))
    r_schw_H_learned = float(r_iso_H_learned * np.sqrt(float(B_at_H.item())))

    print(f"  A_theta(Phi) MAE on [-1.76, 0]: {err_A_tr:.5f}")
    print(f"  B_theta(Phi) Mean Relative Error on [-1.76, 0]: {err_B_rel_tr:.3f}% (up to B=12.4!)")
    print(f"  c_eff(Phi) MAE across entire exterior [-2.0, 0]: {err_ceff_bh:.5f}")
    print(f"  Extrapolated Event Horizon Phi_H: learned = {phi_H_learned:.4f} c^2 (Exact Schwarzschild = -2.0000 c^2)")
    print(f"  Extrapolated Event Horizon Radius R_H = r_iso * sqrt(B(Phi_H)): learned = {r_schw_H_learned:.4f} GM/c^2 (Exact = 2.0000 GM/c^2)")

    # =========================================================================
    # Step 4: Zero-Shot Evaluation on 4 Non-Perturbative Black Hole Benchmarks
    # =========================================================================
    print("\n=== Step 4: Zero-Shot Strong-Field Black Hole Benchmarks ===")

    # --- Benchmark A: Strong-Field Zoom-Whirl Orbit (R_0 = 12M, R_peri ~ 4.86M inside ISCO 6M!) ---
    R0_zw = 12.0
    r_iso0_zw = 0.5 * (R0_zw - 1.0 + np.sqrt(R0_zw * (R0_zw - 2.0)))  # 10.9772256
    J_zw = 3.588  # Just +0.29% above exact homoclinic separatrix J_sep = 8/sqrt(5) = 3.57771!
    x0_zw = np.array([r_iso0_zw, 0.0])
    v0_zw = np.array([0.0, schw_J_to_iso_v0(r_iso0_zw, J_zw)])
    t_zw = np.linspace(0.0, 215.0, 240)

    zw_true, _, ed_zw = simulate_exact_gr_1body(black_hole_phi_and_grad, x0_zw, v0_zw, t_zw)
    zw_newt, _ = simulate_newton_1body(black_hole_phi_and_grad, x0_zw, v0_zw, t_zw)
    zw_1pn, _, _ = simulate_1pn_1body(black_hole_phi_and_grad, x0_zw, v0_zw, t_zw)
    zw_unst = simulate_unstructured_1body(unstruct_nn, black_hole_phi_and_grad, x0_zw, v0_zw, t_zw)
    zw_met, _, ed_zw_m = simulate_learned_metric_1body(metric_nn, black_hole_phi_and_grad, x0_zw, v0_zw, t_zw)

    rmse_zw = {
        "newton": rmse_valid(zw_newt, zw_true),
        "1pn": rmse_valid(zw_1pn, zw_true),
        "unstructured": rmse_valid(zw_unst, zw_true),
        "metric_nn": rmse_valid(zw_met, zw_true),
    }
    print(f"  [Benchmark A: Zoom-Whirl (dE={ed_zw:.1e})] RMSE -> Newton: {rmse_zw['newton']:.4f} | 1PN: {rmse_zw['1pn']:.4f} | UnstructMLP: {rmse_zw['unstructured']:.4f} | MetricNN: {rmse_zw['metric_nn']:.4f}")

    # --- Benchmark B: ISCO Breakdown & Catastrophic Event Horizon Plunge (R_0 = 6.6M, J = 3.36 < J_ISCO = 3.4641) ---
    R0_pl = 6.6
    r_iso0_pl = 0.5 * (R0_pl - 1.0 + np.sqrt(R0_pl * (R0_pl - 2.0)))
    J_pl = 3.36  # Below ISCO threshold sqrt(12) = 3.4641!
    x0_pl = np.array([r_iso0_pl, 0.0])
    v0_pl = np.array([0.0, schw_J_to_iso_v0(r_iso0_pl, J_pl)])
    t_pl = np.linspace(0.0, 145.0, 220)

    pl_true, _, ed_pl = simulate_exact_gr_1body(black_hole_phi_and_grad, x0_pl, v0_pl, t_pl)
    pl_newt, _ = simulate_newton_1body(black_hole_phi_and_grad, x0_pl, v0_pl, t_pl)
    pl_1pn, _, _ = simulate_1pn_1body(black_hole_phi_and_grad, x0_pl, v0_pl, t_pl)
    pl_unst = simulate_unstructured_1body(unstruct_nn, black_hole_phi_and_grad, x0_pl, v0_pl, t_pl)
    pl_met, _, _ = simulate_learned_metric_1body(metric_nn, black_hole_phi_and_grad, x0_pl, v0_pl, t_pl)

    rmse_pl = {
        "newton": rmse_valid(pl_newt, pl_true),
        "1pn": rmse_valid(pl_1pn, pl_true),
        "unstructured": rmse_valid(pl_unst, pl_true),
        "metric_nn": rmse_valid(pl_met, pl_true),
    }
    r_final_true = float(np.linalg.norm(pl_true[-1]))
    r_final_met = float(np.linalg.norm(pl_met[-1]))
    r_final_1pn = float(np.linalg.norm(pl_1pn[-1]))
    print(f"  [Benchmark B: ISCO Horizon Plunge] RMSE -> Newton: {rmse_pl['newton']:.4f} | 1PN: {rmse_pl['1pn']:.4f} | UnstructMLP: {rmse_pl['unstructured']:.4f} | MetricNN: {rmse_pl['metric_nn']:.4f}")
    print(f"     Final r_iso (Horizon = 0.5000): Exact GR = {r_final_true:.4f}, MetricNN = {r_final_met:.4f}, 1PN = {r_final_1pn:.4f} (never plunges!)")

    # --- Benchmark C: Ultra-Relativistic Photon-Sphere Boomerang Lensing (v0 = 0.84c > max_v_train = 0.55c!) ---
    x0_len = np.array([-11.0, 5.98])
    r0_len = float(np.linalg.norm(x0_len))
    A0_l, B0_l, _, _ = exact_metric_AB_np(-1.0 / r0_len)
    # Set coordinate speed v0 = 0.80c along +x (proper speed ~ 0.94c, well above training max_v ~ 0.55c!)
    # Tune y_0 so impact parameter skims photon sphere and bends ~200 deg boomerang!
    # At r0 = 12.5, E = sqrt(A0 * (1 + p0^2 / B0)), J = |y0| * p0. Let's pick y0 = 5.72, vx0 = 0.78c!
    x0_len = np.array([-11.5, 5.74])
    v0_len = np.array([0.78, 0.0])
    t_len = np.linspace(0.0, 34.0, 200)

    len_true, _, _ = simulate_exact_gr_1body(black_hole_phi_and_grad, x0_len, v0_len, t_len)
    len_newt, _ = simulate_newton_1body(black_hole_phi_and_grad, x0_len, v0_len, t_len)
    len_1pn, _, _ = simulate_1pn_1body(black_hole_phi_and_grad, x0_len, v0_len, t_len)
    len_unst = simulate_unstructured_1body(unstruct_nn, black_hole_phi_and_grad, x0_len, v0_len, t_len)
    len_met, _, _ = simulate_learned_metric_1body(metric_nn, black_hole_phi_and_grad, x0_len, v0_len, t_len)

    rmse_len = {
        "newton": rmse_valid(len_newt, len_true),
        "1pn": rmse_valid(len_1pn, len_true),
        "unstructured": rmse_valid(len_unst, len_true),
        "metric_nn": rmse_valid(len_met, len_true),
    }
    print(f"  [Benchmark C: Ultra-Relativistic Boomerang Lensing (v0=0.78c)] RMSE -> Newton: {rmse_len['newton']:.4f} | 1PN: {rmse_len['1pn']:.4f} | UnstructMLP: {rmse_len['unstructured']:.4f} | MetricNN: {rmse_len['metric_nn']:.4f}")

    # --- Benchmark D: Non-Perturbative 2-Body Equal-Mass Binary Black Hole (m1 = m2 = 0.5, nu = 1/4) via EOB ---
    m1_bh, m2_bh = 0.5, 0.5
    r0_bin = np.array([6.2, 0.0])
    v0_bin = np.array([0.0, 0.362])  # Sub-ISCO strong-field equal-mass binary black hole plunge/whirl!
    t_bin = np.linspace(0.0, 125.0, 220)

    def exact_eval_AB(phi_s):
        A, B, dA, dB = exact_metric_AB_np(phi_s)
        return float(A), float(B), float(dA), float(dB)

    learned_eval_AB = make_fast_numpy_metric_fn(metric_nn)

    b1_true, b2_true, r_bin_true = simulate_2body_eob(exact_eval_AB, m1_bh, m2_bh, r0_bin, v0_bin, t_bin)
    b1_met, b2_met, r_bin_met = simulate_2body_eob(learned_eval_AB, m1_bh, m2_bh, r0_bin, v0_bin, t_bin)
    b1_1pn, b2_1pn, r_bin_1pn = simulate_2body_1pn_eih_com(m1_bh, m2_bh, r0_bin, v0_bin, t_bin)
    r_bin_newt, _ = simulate_newton_1body(black_hole_phi_and_grad, r0_bin, v0_bin, t_bin)
    b1_newt, b2_newt = 0.5 * r_bin_newt, -0.5 * r_bin_newt

    rmse_bin = {
        "newton": rmse_valid(b1_newt, b1_true),
        "1pn_eih": rmse_valid(b1_1pn, b1_true),
        "metric_eob": rmse_valid(b1_met, b1_true),
    }
    print(f"  [Benchmark D: Equal-Mass Binary Black Hole EOB (nu=1/4)] RMSE (BH1) -> Newton: {rmse_bin['newton']:.4f} | 1PN-EIH: {rmse_bin['1pn_eih']:.4f} | MetricNN-EOB: {rmse_bin['metric_eob']:.4f}")
    print(f"     Binary separation |r_final| (Merger Horizon = 0.500): Exact EOB = {np.linalg.norm(r_bin_true[-1]):.4f}, MetricNN-EOB = {np.linalg.norm(r_bin_met[-1]):.4f}, 1PN-EIH = {np.linalg.norm(r_bin_1pn[-1]):.4f}")

    # =========================================================================
    # Step 5: Generate Publication-Quality 2x3 Figure & JSON Export
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5), dpi=160)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        for sp_side in ax.spines.values():
            sp_side.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        ax.grid(True, color="#1e293b", linewidth=0.7, alpha=0.8)

    # Panel 1: Discovered Temporal Metric g_00 = A(Phi) & Emergent Event Horizon
    ax = axes[0, 0]
    ax.axvspan(-2.25, -1.76, color="#ef4444", alpha=0.12, label="未学習の強重力外挿領域")
    ax.axvline(-2.0, color="#f43f5e", linestyle=":", linewidth=1.6, label="真の事象の地平面 (Φ = -2c²)")
    ax.plot(phi_grid, A_1pn, "--", color="#f59e0b", linewidth=1.5, label="1PN摂動近似 1+2Φ+2Φ² (地平面なし)")
    ax.plot(phi_grid, A_true, "-", color="#38bdf8", linewidth=2.8, alpha=0.85, label="厳密一般相対論 ((1+Φ/2)/(1-Φ/2))²")
    ax.plot(phi_grid, A_np, "--", color="#4ade80", linewidth=2.2, label=f"バネ学習 MetricNN (地平面予測 {phi_H_learned:.3f})")
    ax.set_xlim(-2.25, 0.0)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("ニュートン・ポテンシャル Φ / c²")
    ax.set_ylabel("時間計量 g₀₀ = A(Φ)  /  局所光速 c_eff(Φ)")
    ax.plot(phi_grid, c_eff_true, "-", color="#a78bfa", linewidth=1.8, alpha=0.75, label="厳密 局所座標光速 c_eff(Φ)")
    ax.plot(phi_grid, c_eff_pred, ":", color="#f0abfc", linewidth=2.0, label="MetricNN 局所光速 c_eff(Φ)")
    ax.set_title("① 時空計量 g₀₀(Φ)・光円錐と事象の地平面の創発", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 2: Discovered Spatial Curvature Metric g_ij = B(Phi) = (1 - Phi/2)^4
    ax = axes[0, 1]
    ax.axvspan(-2.25, -1.76, color="#ef4444", alpha=0.12, label="未学習の強重力外挿領域")
    ax.axvline(-2.0, color="#f43f5e", linestyle=":", linewidth=1.6)
    ax.axhline(1.0, color="#64748b", linestyle="-.", linewidth=1.2, label="Epoch 0 初期状態 (平坦空間 B=1)")
    ax.plot(phi_grid, B_1pn, "--", color="#f59e0b", linewidth=1.6, label="1PN摂動近似 1 - 2Φ (最大 5.0)")
    ax.plot(phi_grid, B_true, "-", color="#38bdf8", linewidth=2.8, alpha=0.85, label="厳密一般相対論 (1 - Φ/2)⁴ (地平面で16)")
    ax.plot(phi_grid, B_np, "--", color="#4ade80", linewidth=2.2, label=f"バネ学習 MetricNN (誤差 {err_B_rel_tr:.2f}%)")
    ax.set_xlim(-2.25, 0.0)
    ax.set_ylim(0.0, 20.0)
    ax.set_xlabel("ニュートン・ポテンシャル Φ / c²")
    ax.set_ylabel("空間曲率計量 B(Φ)")
    ax.set_title("② 非摂動・空間曲率 B(Φ) = (1 - Φ/2)⁴ の自律発見", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    def draw_bh_rings(ax_curr, r_horizon=0.5, r_photon=1.866025, r_isco=4.94949):
        th = np.linspace(0, 2 * np.pi, 180)
        ax_curr.fill(r_horizon * np.cos(th), r_horizon * np.sin(th), color="#020617", edgecolor="#f43f5e", linewidth=1.8, zorder=5, label="事象の地平面 (R=2M)")
        ax_curr.plot(r_photon * np.cos(th), r_photon * np.sin(th), ":", color="#fb7185", linewidth=1.1, alpha=0.8, label="光子球 (R=3M)")
        ax_curr.plot(r_isco * np.cos(th), r_isco * np.sin(th), "--", color="#64748b", linewidth=1.0, alpha=0.7, label="ISCO (R=6M)")
        ax_curr.set_aspect("equal", adjustable="box")

    # Panel 3: Benchmark A — Zoom-Whirl Orbit
    ax = axes[0, 2]
    draw_bh_rings(ax)
    ax.plot(zw_newt[:, 0], zw_newt[:, 1], ":", color="#94a3b8", linewidth=1.3, label=f"ニュートン楕円 (RMSE {rmse_zw['newton']:.2f})")
    ax.plot(zw_1pn[:, 0], zw_1pn[:, 1], "-.", color="#f59e0b", linewidth=1.4, label=f"1PN摂動近似 (RMSE {rmse_zw['1pn']:.2f})")
    ax.plot(zw_true[:, 0], zw_true[:, 1], "-", color="#38bdf8", linewidth=2.6, alpha=0.85, label="厳密ブラックホール測地線")
    ax.plot(zw_met[:, 0], zw_met[:, 1], "--", color="#4ade80", linewidth=2.0, label=f"MetricNN ゼロショット ({rmse_zw['metric_nn']:.3f})")
    ax.set_xlim(-11.8, 11.8)
    ax.set_ylim(-11.8, 11.8)
    ax.set_xlabel("x_iso / (GM/c²)")
    ax.set_ylabel("y_iso / (GM/c²)")
    ax.set_title("③ 強重力『ズーム・ワール』多重旋回軌道", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 4: Benchmark B — ISCO Breakdown & Event Horizon Plunge
    ax = axes[1, 0]
    draw_bh_rings(ax)
    ax.plot(pl_newt[:, 0], pl_newt[:, 1], ":", color="#94a3b8", linewidth=1.2, label="ニュートン (安定周回・落下せず)")
    ax.plot(pl_1pn[:, 0], pl_1pn[:, 1], "-.", color="#f59e0b", linewidth=1.3, label="1PN摂動 (ISCO欠如・落下せず)")
    if not np.all(np.isnan(pl_unst)):
        ax.plot(pl_unst[:, 0], pl_unst[:, 1], ":", color="#c084fc", linewidth=1.3, alpha=0.8, label="計量構造なしMLP (破綻)")
    ax.plot(pl_true[:, 0], pl_true[:, 1], "-", color="#38bdf8", linewidth=2.6, alpha=0.85, label="厳密GR (地平面へ螺旋落下)")
    ax.plot(pl_met[:, 0], pl_met[:, 1], "--", color="#4ade80", linewidth=2.0, label=f"MetricNN (RMSE {rmse_pl['metric_nn']:.3f})")
    ax.set_xlim(-6.8, 6.8)
    ax.set_ylim(-6.8, 6.8)
    ax.set_xlabel("x_iso / (GM/c²)")
    ax.set_ylabel("y_iso / (GM/c²)")
    ax.set_title("④ ISCO崩壊とブラックホール事象の地平面への捕獲", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 5: Benchmark C — Ultra-Relativistic Photon-Sphere Boomerang Lensing
    ax = axes[1, 1]
    draw_bh_rings(ax)
    ax.plot(len_newt[:, 0], len_newt[:, 1], ":", color="#94a3b8", linewidth=1.3, label=f"ニュートン散乱 ({rmse_len['newton']:.2f})")
    ax.plot(len_1pn[:, 0], len_1pn[:, 1], "-.", color="#f59e0b", linewidth=1.4, label=f"1PN摂動散乱 ({rmse_len['1pn']:.2f})")
    if not np.all(np.isnan(len_unst)):
        ax.plot(np.clip(len_unst[:, 0], -20, 20), np.clip(len_unst[:, 1], -20, 20), ":", color="#c084fc", linewidth=1.5, label=f"計量なしMLP (速度外挿破綻)")
    ax.plot(len_true[:, 0], len_true[:, 1], "-", color="#38bdf8", linewidth=2.6, alpha=0.85, label="厳密GR (光子球ブーメラン湾曲)")
    ax.plot(len_met[:, 0], len_met[:, 1], "--", color="#4ade80", linewidth=2.0, label=f"MetricNN (RMSE {rmse_len['metric_nn']:.3f})")
    ax.set_xlim(-12.5, 10.5)
    ax.set_ylim(-11.5, 11.5)
    ax.set_xlabel("x_iso / (GM/c²)")
    ax.set_ylabel("y_iso / (GM/c²)")
    ax.set_title("⑤ 光子球近傍の超相対論的ブーメラン重力レンズ (v₀=0.78c)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 6: Benchmark D — 2-Body Equal-Mass Binary Black Hole Inspiral/Plunge (Buonanno-Damour EOB)
    ax = axes[1, 2]
    th = np.linspace(0, 2 * np.pi, 150)
    ax.fill(0.25 * np.cos(th), 0.25 * np.sin(th), color="#020617", edgecolor="#f43f5e", linewidth=1.5, zorder=5, label="合体ホライズン半径")
    ax.plot(b1_1pn[:, 0], b1_1pn[:, 1], "-.", color="#f59e0b", linewidth=1.3, alpha=0.85, label=f"2体 1PN-EIH (合体せず {rmse_bin['1pn_eih']:.2f})")
    ax.plot(b2_1pn[:, 0], b2_1pn[:, 1], "-.", color="#f59e0b", linewidth=1.0, alpha=0.45)
    ax.plot(b1_true[:, 0], b1_true[:, 1], "-", color="#38bdf8", linewidth=2.5, alpha=0.88, label="厳密2体EOB (BH1 / BH2 合体落下)")
    ax.plot(b2_true[:, 0], b2_true[:, 1], "-", color="#0284c7", linewidth=2.0, alpha=0.75)
    ax.plot(b1_met[:, 0], b1_met[:, 1], "--", color="#4ade80", linewidth=2.0, label=f"MetricNN+EOB ({rmse_bin['metric_eob']:.3f})")
    ax.plot(b2_met[:, 0], b2_met[:, 1], "--", color="#22c55e", linewidth=1.6, alpha=0.85)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_xlabel("重心系 x / (GM/c²)")
    ax.set_ylabel("重心系 y / (GM/c²)")
    ax.set_title("⑥ 同質量2体ブラックホール連星合体落下 (EOB持ち上げ)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    fig.suptitle("バネ井戸のみの学習から非摂動ブラックホール時空（事象の地平面・ISCO崩壊・光子球レンズ・2体合体）へのゼロショット変換", color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    png_out = os.path.join(out_dir, "nonperturbative_blackhole_results.png")
    plt.savefig(png_out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n[Saved] Figure -> {png_out}")

    # Downsample trajectories cleanly for interactive HTML widget & JSON summary
    def ds(arr, step=2):
        a = np.where(np.isnan(arr), 999.0, arr)
        return np.round(a[::step], 4).tolist()

    results = {
        "metric_discovery": {
            "max_train_coord_v": round(max_v_tr, 4),
            "err_A_mae": round(err_A_tr, 5),
            "err_B_rel_pct": round(err_B_rel_tr, 3),
            "err_ceff_mae": round(err_ceff_bh, 5),
            "phi_H_learned": round(phi_H_learned, 4),
            "phi_H_exact": -2.0,
            "R_H_schw_learned": round(r_schw_H_learned, 4),
            "R_H_schw_exact": 2.0,
        },
        "benchmarks_rmse": {
            "zoom_whirl": {k: (round(v, 4) if np.isfinite(v) else "diverged") for k, v in rmse_zw.items()},
            "isco_plunge": {k: (round(v, 4) if np.isfinite(v) else "diverged") for k, v in rmse_pl.items()},
            "boomerang_lensing": {k: (round(v, 4) if np.isfinite(v) else "diverged") for k, v in rmse_len.items()},
            "binary_bh_eob": {k: round(v, 4) for k, v in rmse_bin.items()},
        },
        "trajectories": {
            "zoom_whirl": {
                "newton": ds(zw_newt, 2),
                "pn1": ds(zw_1pn, 2),
                "true": ds(zw_true, 2),
                "metric_nn": ds(zw_met, 2),
            },
            "isco_plunge": {
                "newton": ds(pl_newt, 2),
                "pn1": ds(pl_1pn, 2),
                "unstructured": ds(pl_unst, 2),
                "true": ds(pl_true, 2),
                "metric_nn": ds(pl_met, 2),
            },
            "boomerang_lensing": {
                "newton": ds(len_newt, 2),
                "pn1": ds(len_1pn, 2),
                "unstructured": ds(len_unst, 2),
                "true": ds(len_true, 2),
                "metric_nn": ds(len_met, 2),
            },
            "binary_bh_eob": {
                "newton_1": ds(b1_newt, 2),
                "newton_2": ds(b2_newt, 2),
                "pn1_1": ds(b1_1pn, 2),
                "pn1_2": ds(b2_1pn, 2),
                "true_1": ds(b1_true, 2),
                "true_2": ds(b2_true, 2),
                "metric_1": ds(b1_met, 2),
                "metric_2": ds(b2_met, 2),
            },
        },
    }
    json_path = os.path.join(out_dir, "results_nonperturbative.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[Saved] JSON -> {json_path}")


if __name__ == "__main__":
    main()
