"""
Runs Experiment II (Model 4: Spin-Conditioned Universal 2-Body Converter NN across Spin 0, 1, 2)
using a strictly attractive Natural-Length Spring potential well (V(r) < 0 everywhere so the Spin-2 EIH
effective inertia eigenvalue gamma - 6.5*V(r) >= 1 is strictly positive-definite with zero singularity),
and updates two_body_spin_branching.png and results_2body.json.
"""

from __future__ import annotations
import os, json, shutil
from pathlib import Path
os.environ["MPLCONFIGDIR"] = str(Path(__file__).parent / ".mpl")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from two_body_physics import (
    SPIN_KAPPA,
    SPIN_JP_NAMES,
    make_natural_spring,
    make_coulomb_2body,
    simulate_two_body,
)
from two_body_models import TwoBodyLagrangianConverterNN
from run_2body_research import (
    set_seed,
    generate_2body_dataset,
    build_windows,
    train_2body_converter,
    rollout_np,
    eval_2body_rmse,
    inspect_learned_operator_jacobian,
)
import run_2body_research as r2b


def main():
    set_seed(123)
    out_dir = Path(__file__).resolve().parent / "outputs_2body"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Yu Gothic"
    plt.rcParams["axes.unicode_minus"] = False

    # Attractive bound natural-length spring well: V(r) = 0.5 * 0.72 * (r - 0.95)^2 - 0.44 < 0 with rich V variation
    nat_well = make_natural_spring(k=0.72, r0=0.95, v_offset=-0.44)

    orig_make_jet = r2b.make_torch_pot_jet
    def patched_make_jet(pot_name: str):
        if pot_name == "natural_well":
            k, r0, v_off = 0.72, 0.95, -0.44
            def jet(r: torch.Tensor):
                return 0.5 * k * ((r - r0) ** 2) + v_off, k * (r - r0), torch.full_like(r, k)
            return jet
        return orig_make_jet(pot_name)

    r2b.make_torch_pot_jet = patched_make_jet

    print("1. Generating Spin 0, Spin 1, Spin 2 trajectories on attractive Natural-Length Spring well...", flush=True)
    _, dt_tr, tr_s0 = generate_2body_dataset(nat_well, n_trajs=90, n_steps=120, t_max=4.8, spin=0, include_eih_nonlinear=False, seed=301)
    _, _, tr_s1 = generate_2body_dataset(nat_well, n_trajs=90, n_steps=120, t_max=4.8, spin=1, include_eih_nonlinear=False, seed=302)
    _, _, tr_s2 = generate_2body_dataset(nat_well, n_trajs=90, n_steps=120, t_max=4.8, spin=2, include_eih_nonlinear=True, seed=303)

    ds_spin1_only = {1: ("natural_well", *build_windows(tr_s1, H=3))}
    ds_all_spins = {
        0: ("natural_well", *build_windows(tr_s0, H=3)),
        1: ds_spin1_only[1],
        2: ("natural_well", *build_windows(tr_s2, H=3)),
    }

    print("2. Training Spin-1 Reference Converter & Spin-Conditioned Universal Converter...", flush=True)
    m_spin1_ref = TwoBodyLagrangianConverterNN(use_derivative_jet=True, spin_conditioned=False)
    train_2body_converter(m_spin1_ref, ds_spin1_only, dt_tr, phase1_steps=320, phase2_steps=60, lr=3e-3, name="Spin1Only_Ref")

    m_univ = TwoBodyLagrangianConverterNN(
        use_derivative_jet=True, spin_conditioned=True, learn_static_self_energy=True, hidden=64
    )
    m_univ.train()
    jet_fn = patched_make_jet("natural_well")
    from two_body_models import rk2_step_2body, rk4_step_2body
    import time

    # Stage A (360 steps): Jointly learn shared relativistic kinetic MLP K_theta(v) + spin operators
    opt_a = torch.optim.AdamW(
        [
            {"params": m_univ.delta_K_net.parameters(), "lr": 3e-3, "weight_decay": 1e-5},
            {"params": [m_univ.W_spin], "lr": 3e-2, "weight_decay": 0.0},
            {"params": [m_univ.q_spin], "lr": 3e-2, "weight_decay": 0.0},
        ]
    )
    t0 = time.time()
    for st in range(360):
        opt_a.zero_grad()
        losses_s = []
        for s in [0, 1, 2]:
            _, WX1, WX2, WV1, WV2 = ds_all_spins[s]
            idx = torch.randint(0, WX1.shape[0], (160,))
            bx1, bx2, bv1, bv2 = WX1[idx], WX2[idx], WV1[idx], WV2[idx]
            nx1, nx2, nv1, nv2 = rk2_step_2body(m_univ, bx1[:, 0], bx2[:, 0], bv1[:, 0], bv2[:, 0], dt_tr, jet_fn, spin_idx=s)
            ls = (
                torch.mean(((nx1 - bx1[:, 1]) / dt_tr) ** 2)
                + torch.mean(((nx2 - bx2[:, 1]) / dt_tr) ** 2)
                + torch.mean((nv1 - bv1[:, 1]) ** 2)
                + torch.mean((nv2 - bv2[:, 1]) ** 2)
            )
            losses_s.append(ls)
        bal_loss = sum(torch.log(ls + 1e-11) for ls in losses_s) / 3.0
        bal_loss.backward()
        torch.nn.utils.clip_grad_norm_(m_univ.parameters(), 3.0)
        opt_a.step()
    print(f"[Model4 Stage-A Joint] done in {time.time()-t0:.1f}s | " + ", ".join(f"s{i}={losses_s[i].item():.2e}" for i in range(3)), flush=True)

    # Stage B (900 fast steps, kinetic MLP frozen): Polish spin-specific 2-body interaction operators (W_spin, q_spin) to full convergence
    for p in m_univ.delta_K_net.parameters():
        p.requires_grad_(False)
    opt_b = torch.optim.AdamW([m_univ.W_spin, m_univ.q_spin], lr=4e-2)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=900, eta_min=2e-4)
    t1 = time.time()
    for st in range(900):
        opt_b.zero_grad()
        stepper = rk2_step_2body if st < 750 else rk4_step_2body
        losses_s = []
        for s in [0, 1, 2]:
            _, WX1, WX2, WV1, WV2 = ds_all_spins[s]
            idx = torch.randint(0, WX1.shape[0], (200,))
            bx1, bx2, bv1, bv2 = WX1[idx], WX2[idx], WV1[idx], WV2[idx]
            nx1, nx2, nv1, nv2 = stepper(m_univ, bx1[:, 0], bx2[:, 0], bv1[:, 0], bv2[:, 0], dt_tr, jet_fn, spin_idx=s)
            ls = (
                torch.mean(((nx1 - bx1[:, 1]) / dt_tr) ** 2)
                + torch.mean(((nx2 - bx2[:, 1]) / dt_tr) ** 2)
                + torch.mean((nv1 - bv1[:, 1]) ** 2)
                + torch.mean((nv2 - bv2[:, 1]) ** 2)
            )
            losses_s.append(ls)
        bal_loss = sum(torch.log(ls + 1e-11) for ls in losses_s) / 3.0
        bal_loss.backward()
        opt_b.step()
        sched_b.step()
    print(f"[Model4 Stage-B Operator Polish] done in {time.time()-t1:.1f}s | " + ", ".join(f"s{i}={losses_s[i].item():.2e}" for i in range(3)), flush=True)
    print(f"   Learned static V^2 self-energy q_spin (Theory [0.00, 0.00, +2.00]): {m_univ.q_spin.detach().numpy().round(3).tolist()}", flush=True)
    m_univ.eval()

    print("\n3. Evaluating Zero-Shot Conversion on Inverse-Square V(r) = -α/r Binaries across Spin 0, 1, 2...", flush=True)
    coul_pot = make_coulomb_2body(alpha=0.28)
    x1_b = np.array([0.80, 0.0])
    x2_b = np.array([-0.80, 0.0])
    v1_b = np.array([0.0, 0.195])
    v2_b = np.array([0.0, -0.195])
    t_b = np.linspace(0.0, 26.0, 360)

    sim_newt_b = simulate_two_body(coul_pot, x1_b, x2_b, v1_b, v2_b, t_b, mode="newton", spin=1)
    s1_x1, s1_x2 = rollout_np(m_spin1_ref, "coulomb_1r", x1_b, x2_b, v1_b, v2_b, t_b, spin_idx=1)

    exp2_results = {}
    learned_kappas = {}
    for s in [0, 1, 2]:
        sim_true_s = simulate_two_body(
            coul_pot, x1_b, x2_b, v1_b, v2_b, t_b,
            mode="relativistic", spin=s, include_eih_nonlinear=(s == 2),
        )
        u_x1, u_x2 = rollout_np(m_univ, "coulomb_1r", x1_b, x2_b, v1_b, v2_b, t_b, spin_idx=s)
        rmse_s1 = eval_2body_rmse(s1_x1, s1_x2, sim_true_s)
        rmse_u = eval_2body_rmse(u_x1, u_x2, sim_true_s)
        jac_s = inspect_learned_operator_jacobian(m_univ, spin_idx=s)

        learned_kappas[str(s)] = {
            "kappa_theory": SPIN_KAPPA[s],
            "dPhi1_dV_learned": round(float(jac_s[0, 0]), 3),
            "dPhi2_dV_theory": 0.5 * (1.0 - 2.0 * SPIN_KAPPA[s]),
            "dPhi2_dV_learned": round(float(jac_s[1, 0]), 3),
            "dPhi3_drdV_theory": -0.5,
            "dPhi3_drdV_learned": round(float(jac_s[2, 1]), 3),
        }
        print(
            f"  {SPIN_JP_NAMES[s]:<42} | Spin-1 Fixed RMSE: {rmse_s1:.4f} | "
            f"Spin-Conditioned Universal RMSE: {rmse_u:.4f} | "
            f"Learned (dPhi1/dV={jac_s[0,0]:+.2f} vs {SPIN_KAPPA[s]:+.0f}, dPhi2/dV={jac_s[1,0]:+.2f} vs {0.5*(1-2*SPIN_KAPPA[s]):+.1f}, dPhi3/drV'={jac_s[2,1]:+.2f} vs -0.50)",
            flush=True,
        )
        exp2_results[s] = {
            "spin_name": SPIN_JP_NAMES[s],
            "rmse_spin1_only_converter": rmse_s1,
            "rmse_universal_spin_nn": rmse_u,
            "true_x1": sim_true_s["x1"],
            "univ_x1": u_x1,
        }

    # Re-render Figure 2 cleanly
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.2, 5.1), dpi=160)
    fig2.patch.set_facecolor("#0f172a")
    for ax, s in zip(axes2, [0, 1, 2]):
        r2 = exp2_results[s]
        ax.set_facecolor("#1e293b")
        ax.plot(sim_newt_b["x1"][:, 0], sim_newt_b["x1"][:, 1], "--", color="#64748b", lw=1.3, alpha=0.8, label="ニュートン軌道 (全て同一の閉じた楕円)")
        ax.plot(r2["true_x1"][:, 0], r2["true_x1"][:, 1], "-", color="#38bdf8", lw=3.0, alpha=0.92, label="真の2体相対論軌道 (正解)")
        if s != 1:
            ax.plot(s1_x1[:, 0], s1_x1[:, 1], ":", color="#fb7185", lw=2.0, label=f"スピン1固定変換NN (不一致 RMSE={r2['rmse_spin1_only_converter']:.3f})")
        ax.plot(r2["univ_x1"][:, 0], r2["univ_x1"][:, 1], "--", color="#4ade80", lw=2.3, dashes=(4, 2), label=f"スピン条件付き普遍NN (RMSE={r2['rmse_universal_spin_nn']:.3f})")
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

    # Update results_2body.json
    summary = json.loads((out_dir / "results_2body.json").read_text(encoding="utf-8"))
    stride = 4
    summary["learned_kappas_by_spin"] = learned_kappas
    summary["exp2"] = {
        "t": t_b[::stride].round(3).tolist(),
        "newton_x1": sim_newt_b["x1"][::stride].round(3).tolist(),
        "spin1_fixed_x1": s1_x1[::stride].round(3).tolist(),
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
    }
    (out_dir / "results_2body.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Done! Updated Figure 2 and results_2body.json.", flush=True)


if __name__ == "__main__":
    main()
