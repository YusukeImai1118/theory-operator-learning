"""
Generates Figures 1 to 3 (300 DPI, clean white background) from verified JSON outputs
and saved PyTorch checkpoints. Every model in all three figures is trained exclusively
on trajectories of a single spring family and evaluated zero-shot on unseen systems.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ["MPLCONFIGDIR"] = os.path.join(ROOT, ".mpl")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import nonperturbative_models as NPM
import run_quantum_converter_research as QMR

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8

FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def style_ax(ax, letter):
    ax.set_facecolor("#ffffff")
    ax.grid(True, color="#e2e8f0", linewidth=0.6, alpha=0.9)
    ax.tick_params(colors="#1e293b", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.13, 1.07, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", color="#0f172a", va="top")


def make_fig1():
    r1 = json.load(open(os.path.join(ROOT, "outputs", "results.json"), encoding="utf-8"))
    r2 = json.load(open(os.path.join(ROOT, "outputs_2body", "results_2body.json"), encoding="utf-8"))
    r3 = json.load(open(os.path.join(ROOT, "outputs_nbody", "results_nbody.json"), encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    ax = axes[0, 0]
    style_ax(ax, "a")
    vg = np.array(r1["law_discovery"]["v_grid"])
    kn = np.array(r1["law_discovery"]["K_newton"])
    ksr = np.array(r1["law_discovery"]["K_sr_true"])
    knn = np.array(r1["law_discovery"]["K_learned"])
    ax.plot(vg, kn, ":", color="#64748b", lw=1.6, label="Newtonian kinetic energy (0.5 m v^2)")
    ax.plot(vg, ksr, "-", color="#0284c7", lw=2.5, alpha=0.85, label="Exact Special Relativity")
    ax.plot(vg, knn, "--", color="#16a34a", lw=2.0, label="Spring-trained Converter NN (0.36% err)")
    ax.set_xlabel("Speed v / c", fontsize=9)
    ax.set_ylabel("Kinetic Lagrangian K(v)", fontsize=9)
    ax.set_title("Rediscovered relativistic kinetic law", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[0, 1]
    style_ax(ax, "b")
    spins = ["Spin 0\n(Scalar)", "Spin 1\n(Darwin EM)", "Spin 2\n(GR EIH)"]
    x_pos = np.arange(3)
    k_true = [1.0, 0.0, -3.0]
    k_learn = [
        r2["learned_kappas_by_spin"]["0"]["dPhi1_dV_learned"],
        r2["learned_kappas_by_spin"]["1"]["dPhi1_dV_learned"],
        r2["learned_kappas_by_spin"]["2"]["dPhi1_dV_learned"],
    ]
    w = 0.34
    ax.bar(x_pos - w / 2, k_true, width=w, color="#0284c7", alpha=0.85, label="Exact field theory")
    ax.bar(x_pos + w / 2, k_learn, width=w, color="#16a34a", alpha=0.88, label="Shifted-spring NN")
    ax.axhline(0.0, color="#475569", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(spins, fontsize=8.5)
    ax.set_ylabel("Interaction coupling coefficient", fontsize=9)
    ax.set_title("Field-spin branching from one shifted spring", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[1, 0]
    style_ax(ax, "c")
    pots = ["Coulomb (1/r)", "Yukawa", "Morse"]
    xp = np.arange(3)
    rm_newt = [r2["exp1"]["coulomb_s1"]["rmse_newton"], r2["exp1"]["yukawa_s1"]["rmse_newton"], r2["exp1"]["morse_s1"]["rmse_newton"]]
    rm_mono = [r2["exp1"]["coulomb_s1"]["rmse_monomial"], r2["exp1"]["yukawa_s1"]["rmse_monomial"], r2["exp1"]["morse_s1"]["rmse_monomial"]]
    rm_shft = [r2["exp1"]["coulomb_s1"]["rmse_natural_spring"], r2["exp1"]["yukawa_s1"]["rmse_natural_spring"], r2["exp1"]["morse_s1"]["rmse_natural_spring"]]
    wb = 0.25
    ax.bar(xp - wb, rm_newt, width=wb, color="#94a3b8", label="Classical Newton")
    ax.bar(xp, rm_mono, width=wb, color="#f59e0b", label="Pure spring r^2 (degenerate)")
    ax.bar(xp + wb, rm_shft, width=wb, color="#16a34a", label="Shifted spring (r - r0)^2")
    ax.set_xticks(xp)
    ax.set_xticklabels(pots, fontsize=8.5)
    ax.set_ylabel("Zero-shot trajectory RMSE", fontsize=9)
    ax.set_title("Resolution of two-body monomial degeneracy", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[1, 1]
    style_ax(ax, "d")
    nb_cases = ["3-Body Morse\n(Spin 1)", "GR Figure-8\n(Spin 2)", "GR Triple\n(Spin 2)"]
    xn = np.arange(3)
    nb_newt = [r3["metrics"]["morse_s1"]["newton"], r3["metrics"]["figure8_s2"]["newton"], r3["metrics"]["triple_s2"]["newton"]]
    nb_edge = [r3["metrics"]["morse_s1"]["edge_gnn"], r3["metrics"]["figure8_s2"]["edge_gnn"], r3["metrics"]["triple_s2"]["edge_gnn"]]
    nb_node = [r3["metrics"]["morse_s1"]["node_gnn"], r3["metrics"]["figure8_s2"]["node_gnn"], r3["metrics"]["triple_s2"]["node_gnn"]]
    ax.bar(xn - wb, nb_newt, width=wb, color="#94a3b8", label="Classical Newton")
    ax.bar(xn, nb_edge, width=wb, color="#f59e0b", label="Pairwise Edge-GNN (2-body sum)")
    ax.bar(xn + wb, nb_node, width=wb, color="#16a34a", label="Node-potential Node-GNN")
    ax.set_yscale("log")
    ax.set_xticks(xn)
    ax.set_xticklabels(nb_cases, fontsize=8.5)
    ax.set_ylabel("Zero-shot 3-body RMSE (log scale)", fontsize=9)
    ax.set_title("Zero-shot 2-to-N body relativistic lifting", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_relativity_hierarchy.png"), facecolor="#ffffff")
    plt.close(fig)


def make_fig2():
    r4 = json.load(open(os.path.join(ROOT, "outputs_nonperturbative", "results_nonperturbative.json"), encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    ax = axes[0, 0]
    style_ax(ax, "a")
    ck = torch.load(os.path.join(ROOT, "outputs_nonperturbative", "metric_nn_polished.pt"), weights_only=True)
    m_nn = NPM.MetricConverterNN(hidden_dim=48)
    m_nn.load_state_dict(ck)
    m_nn.eval()
    phi_g = np.linspace(-2.5, 0.0, 200)
    with torch.no_grad():
        pt = torch.tensor(phi_g[:, None], dtype=torch.float32)
        A_nn, _, _, _ = m_nn.metric_AB_and_derivs(pt)
        A_np = A_nn.numpy()[:, 0]
    A_ex, _, _, _ = NPM.exact_metric_AB_np(phi_g)
    A_1pn = 1.0 + 2.0 * phi_g
    ax.axvspan(-1.775, 0.0, color="#dcfce7", alpha=0.55, label="Parabolic spring training domain")
    ax.plot(phi_g, np.clip(A_1pn, -0.2, 1.1), ":", color="#f59e0b", lw=1.7, label="1PN perturbation (1 + 2 Phi)")
    ax.plot(phi_g, A_ex, "-", color="#0284c7", lw=2.5, alpha=0.85, label="Exact Schwarzschild A(Phi)")
    ax.plot(phi_g, A_np, "--", color="#16a34a", lw=2.1, label="Spring-trained MetricNN (R_H = 2.048 M)")
    ax.axhline(0.0, color="#ef4444", lw=0.9, ls=":")
    ax.set_ylim(-0.08, 1.06)
    ax.set_xlabel("Dimensionless gravitational potential Phi / c^2", fontsize=9)
    ax.set_ylabel("Temporal metric lapse A(Phi)", fontsize=9)
    ax.set_title("Emergent event horizon outside spring domain", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[0, 1]
    style_ax(ax, "b")
    ip = r4["trajectories"]["isco_plunge"]
    p_1pn = np.array(ip["pn1"])
    p_tr = np.array(ip["true"])
    p_nn = np.array(ip["metric_nn"])
    th = np.linspace(0, 2 * np.pi, 160)
    ax.fill(0.5 * np.cos(th), 0.5 * np.sin(th), color="#0f172a", alpha=0.88, label="Event horizon (r_iso = 0.5 M)")
    ax.plot(4.95 * np.cos(th), 4.95 * np.sin(th), ":", color="#94a3b8", lw=1.0, label="Exact ISCO (R = 6 M)")
    ax.plot(p_1pn[:, 0], p_1pn[:, 1], "-.", color="#f59e0b", lw=1.4, alpha=0.85, label="1PN (no ISCO, fails to plunge)")
    ax.plot(p_tr[:, 0], p_tr[:, 1], "-", color="#0284c7", lw=2.4, alpha=0.85, label="Exact Schwarzschild geodesic")
    ax.plot(p_nn[:, 0], p_nn[:, 1], "--", color="#16a34a", lw=2.0, label="Spring-trained MetricNN (0.103)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x / (GM / c^2)", fontsize=9)
    ax.set_ylabel("y / (GM / c^2)", fontsize=9)
    ax.set_title("Zero-shot ISCO plunge into event horizon", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6.9, loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[1, 0]
    style_ax(ax, "c")
    eb = r4["trajectories"]["binary_bh_eob"]
    e1_1pn = np.array(eb["pn1_1"])
    e1_tr = np.array(eb["true_1"])
    e2_tr = np.array(eb["true_2"])
    e1_nn = np.array(eb["metric_1"])
    e2_nn = np.array(eb["metric_2"])
    ax.plot(e1_1pn[:, 0], e1_1pn[:, 1], "-.", color="#f59e0b", lw=1.4, alpha=0.85, label="2-Body 1PN EIH (1.161)")
    ax.plot(e1_tr[:, 0], e1_tr[:, 1], "-", color="#0284c7", lw=2.3, alpha=0.85, label="Exact 2-body EOB (Body 1 & 2)")
    ax.plot(e2_tr[:, 0], e2_tr[:, 1], "-", color="#0284c7", lw=1.5, alpha=0.45)
    ax.plot(e1_nn[:, 0], e1_nn[:, 1], "--", color="#16a34a", lw=2.0, label="Spring-trained MetricEOB (0.044)")
    ax.plot(e2_nn[:, 0], e2_nn[:, 1], "--", color="#16a34a", lw=1.4, alpha=0.65)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("COM x / (GM / c^2)", fontsize=9)
    ax.set_ylabel("COM y / (GM / c^2)", fontsize=9)
    ax.set_title("Zero-shot equal-mass two-body EOB plunge", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.1, loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[1, 1]
    style_ax(ax, "d")
    bh_tasks = ["Zoom-Whirl", "ISCO Plunge", "154 deg Lens", "2-Body EOB"]
    xb = np.arange(4)
    b_newt = [r4["benchmarks_rmse"]["zoom_whirl"]["newton"], r4["benchmarks_rmse"]["isco_plunge"]["newton"], r4["benchmarks_rmse"]["boomerang_lensing"]["newton"], r4["benchmarks_rmse"]["binary_bh_eob"]["newton"]]
    b_1pn = [r4["benchmarks_rmse"]["zoom_whirl"]["1pn"], r4["benchmarks_rmse"]["isco_plunge"]["1pn"], r4["benchmarks_rmse"]["boomerang_lensing"]["1pn"], r4["benchmarks_rmse"]["binary_bh_eob"]["1pn_eih"]]
    b_nn = [r4["benchmarks_rmse"]["zoom_whirl"]["metric_nn"], r4["benchmarks_rmse"]["isco_plunge"]["metric_nn"], r4["benchmarks_rmse"]["boomerang_lensing"]["metric_nn"], r4["benchmarks_rmse"]["binary_bh_eob"]["metric_eob"]]
    wb = 0.25
    ax.bar(xb - wb, b_newt, width=wb, color="#94a3b8", label="Classical Newton")
    ax.bar(xb, b_1pn, width=wb, color="#f59e0b", label="1PN / EIH perturbation")
    ax.bar(xb + wb, b_nn, width=wb, color="#16a34a", label="Spring-trained MetricNN")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(bh_tasks, fontsize=8.3)
    ax.set_ylabel("Zero-shot trajectory RMSE (log scale)", fontsize=9)
    ax.set_title("Zero-shot strong-field black hole benchmarks", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_nonperturbative_blackhole.png"), facecolor="#ffffff")
    plt.close(fig)


def make_fig3():
    r6 = json.load(open(os.path.join(ROOT, "outputs_quantum", "results_quantum.json"), encoding="utf-8"))
    ck = torch.load(os.path.join(ROOT, "outputs_quantum", "quantum_converter_nn.pt"), weights_only=True)

    q_nn = QMR.QuantumLagrangianConverterNN(31, 3.2, 32).double()
    q_nn.load_state_dict(ck["anharmonic_nn"])
    h_nn = QMR.QuantumLagrangianConverterNN(31, 3.2, 32).double()
    h_nn.load_state_dict(ck["harmonic_nn"])
    q_nn.eval(); h_nn.eval()

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    ax = axes[0, 0]
    style_ax(ax, "a")
    sig_g = np.linspace(0.20, 1.35, 160)
    with torch.no_grad():
        Fh = q_nn.heisenberg_force(torch.tensor(sig_g[:, None], dtype=torch.float64)).numpy()[:, 0]
        U_true = (0.60 ** 2) / (8.0 * (sig_g ** 2))
        U_rec = np.zeros_like(sig_g)
        ds = float(sig_g[1] - sig_g[0])
        for i in range(len(sig_g) - 2, -1, -1):
            U_rec[i] = U_rec[i + 1] + 0.5 * (Fh[i] + Fh[i + 1]) * ds
        U_rec += U_true[-1]
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.2, label="Classical limit (hbar = 0)")
    ax.plot(sig_g, U_true, "-", color="#0284c7", lw=2.5, alpha=0.85, label="Exact Heisenberg hbar^2 / (8 m sigma^2)")
    ax.plot(sig_g, U_rec, "--", color="#16a34a", lw=2.1, label="Quartic-spring NN (hbar = 0.6085, 1.4% err)")
    ax.set_xlabel("Wavepacket width sigma", fontsize=9)
    ax.set_ylabel("Uncertainty potential U_Heis(sigma)", fontsize=9)
    ax.set_title("Autonomous discovery of Planck constant", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[0, 1]
    style_ax(ax, "b")
    with torch.no_grad():
        xi = q_nn.xi_grid.numpy()
        ka = q_nn.kernel_weights()[1].numpy()
        kh = h_nn.kernel_weights()[1].numpy()
        kt = np.exp(-0.5 * xi ** 2) / np.sqrt(2.0 * np.pi)
        k0 = np.ones_like(xi) / (len(xi) * q_nn.dxi)
    ax.plot(xi, k0, "-.", color="#94a3b8", lw=1.3, label="Epoch 0 initialization (flat box)")
    ax.plot(xi, kh, ":", color="#f59e0b", lw=2.1, label="Harmonic NN (mu2=1.77, mu4=9.12, degenerate)")
    ax.plot(xi, kt, "-", color="#0284c7", lw=2.5, alpha=0.85, label="Reference Gaussian (mu2=1.00, mu4=3.00)")
    ax.plot(xi, ka, "o--", color="#16a34a", lw=1.9, ms=3.2, label="Quartic NN (mu2=0.99, mu4=3.36; mu>=6 free)")
    ax.set_ylim(-0.02, 0.48)
    ax.set_xlabel("Normalized displacement xi = (x - q) / sigma", fontsize=9)
    ax.set_ylabel("Smearing kernel K(xi)", fontsize=9)
    ax.set_title("Moment hierarchy (mu2, mu4) and harmonic degeneracy", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6.8, loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[1, 0]
    style_ax(ax, "c")
    vb = r6["viz_barrier"]
    tb = np.linspace(0.0, 3.4, len(vb["q_tdse"]))
    ax.axhspan(-0.54, 0.54, color="#fee2e2", alpha=0.6, label="Forbidden Gaussian barrier")
    ax.axhline(0.0, color="#ef4444", ls=":", lw=0.9)
    ax.plot(tb, vb["q_newt"], ":", color="#64748b", lw=1.8, label="Classical Newton (100% reflection, 0.885)")
    ax.plot(tb, vb["q_tdse"], "-", color="#0284c7", lw=2.5, alpha=0.88, label="Exact Schrodinger PDE (45.9% trans.)")
    ax.plot(tb, vb["q_nn"], "--", color="#16a34a", lw=2.1, label="Quartic-spring QuantumNN (0.288)")
    ax.set_xlabel("Time t", fontsize=9)
    ax.set_ylabel("Wavepacket center <x>(t)", fontsize=9)
    ax.set_title("Sub-barrier wavepacket centroid crossing", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    ax = axes[1, 1]
    style_ax(ax, "d")
    bm = r6["benchmarks_rmse"]
    q_tasks = ["Sub-Barrier\nCentroid", "Coulomb\nCollapse", "Morse\nZero-Point", "Double-Well\nCentroid"]
    xq = np.arange(4)
    cl_v = [bm["barrier_tunneling"]["newton"], bm["coulomb_stabilization"]["classical_cloud"], bm["morse_zero_point"]["newton"], bm["double_well"]["newton"]]
    hm_v = [bm["barrier_tunneling"]["harmonic_nn"], bm["coulomb_stabilization"]["harmonic_nn"], bm["morse_zero_point"]["harmonic_nn"], bm["double_well"]["harmonic_nn"]]
    qn_v = [bm["barrier_tunneling"]["quantum_nn"], bm["coulomb_stabilization"]["quantum_nn"], bm["morse_zero_point"]["quantum_nn"], bm["double_well"]["quantum_nn"]]
    wb = 0.25
    ax.bar(xq - wb, cl_v, width=wb, color="#94a3b8", label="Classical (hbar = 0)")
    ax.bar(xq, hm_v, width=wb, color="#f59e0b", label="Harmonic-spring NN")
    ax.bar(xq + wb, qn_v, width=wb, color="#16a34a", label="Quartic-spring QuantumNN")
    ax.set_xticks(xq)
    ax.set_xticklabels(q_tasks, fontsize=8.3)
    ax.set_ylabel("Zero-shot RMSE vs exact TDSE", fontsize=9)
    ax.set_title("Zero-shot accuracy across unseen quantum systems", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_quantum_tdse.png"), facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated Figures 1 to 3 in figures/ successfully.")
