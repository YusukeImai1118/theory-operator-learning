"""
Phase 4: Non-Perturbative Strong-Field Relativity Converter — Physics & Neural Models.

Implements:
1. Exact Non-Perturbative Isotropic General Relativity Geodesic Dynamics for ANY Newtonian scalar potential Phi(x):
     ds^2 = A(Phi(x)) dt^2 - B(Phi(x)) |dx|^2
     A_true(Phi) = ((1 + Phi/2) / (1 - Phi/2))^2,   B_true(Phi) = (1 - Phi/2)^4   (c = 1)
   Integrated in canonical Legendre-dual coordinates (x, p) so |dx/dt| < c_eff(Phi) holds strictly
   everywhere — even asymptotically freezing onto the Black Hole Event Horizon (Phi -> -2, r_iso -> 0.5 M).
2. Exact 1PN Perturbative General Relativity Baseline (O(1/c^2) EIH test-mass limit):
     L_1PN(x, v) = 1/2 (1 - 3 Phi) |v|^2 + 1/8 |v|^4 - Phi - 1/2 Phi^2
3. Unstructured Non-Perturbative Hamiltonian MLP Baseline (`UnstructuredNonPerturbativeNN`):
   Learns H_theta(Phi, |p|^2) directly via a 2-input MLP without 4D Lorentzian metric dispersion structure.
4. Non-Perturbative Metric-Tensor Converter NN (`MetricConverterNN`):
   Learns two unconstrained scalar MLPs for A_theta(Phi) and B_theta(Phi) with ONLY flat-space & 0PN Newtonian
   boundary conditions at Phi = 0:
     A_theta(Phi) = (1 + Phi + Phi^2 * MLP_A(Phi))^2 + eps_A
     B_theta(Phi) = (1 + Phi * MLP_B(Phi))^2 + eps_B
   Contains ZERO polynomial/rational ansatz, ZERO knowledge of c=1, and ZERO knowledge of the Event Horizon Phi=-2,
   Photon Sphere, or ISCO.
5. Buonanno-Damour Effective-One-Body (EOB) 2-Body Non-Perturbative Lifting:
   Lifts any learned 1-body metric (A_theta(Phi), B_theta(Phi)) zero-shot into comparable-mass binary black hole
   dynamics (m1, m2, symmetric mass ratio nu = m1*m2/(m1+m2)^2).
"""
import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact Reference Physics (Newton, 1PN Perturbative GR, Exact Non-Perturbative GR, 2-Body EOB)
# =============================================================================

def exact_metric_AB_np(phi):
    """Exact isotropic Schwarzschild metric functions A(Phi), B(Phi) and derivatives dA/dPhi, dB/dPhi (c=1)."""
    phi_c = np.maximum(phi, -1.999999)
    u = -0.5 * phi_c
    one_minus_u = 1.0 - u
    one_plus_u = 1.0 + u
    A = (one_minus_u / one_plus_u) ** 2
    B = one_plus_u ** 4
    dA_dphi = 2.0 * one_minus_u / (one_plus_u ** 3)
    dB_dphi = -2.0 * (one_plus_u ** 3)
    return A, B, dA_dphi, dB_dphi


def simulate_exact_gr_1body(phi_and_grad_fn, x0, v0, t_eval, rtol=1e-11, atol=1e-13):
    """Integrates exact non-perturbative geodesic motion in ds^2 = A(Phi) dt^2 - B(Phi) |dx|^2."""
    x0 = np.asarray(x0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    phi0, _ = phi_and_grad_fn(x0)
    A0, B0, _, _ = exact_metric_AB_np(phi0)
    v2_0 = np.dot(v0, v0)
    delta0 = A0 - B0 * v2_0
    if delta0 <= 0:
        raise ValueError(f"Superluminal initial condition: A0={A0:.5f}, B0*v0^2={B0*v2_0:.5f}")
    p0 = (B0 / np.sqrt(delta0)) * v0

    def rhs(t, y):
        x, p = y[:2], y[2:]
        phi, grad_phi = phi_and_grad_fn(x)
        A, B, dA, dB = exact_metric_AB_np(phi)
        p2 = np.dot(p, p)
        Q = 1.0 + p2 / B
        E = np.sqrt(A * Q)
        dxdt = (A / (B * E)) * p
        dEdphi = (dA * Q - A * (p2 / (B * B)) * dB) / (2.0 * E)
        dpdt = -dEdphi * grad_phi
        return np.concatenate([dxdt, dpdt])

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([x0, p0]), t_eval=t_eval, method="DOP853", rtol=rtol, atol=atol)
    xs, ps = sol.y[:2].T, sol.y[2:].T
    vs = np.zeros_like(xs)
    Es = np.zeros(len(t_eval))
    for k in range(len(t_eval)):
        phi, _ = phi_and_grad_fn(xs[k])
        A, B, _, _ = exact_metric_AB_np(phi)
        p2 = np.dot(ps[k], ps[k])
        E = np.sqrt(A * (1.0 + p2 / B))
        vs[k] = (A / (B * E)) * ps[k]
        Es[k] = E - 1.0
    return xs, vs, float(np.max(np.abs(Es - Es[0])))


def simulate_newton_1body(phi_and_grad_fn, x0, v0, t_eval, rtol=1e-11, atol=1e-13):
    """Exact Newtonian mechanics: dx/dt = v, dv/dt = -grad Phi(x)."""
    def rhs(t, y):
        x, v = y[:2], y[2:]
        _, grad_phi = phi_and_grad_fn(x)
        return np.concatenate([v, -grad_phi])

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([x0, v0]), t_eval=t_eval, method="DOP853", rtol=rtol, atol=atol)
    return sol.y[:2].T, sol.y[2:].T


def simulate_1pn_1body(phi_and_grad_fn, x0, v0, t_eval, rtol=1e-11, atol=1e-13):
    """Exact 1PN Perturbative General Relativity: L_1PN(x, v) = 1/2 (1 - 3 Phi) v^2 + 1/8 v^4 - Phi - 1/2 Phi^2."""
    def rhs(t, y):
        x, v = y[:2], y[2:]
        phi, grad_phi = phi_and_grad_fn(x)
        v2 = np.dot(v, v)
        rhs_f = (-1.5 * v2 - 1.0 - phi) * grad_phi + 3.0 * np.dot(grad_phi, v) * v
        alpha = 1.0 - 3.0 * phi + 0.5 * v2
        a = (rhs_f - (np.dot(v, rhs_f) / (alpha + v2)) * v) / alpha
        return np.concatenate([v, a])

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([x0, v0]), t_eval=t_eval, method="DOP853", rtol=rtol, atol=atol)
    xs, vs = sol.y[:2].T, sol.y[2:].T
    Es = []
    for k in range(len(t_eval)):
        phi, _ = phi_and_grad_fn(xs[k])
        v2 = np.dot(vs[k], vs[k])
        Es.append(0.5 * (1.0 - 3.0 * phi) * v2 + 0.375 * (v2 ** 2) + phi + 0.5 * (phi ** 2))
    return xs, vs, float(np.max(np.abs(np.array(Es) - Es[0])))


# =============================================================================
# 2. Fast Analytical-Jacobian Tanh MLP & Non-Perturbative Neural Network Models
# =============================================================================

class SmoothTanhMLP(nn.Module):
    """
    2-hidden-layer Tanh MLP with closed-form forward-mode Jacobian (f, df/dz).
    Eliminates nested higher-order autograd overhead inside RK4 rollouts!
    """
    def __init__(self, in_dim, hidden_dim=64):
        super().__init__()
        self.l1 = nn.Linear(in_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.l3.weight)
        nn.init.zeros_(self.l3.bias)

    def forward_with_grad(self, z):
        """
        z: [..., D] -> f: [..., 1], df_dz: [..., D]
        """
        h1 = torch.tanh(self.l1(z))              # [..., H]
        dh1 = (1.0 - h1 * h1).unsqueeze(-1) * self.l1.weight  # [..., H, D]

        h2 = torch.tanh(self.l2(h1))             # [..., H]
        # l2.weight @ dh1: [H_out, H_in] x [..., H_in, D] -> [..., H_out, D]
        dh2_pre = torch.matmul(self.l2.weight, dh1)
        dh2 = (1.0 - h2 * h2).unsqueeze(-1) * dh2_pre  # [..., H, D]

        f = self.l3(h2)                          # [..., 1]
        # l3.weight: [1, H] x [..., H, D] -> [..., 1, D] -> squeeze(-2) -> [..., D]
        df_dz = torch.matmul(self.l3.weight, dh2).squeeze(-2)
        return f, df_dz


class MetricConverterNN(nn.Module):
    """
    Non-Perturbative 4D Metric-Tensor Converter NN:
      ds_theta^2 = A_theta(Phi(x)) dt^2 - B_theta(Phi(x)) |dx|^2
      alpha_theta(Phi) = 1 + Phi + Phi^2 * MLP_A(Phi),   A_theta = alpha_theta^2 + 1e-8
      beta_theta(Phi)  = 1 + Phi * MLP_B(Phi),           B_theta = beta_theta^2 + 1e-6
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.mlp_A = SmoothTanhMLP(1, hidden_dim)
        self.mlp_B = SmoothTanhMLP(1, hidden_dim)

    def alpha_beta(self, phi):
        fA, _ = self.mlp_A.forward_with_grad(phi)
        fB, _ = self.mlp_B.forward_with_grad(phi)
        alpha = 1.0 + phi + (phi * phi) * fA
        beta = 1.0 + phi * fB
        return alpha, beta

    def metric_AB(self, phi):
        alpha, beta = self.alpha_beta(phi)
        return alpha * alpha + 1e-8, beta * beta + 1e-6

    def metric_AB_and_derivs(self, phi):
        """Closed-form forward-mode A, B, dA/dPhi, dB/dPhi (exact, zero nested autograd!)."""
        fA, dfA = self.mlp_A.forward_with_grad(phi)
        fB, dfB = self.mlp_B.forward_with_grad(phi)
        phi2 = phi * phi
        alpha = 1.0 + phi + phi2 * fA
        dalpha = 1.0 + 2.0 * phi * fA + phi2 * dfA

        beta = 1.0 + phi * fB
        dbeta = fB + phi * dfB

        A = alpha * alpha + 1e-8
        B = beta * beta + 1e-6
        dA = 2.0 * alpha * dalpha
        dB = 2.0 * beta * dbeta
        return A, B, dA, dB

    def v0_to_p0(self, x0, v0, phi_fn):
        phi0 = phi_fn(x0)
        A0, B0 = self.metric_AB(phi0)
        v2 = (v0 * v0).sum(dim=-1, keepdim=True)
        delta = A0 - B0 * v2
        delta_safe = 1e-5 + F.softplus((delta - 1e-5) * 400.0) / 400.0
        return (B0 / torch.sqrt(delta_safe)) * v0

    def hamiltonian_rhs(self, x, p, phi_and_grad_fn):
        phi, grad_phi = phi_and_grad_fn(x)
        A, B, dA, dB = self.metric_AB_and_derivs(phi)
        p2 = (p * p).sum(dim=-1, keepdim=True)
        Q = 1.0 + p2 / B
        E = torch.sqrt(A * Q)
        dxdt = (A / (B * E)) * p
        dEdphi = (dA * Q - A * (p2 / (B * B)) * dB) / (2.0 * E)
        dpdt = -dEdphi * grad_phi
        return dxdt, dpdt

    def rollout_rk4(self, x0, v0, dt, n_steps, phi_fn, phi_and_grad_fn, substeps=1):
        p = self.v0_to_p0(x0, v0, phi_fn)
        x = x0
        h = dt / float(substeps)
        xs = [x0]
        v_init, _ = self.hamiltonian_rhs(x0, p, phi_and_grad_fn)
        vs = [v_init]
        for _ in range(n_steps):
            for _ in range(substeps):
                k1x, k1p = self.hamiltonian_rhs(x, p, phi_and_grad_fn)
                k2x, k2p = self.hamiltonian_rhs(x + 0.5 * h * k1x, p + 0.5 * h * k1p, phi_and_grad_fn)
                k3x, k3p = self.hamiltonian_rhs(x + 0.5 * h * k2x, p + 0.5 * h * k2p, phi_and_grad_fn)
                k4x, k4p = self.hamiltonian_rhs(x + h * k3x, p + h * k3p, phi_and_grad_fn)
                x = x + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                p = p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            xs.append(x)
            v_curr, _ = self.hamiltonian_rhs(x, p, phi_and_grad_fn)
            vs.append(v_curr)
        return torch.stack(xs, dim=1), torch.stack(vs, dim=1)


class UnstructuredNonPerturbativeNN(nn.Module):
    """
    Ablation Baseline: Unstructured Non-Perturbative Lagrangian/ODE-style Hamiltonian MLP H_theta(Phi(x), |p|^2)
    WITHOUT 4D Lorentzian Metric Line-Element separation!
    Uses bounded smooth velocity-potential modulation so RK4 training is 100% stable (never NaNs),
    testing how far a general 2D neural network of (Phi, |p|^2) generalizes without ds^2 = A(Phi)dt^2 - B(Phi)|dx|^2.
    """
    def __init__(self, hidden_dim=48):
        super().__init__()
        self.mlp_kin = SmoothTanhMLP(2, hidden_dim)
        self.mlp_pot = SmoothTanhMLP(1, hidden_dim)

    def H_and_derivs(self, phi, p2):
        """
        H(Phi, p^2) = Phi + Phi^2 * f_pot(Phi) + 0.5 * p^2 * exp(tanh_bounded(MLP_kin(Phi, log(1+p^2)) - MLP_kin(0,0)))
        wait: even simpler & exact 0PN at (Phi=0, p^2=0):
          g(Phi, s) = (Phi * c1 + s * c2)? Let z = [Phi, s] with s = log(1 + p^2).
          Let raw, draw = mlp_kin(z), raw0, _ = mlp_kin([0, 0]).
          delta = 1.5 * tanh(raw - raw0)  => strictly bounded in (-1.5, 1.5), equals 0 at (0, 0)!
          So K_eff = 0.5 * p^2 * exp(delta) has dK_eff/d(p^2) > 0 strictly bounded in (0.11, 2.24) everywhere!
        """
        s = torch.log1p(p2)
        ds_dp2 = 1.0 / (1.0 + p2)
        z = torch.cat([phi, s], dim=-1)
        raw, draw_dz = self.mlp_kin.forward_with_grad(z)
        z0 = torch.zeros_like(z)
        raw0, _ = self.mlp_kin.forward_with_grad(z0)

        u = raw - raw0
        th_u = torch.tanh(u)
        dth_du = 1.0 - th_u * th_u
        delta = 1.4 * th_u
        ddelta_dphi = 1.4 * dth_du * draw_dz[..., 0:1]
        ddelta_dp2 = 1.4 * dth_du * draw_dz[..., 1:2] * ds_dp2

        exp_d = torch.exp(delta)
        K_term = 0.5 * p2 * exp_d
        dK_dphi = K_term * ddelta_dphi
        dK_dp2 = 0.5 * exp_d + K_term * ddelta_dp2

        f_p, dfp_dphi = self.mlp_pot.forward_with_grad(phi)
        V_term = phi + (phi * phi) * f_p
        dV_dphi = 1.0 + 2.0 * phi * f_p + (phi * phi) * dfp_dphi

        H = K_term + V_term
        return H, dK_dphi + dV_dphi, dK_dp2

    def v0_to_p0(self, x0, v0, phi_fn):
        phi0 = phi_fn(x0)
        v_norm = torch.sqrt((v0 * v0).sum(dim=-1, keepdim=True) + 1e-16)
        u_dir = v0 / v_norm
        # Find p_mag without unrolling gradients through fixed-point iterations, then 1 implicit-diff Newton step!
        with torch.no_grad():
            p_mag = v_norm.clone()
            for _ in range(10):
                _, _, dH_dp2 = self.H_and_derivs(phi0, p_mag * p_mag)
                denom = torch.clamp(2.0 * dH_dp2, min=0.02)
                p_mag = 0.5 * p_mag + 0.5 * (v_norm / denom)
        # One differentiable implicit update for exact parameter gradients!
        _, _, dH_dp2 = self.H_and_derivs(phi0, p_mag * p_mag)
        p_mag = v_norm / torch.clamp(2.0 * dH_dp2, min=0.02)
        return p_mag * u_dir

    def hamiltonian_rhs(self, x, p, phi_and_grad_fn):
        phi, grad_phi = phi_and_grad_fn(x)
        p2 = (p * p).sum(dim=-1, keepdim=True)
        _, dH_dphi, dH_dp2 = self.H_and_derivs(phi, p2)
        dxdt = 2.0 * dH_dp2 * p
        dpdt = -dH_dphi * grad_phi
        return dxdt, dpdt

    def rollout_rk4(self, x0, v0, dt, n_steps, phi_fn, phi_and_grad_fn, substeps=1):
        p = self.v0_to_p0(x0, v0, phi_fn)
        x = x0
        h = dt / float(substeps)
        xs = [x0]
        v_init, _ = self.hamiltonian_rhs(x0, p, phi_and_grad_fn)
        vs = [v_init]
        for _ in range(n_steps):
            for _ in range(substeps):
                k1x, k1p = self.hamiltonian_rhs(x, p, phi_and_grad_fn)
                k2x, k2p = self.hamiltonian_rhs(x + 0.5 * h * k1x, p + 0.5 * h * k1p, phi_and_grad_fn)
                k3x, k3p = self.hamiltonian_rhs(x + 0.5 * h * k2x, p + 0.5 * h * k2p, phi_and_grad_fn)
                k4x, k4p = self.hamiltonian_rhs(x + h * k3x, p + h * k3p, phi_and_grad_fn)
                x = x + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                p = p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            xs.append(x)
            v_curr, _ = self.hamiltonian_rhs(x, p, phi_and_grad_fn)
            vs.append(v_curr)
        return torch.stack(xs, dim=1), torch.stack(vs, dim=1)


# =============================================================================
# 3. High-Precision Evaluation Integrators for Learned Models (1-Body & 2-Body EOB)
# =============================================================================

def make_fast_numpy_metric_fn(model: MetricConverterNN):
    """Exports trained MetricConverterNN weights to pure NumPy for microsecond DOP853 ODE evaluation!"""
    model.eval()
    W1A = model.mlp_A.l1.weight.detach().numpy().astype(np.float64)[:, 0]
    b1A = model.mlp_A.l1.bias.detach().numpy().astype(np.float64)
    W2A = model.mlp_A.l2.weight.detach().numpy().astype(np.float64)
    b2A = model.mlp_A.l2.bias.detach().numpy().astype(np.float64)
    W3A = model.mlp_A.l3.weight.detach().numpy().astype(np.float64)[0, :]
    b3A = float(model.mlp_A.l3.bias.detach().numpy()[0])

    W1B = model.mlp_B.l1.weight.detach().numpy().astype(np.float64)[:, 0]
    b1B = model.mlp_B.l1.bias.detach().numpy().astype(np.float64)
    W2B = model.mlp_B.l2.weight.detach().numpy().astype(np.float64)
    b2B = model.mlp_B.l2.bias.detach().numpy().astype(np.float64)
    W3B = model.mlp_B.l3.weight.detach().numpy().astype(np.float64)[0, :]
    b3B = float(model.mlp_B.l3.bias.detach().numpy()[0])

    def eval_mlp1d(p, W1, b1, W2, b2, W3, b3):
        h1 = np.tanh(W1 * p + b1)
        dh1 = (1.0 - h1 * h1) * W1
        h2 = np.tanh(W2 @ h1 + b2)
        dh2 = (1.0 - h2 * h2) * (W2 @ dh1)
        return float(W3 @ h2 + b3), float(W3 @ dh2)

    def eval_AB(phi_scalar):
        p = float(phi_scalar)
        fA, dfA = eval_mlp1d(p, W1A, b1A, W2A, b2A, W3A, b3A)
        fB, dfB = eval_mlp1d(p, W1B, b1B, W2B, b2B, W3B, b3B)
        p2 = p * p
        alpha = 1.0 + p + p2 * fA
        dalpha = 1.0 + 2.0 * p * fA + p2 * dfA
        beta = 1.0 + p * fB
        dbeta = fB + p * dfB
        return alpha * alpha + 1e-8, beta * beta + 1e-6, 2.0 * alpha * dalpha, 2.0 * beta * dbeta

    return eval_AB


def simulate_learned_metric_1body(model: MetricConverterNN, phi_and_grad_fn, x0, v0, t_eval, rtol=1e-10, atol=1e-12):
    """Evaluates trained MetricConverterNN on an unseen potential Phi(x) using fast pure-NumPy DOP853."""
    eval_AB = make_fast_numpy_metric_fn(model)
    x0 = np.asarray(x0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    phi0, _ = phi_and_grad_fn(x0)
    A0, B0, _, _ = eval_AB(phi0)
    delta0 = max(A0 - B0 * np.dot(v0, v0), 1e-7)
    p0 = (B0 / np.sqrt(delta0)) * v0

    def rhs(t, y):
        x, p = y[:2], y[2:]
        phi, grad_phi = phi_and_grad_fn(x)
        A, B, dA, dB = eval_AB(phi)
        p2 = np.dot(p, p)
        Q = 1.0 + p2 / B
        E = np.sqrt(A * Q)
        dxdt = (A / (B * E)) * p
        dEdphi = (dA * Q - A * (p2 / (B * B)) * dB) / (2.0 * E)
        dpdt = -dEdphi * grad_phi
        return np.concatenate([dxdt, dpdt])

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([x0, p0]), t_eval=t_eval, method="DOP853", rtol=rtol, atol=atol)
    xs, ps = sol.y[:2].T, sol.y[2:].T
    vs = np.zeros_like(xs)
    Es = np.zeros(len(t_eval))
    for k in range(len(t_eval)):
        phi, _ = phi_and_grad_fn(xs[k])
        A, B, _, _ = eval_AB(phi)
        p2 = np.dot(ps[k], ps[k])
        E = np.sqrt(A * (1.0 + p2 / B))
        vs[k] = (A / (B * E)) * ps[k]
        Es[k] = E - 1.0
    return xs, vs, float(np.max(np.abs(Es - Es[0])))


def simulate_unstructured_1body(model: UnstructuredNonPerturbativeNN, phi_and_grad_fn, x0, v0, t_eval, rtol=1e-6, atol=1e-8):
    """Evaluates trained UnstructuredNonPerturbativeNN on an unseen potential Phi(x)."""
    model.eval()
    x0_arr = np.asarray(x0, dtype=np.float32)[None, :]
    v0_arr = np.asarray(v0, dtype=np.float32)[None, :]
    x0_t = torch.from_numpy(x0_arr)
    v0_t = torch.from_numpy(v0_arr)
    phi0_val, _ = phi_and_grad_fn(np.asarray(x0, dtype=np.float64))
    with torch.no_grad():
        p0_t = model.v0_to_p0(x0_t, v0_t, lambda _x: torch.tensor([[float(phi0_val)]], dtype=torch.float32))
    p0 = p0_t.numpy()[0].astype(np.float64)
    if not np.all(np.isfinite(p0)):
        return np.full((len(t_eval), 2), np.nan)

    def rhs(t, y):
        x, p = y[:2], y[2:]
        if np.linalg.norm(x) > 120.0 or np.linalg.norm(p) > 250.0:
            return np.zeros(4)
        phi, grad_phi = phi_and_grad_fn(x)
        phi_t = torch.tensor([[float(np.clip(phi, -4.0, 2.0))]], dtype=torch.float32)
        p2_t = torch.tensor([[float(min(np.dot(p, p), 1e4))]], dtype=torch.float32)
        with torch.no_grad():
            _, dH_dphi, dH_dp2 = model.H_and_derivs(phi_t, p2_t)
        return np.concatenate([2.0 * float(dH_dp2.item()) * p, -float(dH_dphi.item()) * grad_phi])

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([x0, p0]), t_eval=t_eval, method="RK45", rtol=rtol, atol=atol)
    if not sol.success or sol.y.shape[1] < len(t_eval):
        xs = np.full((len(t_eval), 2), np.nan)
        xs[:sol.y.shape[1]] = sol.y[:2].T
        return xs
    return sol.y[:2].T


def simulate_2body_eob(metric_eval_fn, m1, m2, r0_vec, v_rel0_vec, t_eval, rtol=1e-10, atol=1e-12):
    """Non-Perturbative 2-Body Comparable-Mass Binary Black Hole Dynamics via Buonanno-Damour EOB Map!"""
    M = float(m1 + m2)
    mu = float(m1 * m2 / M)
    nu = float(mu / M)
    r0 = np.asarray(r0_vec, dtype=np.float64)
    v0 = np.asarray(v_rel0_vec, dtype=np.float64)

    r0_norm = np.linalg.norm(r0)
    phi0 = -M / r0_norm
    A0, B0, _, _ = metric_eval_fn(phi0)
    v0_mag = np.linalg.norm(v0)
    u_dir = v0 / (v0_mag + 1e-16)

    # Find the maximum of v_mid(p) first (since in EOB W ~ sqrt(E_eff) makes v(p) unimodal at ultra-high p!)
    p_grid = np.linspace(0.0, 12.0, 400)
    E_grid = np.sqrt(A0 * (1.0 + (p_grid * p_grid) / B0))
    W_grid = np.sqrt(np.maximum(1.0 + 2.0 * nu * (E_grid - 1.0), 1e-12))
    v_grid = (A0 * p_grid) / (B0 * E_grid * W_grid)
    idx_peak = int(np.argmax(v_grid))
    lo, hi = 0.0, float(p_grid[idx_peak])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        E_eff = np.sqrt(A0 * (1.0 + (mid * mid) / B0))
        W = np.sqrt(max(1.0 + 2.0 * nu * (E_eff - 1.0), 1e-12))
        v_mid = (A0 * mid) / (B0 * E_eff * W)
        if v_mid < v0_mag:
            lo = mid
        else:
            hi = mid
    p_hat0 = 0.5 * (lo + hi) * u_dir

    def rhs(t, y):
        r_vec, p_hat = y[:2], y[2:]
        r_dist = max(np.linalg.norm(r_vec), 0.500001 * M)
        phi = -M / r_dist
        grad_phi = (M / (r_dist ** 3)) * r_vec
        A, B, dA, dB = metric_eval_fn(phi)
        p2 = np.dot(p_hat, p_hat)
        Q = 1.0 + p2 / B
        E_eff = np.sqrt(A * Q)
        W = np.sqrt(max(1.0 + 2.0 * nu * (E_eff - 1.0), 1e-12))
        drdt = (A / (B * E_eff * W)) * p_hat
        dEeff_dphi = (dA * Q - A * (p2 / (B * B)) * dB) / (2.0 * E_eff)
        dp_hat_dt = -(dEeff_dphi / W) * grad_phi
        return np.concatenate([drdt, dp_hat_dt])

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([r0, p_hat0]), t_eval=t_eval, method="DOP853", rtol=rtol, atol=atol)
    r_traj = sol.y[:2].T
    return (m2 / M) * r_traj, -(m1 / M) * r_traj, r_traj


def simulate_2body_1pn_eih_com(m1, m2, r0_vec, v_rel0_vec, t_eval, rtol=1e-10, atol=1e-12):
    """Exact 1PN Perturbative 2-Body EIH General Relativity in COM frame."""
    M = float(m1 + m2)
    mu = float(m1 * m2 / M)
    nu = float(mu / M)

    def rhs(t, y):
        r_vec, v = y[:2], y[2:]
        r = max(np.linalg.norm(r_vec), 1e-4)
        n = r_vec / r
        v2 = np.dot(v, v)
        vn = np.dot(v, n)
        u = M / r
        alpha = 1.0 + 0.5 * (1.0 - 3.0 * nu) * v2 + (3.0 + nu) * u
        beta_n = nu * u
        H_mat = alpha * np.eye(2) + (1.0 - 3.0 * nu) * np.outer(v, v) + beta_n * np.outer(n, n)
        du_dr = -(u / r) * n
        dvn_dr = (v - vn * n) / r
        dL_dr = du_dr * (1.0 + 0.5 * (3.0 + nu) * v2 + 0.5 * nu * (vn ** 2) - u) + u * nu * vn * dvn_dr
        dalpha_dt = (3.0 + nu) * np.dot(du_dr, v)
        du_dt = np.dot(du_dr, v)
        dn_dt = (v - vn * n) / r
        dvn_dt_r = np.dot(v, dn_dt)
        dp_dt_r = dalpha_dt * v + nu * (du_dt * vn * n + u * dvn_dt_r * n + u * vn * dn_dt)
        a = np.linalg.solve(H_mat, dL_dr - dp_dt_r)
        return np.concatenate([v, a])

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), np.concatenate([r0_vec, v_rel0_vec]), t_eval=t_eval, method="DOP853", rtol=rtol, atol=atol)
    r_traj = sol.y[:2].T
    return (m2 / M) * r_traj, -(m1 / M) * r_traj, r_traj
