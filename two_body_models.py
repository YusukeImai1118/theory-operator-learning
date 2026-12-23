"""
2-Body Functional Lagrangian Relativity Converter Neural Networks.

Tests what inputs & training potentials are required for a Neural Network to learn a UNIVERSAL
2-particle Lagrangian transformation V(r) |-> L_rel(x1, x2, v1, v2; [V], s):

  L_theta = K_theta(m1, v1) + K_theta(m2, v2) - V(r) - dV_static_theta(J[V], s)
            + 0.5 * Phi1_theta(J[V], s) * (v1^2 + v2^2)
            +       Phi2_theta(J[V], s) * (v1 . v2)
            +       Phi3_theta(J[V], s) * (v1 . n)(v2 . n)
            + 0.5 * Phi4_theta(J[V], s) * ((v1 . n)^2 + (v2 . n)^2)

By Weyl's invariant theorem, {v1^2+v2^2, v1.v2, (v1.n)(v2.n), (v1.n)^2+(v2.n)^2} is the COMPLETE
basis of SO(2) x Z2(swap) x Z2(time-reversal) quadratic velocity invariants.
Nothing about c, Darwin, EIH, or which Phi_k are zero/nonzero is hardcoded:
  - At Epoch 0, K_theta(m, v) = 0.5 * m * |v|^2 and Phi_{1..4} = 0, dV_static = 0 (Pure Newtonian 2-Body!).
  - Supports:
      * use_derivative_jet=False: NN sees ONLY scalar V(r) (fails across different r*V'/V shapes!)
      * use_derivative_jet=True:  NN sees 1-jet J[V] = (V(r), r*V'(r))
      * spin_conditioned=True:    NN also takes mediating field spin label s in {0, 1, 2}
"""

from __future__ import annotations
import torch
import torch.nn as nn
from typing import Callable, Tuple


class SmoothNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoBodyLagrangianConverterNN(nn.Module):
    def __init__(
        self,
        use_derivative_jet: bool = True,
        spin_conditioned: bool = False,
        learn_static_self_energy: bool = False,
        hidden: int = 64,
    ):
        super().__init__()
        self.use_derivative_jet = use_derivative_jet
        self.spin_conditioned = spin_conditioned
        self.learn_static_self_energy = learn_static_self_energy

        # Single-particle kinetic energy network K_theta(v) = 0.5*|v|^2 + delta_K(|v|^2 or v)
        # Takes 2D velocity vector v in R^2 directly (no SO(2) or sqrt(1-v^2) hardcoded!)
        self.delta_K_net = SmoothNet(in_dim=2, hidden=hidden, out_dim=1)

        jet_dim = 2 if use_derivative_jet else 1
        # By Euler's Homogeneous Differentiability Theorem:
        # Any 1-boson operator Phi_{1..4}(J) that is BOTH coupling-scale homogeneous Phi(lambda*J) = lambda*Phi(J)
        # (no blow-up at deep pericenter |V| -> large) AND C^1-smooth at free-particle infinity J = (0, 0)
        # (no 1/||J|| conical cusp blow-up as Yukawa V(r) -> 0) is uniquely a smooth linear jet operator W(s) * J,
        # while 2-boson static self-energy O(V^2) is uniquely a smooth quadratic jet form J^T Q(s) J!
        # Meanwhile, single-particle kinetic K_theta(v) is an unconstrained deep MLP learning all orders in v/c.
        # All weights initialize at 0 (pure Newtonian 2-body mechanics at Epoch 0; zero relativistic hardcoding).
        self.out_terms = 5 if learn_static_self_energy else 4
        if spin_conditioned:
            self.W_spin = nn.Parameter(torch.zeros(3, jet_dim, 4))
            if learn_static_self_energy:
                # 2-boson static self-energy depends strictly on V(r)^2: dV_stat = 0.5 * q_s * V(r)^2
                self.q_spin = nn.Parameter(torch.zeros(3))
        else:
            self.W_single = nn.Parameter(torch.zeros(jet_dim, 4))
            if learn_static_self_energy:
                self.q_single = nn.Parameter(torch.zeros(1))

    def kinetic_per_unit_mass(self, v: torch.Tensor) -> torch.Tensor:
        """
        Returns scalar kinetic Lagrangian per unit mass K_theta(v).
        Exact Newtonian low-velocity rest-mass gauge: K(0)=0, grad K(0)=0, grad^2 K(0)=I_2,
        since for ANY speed of light c, mc^2(1 - sqrt(1 - v^2/c^2)) = 0.5*m*v^2 + O(v^4 / c^2).
        """
        dk = 0.5 * (self.delta_K_net(v) + self.delta_K_net(-v))
        v4 = torch.sum(v ** 2, dim=-1, keepdim=True) ** 2
        return (0.5 * torch.sum(v ** 2, dim=-1, keepdim=True) + v4 * dk).squeeze(-1)

    def kinetic_hessian(self, m: float, v: torch.Tensor, need_graph: bool) -> torch.Tensor:
        """Computes m * grad_v^2 K_theta(v) of shape (B, 2, 2)."""
        with torch.enable_grad():
            v_req = v if (need_graph and v.requires_grad) else v.detach().requires_grad_(True)
            K_val = self.kinetic_per_unit_mass(v_req)
            grad_K = torch.autograd.grad(K_val.sum(), v_req, create_graph=True)[0]
            row0 = torch.autograd.grad(grad_K[:, 0].sum(), v_req, create_graph=need_graph, retain_graph=True)[0]
            row1 = torch.autograd.grad(grad_K[:, 1].sum(), v_req, create_graph=need_graph)[0]
            hess = m * torch.stack([row0, row1], dim=1)
        return hess if need_graph else hess.detach()

    def interaction_potentials(
        self, V: torch.Tensor, r_dV: torch.Tensor, spin_idx: int = 1
    ) -> torch.Tensor:
        """
        Evaluates smooth scale-covariant 1-jet operator Phi(V, r*V', s):
          Phi_{1..4}(J, s) = J @ W(s)               [C^infty at (0,0) AND exact degree-1 scale covariant]
          dV_stat(J, s)    = 0.5 * J^T Q_sym(s) J   [C^infty at (0,0) AND exact degree-2 O(V^2)]
        """
        jet = torch.stack([V, r_dV], dim=-1) if self.use_derivative_jet else V.unsqueeze(-1)
        W = self.W_spin[spin_idx] if self.spin_conditioned else self.W_single
        vel_phis = jet @ W  # (B, 4)
        if not self.learn_static_self_energy:
            return vel_phis

        q_val = self.q_spin[spin_idx] if self.spin_conditioned else self.q_single[0]
        dV_stat = 0.5 * q_val * (V.unsqueeze(-1) ** 2)  # (B, 1)
        return torch.cat([vel_phis, dV_stat], dim=-1)

    def acceleration(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        v1: torch.Tensor,
        v2: torch.Tensor,
        pot_jet_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        spin_idx: int = 1,
        m1: float = 1.0,
        m2: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Solves exact coupled 4x4 Euler-Lagrange equations for (a1, a2).
        pot_jet_fn(r) returns (V(r), dV/dr(r), d2V/dr2(r)) of shape (B,).
        """
        need_graph = torch.is_grad_enabled() and self.training
        B_sz = x1.shape[0]
        I2 = torch.eye(2, dtype=x1.dtype, device=x1.device).unsqueeze(0).expand(B_sz, 2, 2)

        r_vec = x1 - x2  # (B, 2)
        r = torch.sqrt(torch.sum(r_vec ** 2, dim=-1) + 1e-12)  # (B,)
        n = r_vec / r.unsqueeze(-1)  # (B, 2)

        V, dV, ddV = pot_jet_fn(r)
        r_dV = r * dV
        dr_dV_dr = dV + r * ddV  # d/dr (r * V'(r))

        jet = torch.stack([V, r_dV], dim=-1) if self.use_derivative_jet else V.unsqueeze(-1)
        djet_dr = torch.stack([dV, dr_dV_dr], dim=-1) if self.use_derivative_jet else dV.unsqueeze(-1)
        W = self.W_spin[spin_idx] if self.spin_conditioned else self.W_single

        vel_phis = jet @ W          # (B, 4)
        dvel_phis = djet_dr @ W     # (B, 4)

        phi1, phi2, phi3, phi4 = vel_phis[:, 0], vel_phis[:, 1], vel_phis[:, 2], vel_phis[:, 3]
        dphi1, dphi2, dphi3, dphi4 = dvel_phis[:, 0], dvel_phis[:, 1], dvel_phis[:, 2], dvel_phis[:, 3]

        if self.learn_static_self_energy:
            q_val = self.q_spin[spin_idx] if self.spin_conditioned else self.q_single[0]
            ddV_stat = q_val * V * dV
        else:
            ddV_stat = torch.zeros_like(dV)

        # Kinetic Hessians (B, 2, 2) computed in a single batched pass over [v1; v2]
        need_kin_graph = need_graph and any(p.requires_grad for p in self.delta_K_net.parameters())
        v_both = torch.cat([v1, v2], dim=0)
        K_both = self.kinetic_hessian(1.0, v_both, need_graph=need_kin_graph)
        K1_hess = m1 * K_both[:B_sz]
        K2_hess = m2 * K_both[B_sz:]

        nnT = n.unsqueeze(-1) * n.unsqueeze(-2)  # (B, 2, 2)

        C_int = phi1.view(-1, 1, 1) * I2 + phi4.view(-1, 1, 1) * nnT
        B_mat = phi2.view(-1, 1, 1) * I2 + phi3.view(-1, 1, 1) * nnT

        M11 = K1_hess + C_int
        M22 = K2_hess + C_int
        top = torch.cat([M11, B_mat], dim=-1)
        bot = torch.cat([B_mat, M22], dim=-1)
        M = torch.cat([top, bot], dim=-2)  # (B, 4, 4)
        eye4 = torch.eye(4, dtype=x1.dtype, device=x1.device).unsqueeze(0)
        M_reg = M + 1e-6 * eye4

        v12 = v1 - v2
        r_dot = torch.sum(n * v12, dim=-1)  # (B,)
        n_dot = (v12 - r_dot.unsqueeze(-1) * n) / r.unsqueeze(-1)  # (B, 2)
        sym_ndot_n = n_dot.unsqueeze(-1) * n.unsqueeze(-2) + n.unsqueeze(-1) * n_dot.unsqueeze(-2)

        C_dot = (dphi1 * r_dot).view(-1, 1, 1) * I2 + (dphi4 * r_dot).view(-1, 1, 1) * nnT + phi4.view(-1, 1, 1) * sym_ndot_n
        B_dot = (dphi2 * r_dot).view(-1, 1, 1) * I2 + (dphi3 * r_dot).view(-1, 1, 1) * nnT + phi3.view(-1, 1, 1) * sym_ndot_n

        v1_sq = torch.sum(v1 ** 2, dim=-1)
        v2_sq = torch.sum(v2 ** 2, dim=-1)
        v1_v2 = torch.sum(v1 * v2, dim=-1)
        v1_n = torch.sum(v1 * n, dim=-1)
        v2_n = torch.sum(v2 * n, dim=-1)
        v1_perp = v1 - v1_n.unsqueeze(-1) * n
        v2_perp = v2 - v2_n.unsqueeze(-1) * n

        radial_coeff = (
            -dV
            - ddV_stat
            + 0.5 * dphi1 * (v1_sq + v2_sq)
            + dphi2 * v1_v2
            + dphi3 * v1_n * v2_n
            + 0.5 * dphi4 * (v1_n ** 2 + v2_n ** 2)
        )
        grad_r_L = (
            radial_coeff.unsqueeze(-1) * n
            + (phi3 / r).unsqueeze(-1) * (v2_n.unsqueeze(-1) * v1_perp + v1_n.unsqueeze(-1) * v2_perp)
            + (phi4 / r).unsqueeze(-1) * (v1_n.unsqueeze(-1) * v1_perp + v2_n.unsqueeze(-1) * v2_perp)
        )

        C_dot_v1 = torch.bmm(C_dot, v1.unsqueeze(-1)).squeeze(-1)
        B_dot_v2 = torch.bmm(B_dot, v2.unsqueeze(-1)).squeeze(-1)
        C_dot_v2 = torch.bmm(C_dot, v2.unsqueeze(-1)).squeeze(-1)
        B_dot_v1 = torch.bmm(B_dot, v1.unsqueeze(-1)).squeeze(-1)

        rhs1 = grad_r_L - C_dot_v1 - B_dot_v2
        rhs2 = -grad_r_L - C_dot_v2 - B_dot_v1
        rhs = torch.cat([rhs1, rhs2], dim=-1)  # (B, 4)

        acc = torch.linalg.solve(M_reg, rhs.unsqueeze(-1)).squeeze(-1)
        return acc[:, :2], acc[:, 2:]


def rk2_step_2body(
    model: TwoBodyLagrangianConverterNN,
    x1: torch.Tensor,
    x2: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    dt: float,
    pot_jet_fn: Callable,
    spin_idx: int = 1,
    m1: float = 1.0,
    m2: float = 1.0,
):
    a1, a2 = model.acceleration(x1, x2, v1, v2, pot_jet_fn, spin_idx=spin_idx, m1=m1, m2=m2)
    x1m = x1 + 0.5 * dt * v1
    x2m = x2 + 0.5 * dt * v2
    v1m = v1 + 0.5 * dt * a1
    v2m = v2 + 0.5 * dt * a2
    a1m, a2m = model.acceleration(x1m, x2m, v1m, v2m, pot_jet_fn, spin_idx=spin_idx, m1=m1, m2=m2)
    return x1 + dt * v1m, x2 + dt * v2m, v1 + dt * a1m, v2 + dt * a2m


def rk4_step_2body(
    model: TwoBodyLagrangianConverterNN,
    x1: torch.Tensor,
    x2: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    dt: float,
    pot_jet_fn: Callable,
    spin_idx: int = 1,
    m1: float = 1.0,
    m2: float = 1.0,
):
    a1_1, a2_1 = model.acceleration(x1, x2, v1, v2, pot_jet_fn, spin_idx=spin_idx, m1=m1, m2=m2)
    x1_2, x2_2 = x1 + 0.5 * dt * v1, x2 + 0.5 * dt * v2
    v1_2, v2_2 = v1 + 0.5 * dt * a1_1, v2 + 0.5 * dt * a2_1

    a1_2, a2_2 = model.acceleration(x1_2, x2_2, v1_2, v2_2, pot_jet_fn, spin_idx=spin_idx, m1=m1, m2=m2)
    x1_3, x2_3 = x1 + 0.5 * dt * v1_2, x2 + 0.5 * dt * v2_2
    v1_3, v2_3 = v1 + 0.5 * dt * a1_2, v2 + 0.5 * dt * a2_2

    a1_3, a2_3 = model.acceleration(x1_3, x2_3, v1_3, v2_3, pot_jet_fn, spin_idx=spin_idx, m1=m1, m2=m2)
    x1_4, x2_4 = x1 + dt * v1_3, x2 + dt * v2_3
    v1_4, v2_4 = v1 + dt * a1_3, v2 + dt * a2_3

    a1_4, a2_4 = model.acceleration(x1_4, x2_4, v1_4, v2_4, pot_jet_fn, spin_idx=spin_idx, m1=m1, m2=m2)

    nx1 = x1 + (dt / 6.0) * (v1 + 2 * v1_2 + 2 * v1_3 + v1_4)
    nx2 = x2 + (dt / 6.0) * (v2 + 2 * v2_2 + 2 * v2_3 + v2_4)
    nv1 = v1 + (dt / 6.0) * (a1_1 + 2 * a1_2 + 2 * a1_3 + a1_4)
    nv2 = v2 + (dt / 6.0) * (a2_1 + 2 * a2_2 + 2 * a2_3 + a2_4)
    return nx1, nx2, nv1, nv2


def rollout_2body(
    model: TwoBodyLagrangianConverterNN,
    x1_0: torch.Tensor,
    x2_0: torch.Tensor,
    v1_0: torch.Tensor,
    v2_0: torch.Tensor,
    dt: float,
    n_steps: int,
    pot_jet_fn: Callable,
    spin_idx: int = 1,
    m1: float = 1.0,
    m2: float = 1.0,
    substeps: int = 2,
):
    model.eval()
    x1s, x2s, v1s, v2s = [x1_0], [x2_0], [v1_0], [v2_0]
    x1, x2, v1, v2 = x1_0, x2_0, v1_0, v2_0
    sub_dt = dt / substeps
    with torch.no_grad():
        for _ in range(n_steps):
            for _ in range(substeps):
                x1, x2, v1, v2 = rk4_step_2body(model, x1, x2, v1, v2, sub_dt, pot_jet_fn, spin_idx=spin_idx, m1=m1, m2=m2)
            x1s.append(x1)
            x2s.append(x2)
            v1s.append(v1)
            v2s.append(v2)
    return (
        torch.stack(x1s, dim=1),
        torch.stack(x2s, dim=1),
        torch.stack(v1s, dim=1),
        torch.stack(v2s, dim=1),
    )
