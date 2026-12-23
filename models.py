"""
Three Neural Network Architectures for Converting Newtonian Mechanics to Relativity:
1. DirectTrajectoryNN: Sequence-to-Sequence (1D Conv + Self-Attention) mapping
   Newtonian trajectory (t, x_N(t), v_N(t)) -> Relativistic trajectory x_SR(t).
2. UnconstrainedODENN: Black-box state-space acceleration network a = MLP(v, F_Newton(x))
   integrated via Neural ODE / RK4, without Lagrangian/action structure.
3. LagrangianConverterNN: Universal Lagrangian Relativity Converter
   L_theta(x, v; V) = K_theta(v) - G_theta(v) * V(x)
   Initialized at pure Newtonian mechanics (K_0(v) = 0.5*|v|^2, G_0(v) = 1),
   solving Euler-Lagrange equations via exact automatic differentiation (Hessian & Jacobian).
"""

from __future__ import annotations
import torch
import torch.nn as nn
from typing import Callable, Tuple


class DirectTrajectoryNN(nn.Module):
    """
    Sequence-to-sequence trajectory converter:
    Input: (B, T, 5) -> [t_norm, x_N, y_N, vx_N, vy_N]
    Output: (B, T, 2) -> [x_SR, y_SR]
    """
    def __init__(self, d_model: int = 64, nhead: int = 4, num_layers: int = 3):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(5, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 2),
        )

    def forward(self, traj_features: torch.Tensor) -> torch.Tensor:
        # Predict residual deformation from Newtonian orbit + direct capability
        x_newton = traj_features[..., 1:3]
        h = self.in_proj(traj_features)
        h = self.transformer(h)
        delta = self.out_proj(h)
        return x_newton + delta


class UnconstrainedODENN(nn.Module):
    """
    Local vector-field NN without Lagrangian / symplectic structure:
    Predicts acceleration a_theta(v, F_Newton) starting from Newtonian residual a = F + delta_a(v, F).
    """
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        # Initialize close to Newtonian mechanics (delta_a ~ 0)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def acceleration(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        force_fn: Callable[[torch.Tensor], torch.Tensor],
        potential_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        F = force_fn(x)
        inp = torch.cat([v, F], dim=-1)
        return F + self.net(inp)


class SmoothMLP(nn.Module):
    """Smooth C^infinity MLP using SiLU/Softplus so 2nd-order Hessians are smooth and trainable."""
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        # Small output init so model starts cleanly at Newtonian correspondence
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class LagrangianConverterNN(nn.Module):
    """
    Universal Lagrangian Relativity Converter:
      L_theta(x, v; V) = K_theta(v) - G_theta(v) * V(x)
    - Takes arbitrary 2D velocity vector v = (vx, vy) in R^2 (does NOT assume rotational symmetry SO(2),
      does NOT know c, does NOT hardcode sqrt(1 - v^2/c^2)).
    - Parity-symmetrized in velocity reversal (time-reversal invariance T: v -> -v) or learned;
      Wait: even without assuming SO(2), let's feed v = (vx, vy) AND v^2 features? No—pure (vx, vy) in R^2!
      We only gauge-fix K_theta(0) = 0, grad K_theta(0) = 0 (rest frame has zero momentum) and G_theta(0) = 1
      (overall multiplicative scale gauge of the Euler-Lagrange equations).
    - Starts at Epoch 0 as pure Newtonian mechanics: K(v) = 0.5 * |v|^2, G(v) = 1.0.
    """
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.delta_K_net = SmoothMLP(in_dim=2, hidden=hidden, out_dim=1)
        self.delta_G_net = SmoothMLP(in_dim=2, hidden=hidden, out_dim=1)

    def kinetic(self, v: torch.Tensor) -> torch.Tensor:
        """Returns scalar K_theta(v) of shape (B,)."""
        # Gauge fix at v = 0: K(0) = 0 and dK/dv(0) = 0 (via time-reversal parity 0.5*(f(v)+f(-v)) - f(0))
        v0 = torch.zeros_like(v[:1])
        dk_pos = self.delta_K_net(v)
        dk_neg = self.delta_K_net(-v)
        dk_0 = self.delta_K_net(v0)
        delta_k = 0.5 * (dk_pos + dk_neg) - dk_0  # (B, 1), automatically satisfies delta_k(0)=0, grad(0)=0
        newton_k = 0.5 * torch.sum(v ** 2, dim=-1, keepdim=True)
        return (newton_k + delta_k).squeeze(-1)

    def coupling(self, v: torch.Tensor) -> torch.Tensor:
        """Returns scalar potential coupling G_theta(v) of shape (B,) with gauge fix G_theta(0) = 1."""
        v0 = torch.zeros_like(v[:1])
        dg_pos = self.delta_G_net(v)
        dg_neg = self.delta_G_net(-v)
        dg_0 = self.delta_G_net(v0)
        delta_g = 0.5 * (dg_pos + dg_neg) - dg_0
        return (1.0 + delta_g).squeeze(-1)

    def euler_lagrange_terms(
        self, v: torch.Tensor, need_grad_graph: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes exact 1st and 2nd velocity derivatives via PyTorch autograd:
          hess_K: (B, 2, 2)
          G_val:  (B,)
          grad_G: (B, 2)
          hess_G: (B, 2, 2)
        """
        with torch.enable_grad():
            v_req = v if (need_grad_graph and v.requires_grad) else v.detach().requires_grad_(True)
            K_val = self.kinetic(v_req)  # (B,)
            grad_K = torch.autograd.grad(K_val.sum(), v_req, create_graph=True)[0]  # (B, 2)
            row0_K = torch.autograd.grad(grad_K[:, 0].sum(), v_req, create_graph=need_grad_graph, retain_graph=True)[0]
            row1_K = torch.autograd.grad(grad_K[:, 1].sum(), v_req, create_graph=need_grad_graph)[0]
            hess_K = torch.stack([row0_K, row1_K], dim=1)  # (B, 2, 2)

            G_val = self.coupling(v_req)  # (B,)
            grad_G = torch.autograd.grad(G_val.sum(), v_req, create_graph=True)[0]  # (B, 2)
            row0_G = torch.autograd.grad(grad_G[:, 0].sum(), v_req, create_graph=need_grad_graph, retain_graph=True)[0]
            row1_G = torch.autograd.grad(grad_G[:, 1].sum(), v_req, create_graph=need_grad_graph)[0]
            hess_G = torch.stack([row0_G, row1_G], dim=1)  # (B, 2, 2)

        if not need_grad_graph:
            return hess_K.detach(), G_val.detach(), grad_G.detach(), hess_G.detach()
        return hess_K, G_val, grad_G, hess_G

    def acceleration(
        self,
        x: torch.Tensor,
        v: torch.Tensor,
        force_fn: Callable[[torch.Tensor], torch.Tensor],
        potential_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """
        Solves exact Euler-Lagrange equation for L(x, v) = K_theta(v) - G_theta(v) * V(x):
          [hess_K(v) - V(x) * hess_G(v)] * a = G_theta(v) * F(x) - (F(x) . v) * grad_G(v)
        where F(x) = -grad_x V(x) is the Newtonian force field of ANY physical system!
        """
        need_graph = torch.is_grad_enabled() and self.training
        F = force_fn(x)          # (B, 2)
        V = potential_fn(x)      # (B,)
        hess_K, G_val, grad_G, hess_G = self.euler_lagrange_terms(v, need_grad_graph=need_graph)

        M = hess_K - V.view(-1, 1, 1) * hess_G  # (B, 2, 2)
        # Tikhonov damping safeguard only if eigenvalues ever approach 0 during optimization
        eye = torch.eye(2, device=v.device, dtype=v.dtype).unsqueeze(0)
        M_reg = M + 1e-6 * eye

        F_dot_v = torch.sum(F * v, dim=-1, keepdim=True)  # (B, 1)
        rhs = G_val.unsqueeze(-1) * F - F_dot_v * grad_G  # (B, 2)
        acc = torch.linalg.solve(M_reg, rhs.unsqueeze(-1)).squeeze(-1)
        return acc

    @torch.no_grad()
    def learned_energy(self, x: torch.Tensor, v: torch.Tensor, potential_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Legendre transform Hamiltonian H_theta(x, v) = v . dL/dv - L."""
        with torch.enable_grad():
            v_req = v.detach().clone().requires_grad_(True)
            V = potential_fn(x)
            K_val = self.kinetic(v_req)
            G_val = self.coupling(v_req)
            L_val = K_val - G_val * V
            p = torch.autograd.grad(L_val.sum(), v_req, create_graph=False)[0]
            H = torch.sum(v_req * p, dim=-1) - L_val
        return H.detach()


def rk2_step(
    model: UnconstrainedODENN | LagrangianConverterNN,
    x: torch.Tensor,
    v: torch.Tensor,
    dt: float,
    force_fn: Callable[[torch.Tensor], torch.Tensor],
    potential_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 2nd-order Midpoint Runge-Kutta step (fast Phase-1 trajectory solver)."""
    a1 = model.acceleration(x, v, force_fn, potential_fn)
    xm = x + 0.5 * dt * v
    vm = v + 0.5 * dt * a1
    am = model.acceleration(xm, vm, force_fn, potential_fn)
    return x + dt * vm, v + dt * am


def rk4_step(
    model: UnconstrainedODENN | LagrangianConverterNN,
    x: torch.Tensor,
    v: torch.Tensor,
    dt: float,
    force_fn: Callable[[torch.Tensor], torch.Tensor],
    potential_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 4th-order Runge-Kutta integrator step."""
    a1 = model.acceleration(x, v, force_fn, potential_fn)
    x2 = x + 0.5 * dt * v
    v2 = v + 0.5 * dt * a1

    a2 = model.acceleration(x2, v2, force_fn, potential_fn)
    x3 = x + 0.5 * dt * v2
    v3 = v + 0.5 * dt * a2

    a3 = model.acceleration(x3, v3, force_fn, potential_fn)
    x4 = x + dt * v3
    v4 = v + dt * a3

    a4 = model.acceleration(x4, v4, force_fn, potential_fn)

    x_next = x + (dt / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
    v_next = v + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    return x_next, v_next


def rollout_ode(
    model: UnconstrainedODENN | LagrangianConverterNN,
    x0: torch.Tensor,
    v0: torch.Tensor,
    dt: float,
    n_steps: int,
    force_fn: Callable[[torch.Tensor], torch.Tensor],
    potential_fn: Callable[[torch.Tensor], torch.Tensor],
    substeps: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Roll out trajectory for n_steps (with optional internal RK4 substeps for long-horizon test evaluations)."""
    xs = [x0]
    vs = [v0]
    x, v = x0, v0
    sub_dt = dt / substeps
    for _ in range(n_steps):
        for _ in range(substeps):
            x, v = rk4_step(model, x, v, sub_dt, force_fn, potential_fn)
        xs.append(x)
        vs.append(v)
    return torch.stack(xs, dim=1), torch.stack(vs, dim=1)  # (B, n_steps+1, 2)
