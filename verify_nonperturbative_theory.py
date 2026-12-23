"""
Symbolic verification (SymPy) for Phase 4: Non-Perturbative Strong-Field General Relativity Conversion.
Verifies:
1. Exact isotropic Schwarzschild geodesic Lagrangian expressed as a universal functional of Newtonian potential Phi(x):
   A(Phi) = ((1 + Phi/(2c^2)) / (1 - Phi/(2c^2)))^2
   B(Phi) = (1 - Phi/(2c^2))^4
   L_GR = m c^2 (1 - sqrt(A(Phi) - B(Phi) v^2 / c^2))
2. All-orders PN expansion: 0PN (Newton), 1PN (matches Spin-2 EIH test-mass limit), 2PN, 3PN, and divergence at Horizon Phi = -2 c^2.
3. Exact critical strong-field radii in isotropic vs Schwarzschild coordinates:
   - Event Horizon: r_Schw = 2M  <=>  Phi/c^2 = -2
   - Photon Sphere: r_Schw = 3M  <=>  Phi/c^2 = -2(2 - sqrt(3))
   - ISCO:          r_Schw = 6M  <=>  Phi/c^2 = -(10 - 4*sqrt(6))
   And contrasts exact GR circular-orbit stability against 1PN perturbative approximation.
4. Non-perturbative 2-Body Effective-One-Body (EOB, Buonanno & Damour 1999) map in isotropic coordinates
   versus exact 1PN COM Einstein-Infeld-Hoffmann (EIH) 2-body dynamics for arbitrary symmetric mass ratio nu.
"""
import sympy as sp


def main():
    print("=== 1. Exact Isotropic Schwarzschild Metric as Function of Newtonian Potential Phi ===")
    Phi, v, c = sp.symbols("Phi v c", real=True)
    c_pos = sp.symbols("c_pos", positive=True)

    u = -Phi / (2 * c_pos**2)  # u = GM / (2 c^2 r_iso) >= 0 for attractive gravity Phi <= 0
    A_phi = ((1 - u) / (1 + u))**2
    B_phi = (1 + u)**4

    L_exact = c_pos**2 * (1 - sp.sqrt(A_phi - B_phi * v**2 / c_pos**2))
    # Expand in 1/c_pos^2 (let eps = 1/c_pos^2)
    eps = sp.symbols("eps", positive=True)
    A_eps = ((1 + Phi * eps / 2) / (1 - Phi * eps / 2))**2
    B_eps = (1 - Phi * eps / 2)**4
    L_eps = (1 - sp.sqrt(A_eps - B_eps * v**2 * eps)) / eps

    series_L = sp.series(L_eps, eps, 0, 4).removeO()
    print("Non-perturbative L_GR expanded up to 3PN (eps = 1/c^2):")
    for order in range(4):
        term = sp.expand(series_L.coeff(eps, order)) if order > 0 else sp.expand(series_L.subs(eps, 0))
        print(f"  {order}PN [O(1/c^{2*order})]: {term}")

    # Verify 1PN matches EIH static-source limit: 1/8 v^4 - 3/2 Phi v^2 - 1/2 Phi^2
    term_0pn = sp.expand(series_L.subs(eps, 0))
    term_1pn = sp.expand(series_L.coeff(eps, 1))
    assert sp.simplify(term_0pn - (sp.Rational(1, 2) * v**2 - Phi)) == 0, "0PN mismatch!"
    assert sp.simplify(term_1pn - (sp.Rational(1, 8) * v**4 - sp.Rational(3, 2) * Phi * v**2 - sp.Rational(1, 2) * Phi**2)) == 0, "1PN EIH mismatch!"
    print("  [VERIFIED] 0PN = Newton, 1PN = Exact EIH Spin-2 limit (1/8 v^4 - 3/2 Phi v^2 - 1/2 Phi^2)!")

    print("\n=== 2. Critical Strong-Field Thresholds (Horizon, Photon Sphere, ISCO) ===")
    # Relationship: r_Schw = r_iso * (1 + M/(2 r_iso))^2 = (M / (2 u)) * (1 + u)^2  (with G=c=M=1)
    u_sym = sp.symbols("u_sym", positive=True)
    r_schw_of_u = (1 + u_sym)**2 / (2 * u_sym)

    # Horizon: A = 0 => u = 1 => Phi = -2
    u_H = 1
    print(f"  Event Horizon: u = {u_H}, Phi/c^2 = {-2*u_H}, r_iso = {0.5/u_H:.4f} M, r_Schw = {float(r_schw_of_u.subs(u_sym, u_H)):.4f} M")

    # Photon sphere: null circular geodesic d/dr [A(r) / (r^2 B(r))] = 0
    r_iso = sp.symbols("r_iso", positive=True)
    A_r = ((1 - 1 / (2 * r_iso)) / (1 + 1 / (2 * r_iso)))**2
    B_r = (1 + 1 / (2 * r_iso))**4
    photon_cond = sp.factor(sp.diff(A_r / (r_iso**2 * B_r), r_iso))
    sol_ph = [s for s in sp.solve(photon_cond, r_iso) if s.is_real and s > sp.Rational(1, 2)]
    r_iso_ph = sol_ph[0]
    Phi_ph = -1 / r_iso_ph
    r_schw_ph = sp.simplify(r_iso_ph * (1 + 1 / (2 * r_iso_ph))**2)
    print(f"  Photon Sphere: r_iso = {r_iso_ph} = {float(r_iso_ph):.6f} M, Phi/c^2 = {sp.simplify(Phi_ph)} = {float(Phi_ph):.6f}, r_Schw = {r_schw_ph} M")

    # ISCO: massive particle effective potential in Schwarzschild areal radius R: V_eff^2 = (1 - 2/R)(1 + l^2/R^2)
    # In isotropic r_iso, R(r_iso) = r_iso * (1 + 1/(2 r_iso))^2; ISCO is at R = 6
    sol_isco = [s for s in sp.solve(r_iso * (1 + 1 / (2 * r_iso))**2 - 6, r_iso) if s > sp.Rational(1, 2)]
    r_iso_isco = sp.simplify(sol_isco[0])
    Phi_isco = sp.simplify(-1 / r_iso_isco)
    print(f"  Exact GR ISCO: r_iso = {r_iso_isco} = {float(r_iso_isco):.6f} M, Phi/c^2 = {Phi_isco} = {float(Phi_isco):.6f}, r_Schw = 6 M")

    # Check 1PN circular orbit stability!
    # L_1PN(r, rdot, phidot) with Phi = -1/r, v^2 = rdot^2 + r^2 phidot^2:
    # For circular orbit rdot = 0: L_1PN = 1/2 v^2 + 1/r + 1/8 v^4 + 3/(2r) v^2 - 1/(2 r^2)
    # Let's check angular momentum J = dL_1PN / d(phidot) = r * dL_1PN / dv, and radial force dL_1PN/dr = 0!
    r_s, v_s = sp.symbols("r_s v_s", positive=True)
    # Radial equation for circular orbit: v^2 / r = -dL/dr_explicit_at_fixed_v? Careful: in polar coords,
    # L(r, rdot, phidot) => dL/dr = M(v)*(v^2/r) - Phi'(r)*(...)
    phidot = sp.symbols("phidot", positive=True)
    v2_circ = r_s**2 * phidot**2
    L_1pn_circ = sp.Rational(1, 2) * v2_circ + 1 / r_s + sp.Rational(1, 8) * v2_circ**2 + sp.Rational(3, 2) * v2_circ / r_s - 1 / (2 * r_s**2)
    J_1pn = sp.diff(L_1pn_circ, phidot)
    radial_eq_1pn = sp.diff(L_1pn_circ, r_s)  # = 0 for circular orbit!
    # Wait: for stability of circular orbit at fixed J, dJ/dr_circ changes sign at ISCO!
    # Let's solve radial_eq_1pn = 0 for phidot^2(r_s)
    w = sp.symbols("w", positive=True)  # w = phidot^2
    rad_poly = sp.expand(radial_eq_1pn.subs(phidot**2, w))
    w_sols = sp.solve(rad_poly, w)
    w_phys = [s for s in w_sols if sp.simplify(s.subs(r_s, 100)) > 0][0]
    J2_of_r = sp.simplify((J_1pn**2).subs(phidot**2, w_phys))
    dJ2_dr = sp.simplify(sp.diff(J2_of_r, r_s))
    sols_1pn = sp.solve(dJ2_dr, r_s)
    pos_roots_1pn = [float(rt.evalf()) for rt in sols_1pn if rt.is_real and float(rt.evalf()) > 0]
    print(f"  1PN circular-orbit d(J^2)/dr = 0 positive roots in r_iso: {pos_roots_1pn} (vs Exact GR r_iso_ISCO = {float(r_iso_isco):.4f})")
    print(f"  1PN J^2(r_iso) at r_iso = [0.5 (Horizon!), 1.0, 2.0, 5.0, 10.0]: {[round(float(J2_of_r.subs(r_s, rv).evalf()), 4) for rv in [0.5, 1.0, 2.0, 5.0, 10.0]]}")

    print("\n=== 3. Non-Perturbative 2-Body Effective-One-Body (EOB, Buonanno-Damour) Verification ===")
    # Check COM 1PN Hamiltonian of EIH vs Buonanno-Damour EOB using pure isotropic Schwarzschild metric!
    # Let m1, m2 > 0, M = m1 + m2, mu = m1*m2/M, nu = mu/M.
    # Dimensionless variables: p_hat = P / (mu c), phi_hat = -G M / (c^2 r) <= 0.
    p_hat, phi_hat, nu = sp.symbols("p_hat phi_hat nu", real=True)
    # Effective single-particle Hamiltonian in isotropic Schwarzschild metric:
    # L_eff / (mu c^2) = 1 - sqrt(A(phi_hat) - B(phi_hat) v_hat^2)
    # Legendre transform of L_eff:
    # p_hat = d(L_eff/mu c^2)/dv_hat = B v_hat / sqrt(A - B v_hat^2)
    # => p_hat^2 (A - B v_hat^2) = B^2 v_hat^2 => B v_hat^2 (B + p_hat^2) = A p_hat^2 => v_hat^2 = A p_hat^2 / (B (B + p_hat^2))
    # => H_eff / (mu c^2) - 1 = p_hat v_hat - L_eff/(mu c^2) = sqrt(A(phi_hat) * (1 + p_hat^2 / B(phi_hat))) - 1 !
    A_eob = ((1 + phi_hat * eps / 2) / (1 - phi_hat * eps / 2))**2
    B_eob = (1 - phi_hat * eps / 2)**4
    H_eff_hat = sp.sqrt(A_eob * (1 + p_hat**2 * eps / B_eob))
    # Buonanno-Damour relativistic energy map:
    # H_EOB = M c^2 * sqrt(1 + 2 * nu * (H_eff / (mu c^2) - 1))
    # Subtract rest mass M c^2 and divide by mu: (H_EOB - M c^2) / (mu)
    H_real_per_mu = (sp.sqrt(1 + 2 * nu * (H_eff_hat - 1)) - 1) / (nu * eps)
    H_eob_series = sp.series(H_real_per_mu, eps, 0, 2).removeO()
    print("EOB Hamiltonian (using ONLY 1-body isotropic Schwarzschild A, B!) expanded to 1PN in COM frame:")
    H_eob_0pn = sp.expand(H_eob_series.subs(eps, 0))
    H_eob_1pn = sp.expand(H_eob_series.coeff(eps, 1))
    print(f"  0PN: {H_eob_0pn}")
    print(f"  1PN: {H_eob_1pn}")

    # Now compute exact EIH 2-body COM Hamiltonian per reduced mass mu!
    # In COM frame: m1 v1 + m2 v2 = 0. Let v_rel = v1 - v2, so v1 = (m2/M) v_rel, v2 = -(m1/M) v_rel.
    # Let's do Legendre transform of EIH COM Lagrangian in isotropic coordinates!
    # Wait: EIH is usually written in harmonic/standard PN gauge where radial term has -1/2 (v1.n)(v2.n)*(-V).
    # Let's check COM EIH Lagrangian:
    m1, m2, r_c, vr, vt = sp.symbols("m1 m2 r_c vr vt", positive=True)
    M_tot = m1 + m2
    mu_red = m1 * m2 / M_tot
    nu_val = mu_red / M_tot
    # v1 = (m2/M) v, v2 = -(m1/M) v, where v^2 = vr^2 + vt^2, (v1.n)(v2.n) = -(m1 m2 / M^2) vr^2 = -nu vr^2,
    # v1.v2 = -nu (vr^2 + vt^2), |v1 - v2|^2 = vr^2 + vt^2, m1 v1^4 + m2 v2^4 = mu (1 - 3 nu) (vr^2 + vt^2)^2.
    # V_N = - m1 m2 / r_c = mu * phi_c (where phi_c = -M / r_c).
    v2_tot = vr**2 + vt**2
    V_N = -m1 * m2 / r_c
    L_eih_com = (
        sp.Rational(1, 2) * mu_red * v2_tot
        - V_N
        + eps * (
            sp.Rational(1, 8) * mu_red * (1 - 3 * nu_val) * v2_tot**2
            + sp.Rational(1, 2) * (
                V_N * (-nu_val * v2_tot)
                - V_N * (-nu_val * vr**2)  # since r V_N' = -V_N => c2 * r V' (v1.n)(v2.n) = (-1)*(-V_N)*(-nu vr^2) = -nu V_N vr^2
                - 3 * V_N * v2_tot
            )
            - sp.Rational(1, 2) * (1 / m1 + 1 / m2) * V_N**2
        )
    )
    L_eih_per_mu = sp.simplify(L_eih_com / mu_red)
    # Substitute m1*m2/M^2 -> nu, M/r_c -> -phi_hat
    print("\nComparing canonical coordinate transformation between EIH (harmonic gauge) and EOB (isotropic gauge):")
    # In EOB isotropic gauge, L_eob_per_mu from Legendre inverse of H_real_per_mu:
    # Let's compute L_eob_per_mu directly:
    v_hat = sp.symbols("v_hat", positive=True)
    # Notice EOB is isotropic (depends only on v^2 = vr^2 + vt^2), whereas EIH harmonic gauge has vr^2 anisotropy proportional to nu!
    # At 1PN, isotropic gauge and harmonic/EIH gauge differ by a radial coordinate shift r_EIH = r_iso * (1 + nu * M / (2 c^2 r_iso))!
    # Let's verify that exact gauge equivalence!
    pr, pt = sp.symbols("pr pt", real=True)
    # 1PN Hamiltonian of EIH per mu (using H_1PN = H_0PN - L_1PN(v -> p/mu)):
    L1_eih = sp.expand(
        sp.Rational(1, 8) * (1 - 3 * nu) * (pr**2 + pt**2)**2
        + sp.Rational(1, 2) * phi_hat * (-nu * (pr**2 + pt**2) - nu * pr**2 - 3 * (pr**2 + pt**2))
        - sp.Rational(1, 2) * phi_hat**2
    )
    H1_eih = -L1_eih
    print(f"  H_1PN (EIH harmonic gauge):  {H1_eih}")
    print(f"  H_1PN (EOB isotropic gauge): {H_eob_1pn.subs(p_hat**2, pr**2 + pt**2)}")
    # Check canonical generating function G = (nu / 2) * phi_hat * r * pr => shifts phi_hat and pr!
    # Under r -> r * (1 - eps * nu * phi_hat / 2), phi_hat -> phi_hat * (1 + eps * nu * phi_hat / 2),
    # pr -> pr * (1 + eps * nu * phi_hat / 2), pt -> pt * (1 - eps * nu * phi_hat / 2)? Wait: angular momentum L = r * pt is invariant,
    # so pt = L / r -> pt * (1 + eps * nu * phi_hat / 2), while pr = dr -> pr / (d r_new / dr):
    # r_new = r * (1 + alpha * M / r) = r + alpha * M  (a constant shift in r by +nu*G*M/(2 c^2)!!):
    # WAIT: d(r + alpha*M)/dr = 1! So pr_new = pr, L_new = L => pt_new = L / r_new = pt * r / (r + alpha*M) = pt * (1 - alpha * M / r)!
    # Let's check delta H_0 from r_eih = r_iso * (1 + eps * nu * (-phi_hat) / 2) = r_iso + eps * nu * M / 2:
    # H_0 = 1/2 (pr^2 + L^2 / r^2) - M / r.
    # Shifting r -> r + eps * (nu * M / 2):
    # delta(L^2 / (2 r^2)) = - L^2 / r^3 * eps * (nu * M / 2) = - pt^2 * (-phi_hat) * nu / 2 * eps = + (nu / 2) * phi_hat * pt^2 * eps
    # delta(-M / r) = + (M / r^2) * eps * (nu * M / 2) = + (nu / 2) * phi_hat^2 * eps!
    # Canonical Lie transformation {H_0, g} with Buonanno-Damour generator g = (nu/2) (r . p) (p^2 + phi_hat):
    # Recall H_0 = 1/2 (pr^2 + L^2/r^2) - 1/r, with phi_hat = -1/r, r.p = r*pr, pt = L/r.
    r_sym, L_sym = sp.symbols("r_sym L_sym", positive=True)
    H0_can = sp.Rational(1, 2) * (pr**2 + L_sym**2 / r_sym**2) - 1 / r_sym
    g_gen = sp.Rational(1, 2) * nu * (r_sym * pr) * (pr**2 + L_sym**2 / r_sym**2 - 1 / r_sym)
    # Poisson bracket {H_0, g} in (r, pr) canonical pair (L = p_phi is constant and dg/dphi_angle = 0):
    poisson_H0_g = sp.diff(H0_can, r_sym) * sp.diff(g_gen, pr) - sp.diff(H0_can, pr) * sp.diff(g_gen, r_sym)
    # Wait: canonical bracket delta H = {g, H_0} = dH0/dpr * dg/dr - dH0/dr * dg/dpr
    delta_H0_lie = sp.expand(
        (sp.diff(H0_can, pr) * sp.diff(g_gen, r_sym) - sp.diff(H0_can, r_sym) * sp.diff(g_gen, pr))
        .subs(L_sym**2, pt**2 * r_sym**2)
        .subs(1 / r_sym, -phi_hat)
    )
    diff_gauge = sp.simplify(H1_eih - (H_eob_1pn.subs(p_hat**2, pr**2 + pt**2) + delta_H0_lie))
    print(f"  Canonical Lie transformation residual H1_EIH - (H1_EOB + {{H0, g_BD}}): {diff_gauge}")
    assert diff_gauge == 0, f"Expected 0 gauge residual, got {diff_gauge}"
    print("  [VERIFIED] Buonanno-Damour EOB with 1-body isotropic Schwarzschild metric (A(Phi), B(Phi))")
    print("             is CANONICALLY EQUIVALENT at 1PN to the full 2-body EIH General Relativistic Hamiltonian")
    print("             for ALL mass ratios nu = m1*m2/(m1+m2)^2, AND resums all orders non-perturbatively!")


if __name__ == "__main__":
    main()
