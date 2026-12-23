"""
Master verification and reproduction entrypoint for the repository.
Every neural model in this repository is trained strictly on trajectories of a single
spring family and evaluated zero-shot on unseen relativistic and quantum systems.

Usage:
  python reproduce_all.py --verify
      Runs all four symbolic mathematical proofs (SymPy) and regenerates Figures 1 to 3
      from the archived checkpoints and JSON benchmark outputs (~2.5 minutes).

  python reproduce_all.py --full
      Runs all symbolic proofs, retrains every spring-only neural converter from scratch,
      and regenerates all benchmark outputs and figures.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

VERIFY_SUITE = [
    ("Theorem 1 & 2-body 1PN symbolic proof", "verify_2body_theory.py"),
    ("Equivalence-principle N-body EIH symbolic proof", "verify_nbody_theory.py"),
    ("Non-perturbative ISCO & canonical EOB-EIH equivalence proof", "verify_nonperturbative_theory.py"),
    ("Theorem 2 (polynomial moment hierarchy) & Dirac-Frenkel quantum proof", "verify_quantum_theory.py"),
]

TRAIN_SUITE = [
    ("Single-particle Special Relativity converter", "run_experiment.py"),
    ("Two-body potential generalization & monomial degeneracy", "run_2body_research.py"),
    ("Field-spin branching across spin 0, 1, 2", "fix_exp2_spin.py"),
    ("Zero-shot 2-to-N body equivalence-principle lifting", "run_nbody_research.py"),
    ("Non-perturbative black hole metric converter training", "run_nonperturbative_research.py"),
    ("Second-order L-BFGS metric polish & horizon evaluation", "polish_and_eval_nonperturbative.py"),
    ("Exact TDSE semiclassical quantum converter", "run_quantum_converter_research.py"),
]

FIGURE_STEP = ("Summary Figures 1 to 3 generation", "generate_figures.py")


def run_step(title, rel_script):
    script_path = os.path.join(ROOT, rel_script)
    t0 = time.time()
    print(f"\n[RUN] {title} ({rel_script})")
    res = subprocess.run([sys.executable, "-u", script_path], cwd=ROOT)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"[FAILED] {rel_script} exited with code {res.returncode} after {elapsed:.1f}s")
        sys.exit(res.returncode)
    print(f"[OK] Completed {rel_script} in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Verify theorems and reproduce pure-spring experiments.")
    parser.add_argument("--verify", action="store_true", help="Run symbolic proofs and regenerate figures from saved checkpoints.")
    parser.add_argument("--full", action="store_true", help="Run symbolic proofs and retrain all spring-only models from scratch.")
    args = parser.parse_args()

    if not args.verify and not args.full:
        args.verify = True

    t_start = time.time()
    for title, script in VERIFY_SUITE:
        run_step(title, script)

    if args.full:
        for title, script in TRAIN_SUITE:
            run_step(title, script)

    run_step(*FIGURE_STEP)
    print(f"\nAll requested verification and reproduction steps succeeded in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
