"""CMXU 10x10 Haar-Random Unitary Fidelity Benchmark.

Benchmarks matrix fidelity:
    F = |Tr[U_target^dagger @ U_simulated]| / N

Three scenarios:
  1. Ideal     : reconstruct from exact phases (numerical precision floor)
  2. Direct    : + Gaussian phase noise + nearest-neighbor thermal crosstalk
  3. Corrected : gradient-free SPSA-style phase correction on top of (2)
"""

from __future__ import annotations

import argparse
from typing import Dict, Tuple

import numpy as np


def clements_pairs(col_idx: int, n: int = 10):
    start = 0 if col_idx % 2 == 0 else 1
    return [(i, i + 1) for i in range(start, n - 1, 2)]


def make_all_pairs(n: int = 10):
    pairs = []
    for col in range(n):
        for pair in clements_pairs(col, n):
            pairs.append((col, pair))
    return pairs


def mzi_matrix(theta: float, phi: float, n: int = 10, i: int = 0, j: int = 1) -> np.ndarray:
    """Embed a 2x2 MZI unitary into an N x N identity matrix."""
    U = np.eye(n, dtype=complex)
    m = 1j * np.exp(1j * theta / 2.0) * np.array([
        [np.exp(1j * phi) * np.sin(theta / 2.0), np.exp(1j * phi) * np.cos(theta / 2.0)],
        [np.cos(theta / 2.0), -np.sin(theta / 2.0)],
    ])
    U[i, i], U[i, j] = m[0, 0], m[0, 1]
    U[j, i], U[j, j] = m[1, 0], m[1, 1]
    return U


def build_unitary(
    thetas: np.ndarray,
    phis: np.ndarray,
    out_phases: np.ndarray,
    n: int = 10,
    all_pairs=None,
) -> np.ndarray:
    """Assemble the N x N unitary from MZI (theta, phi) pairs and output phases."""
    if all_pairs is None:
        all_pairs = make_all_pairs(n)
    U = np.eye(n, dtype=complex)
    for k, (_, (i, j)) in enumerate(all_pairs):
        U = mzi_matrix(thetas[k], phis[k], n, i, j) @ U
    return np.diag(np.exp(1j * out_phases)) @ U


def fidelity(U_target: np.ndarray, U_sim: np.ndarray) -> float:
    """Normalized unitary fidelity in [0, 1]."""
    n = U_target.shape[0]
    return float(np.abs(np.trace(U_target.conj().T @ U_sim)) / n)


def _apply_crosstalk(phases: np.ndarray, xt_factor: float) -> np.ndarray:
    p = phases.copy()
    for i in range(1, len(p) - 1):
        p[i] += xt_factor * (phases[i - 1] + phases[i + 1]) * 0.5
    return p


def correct_phases(
    thetas_noisy: np.ndarray,
    phis_noisy: np.ndarray,
    out_noisy: np.ndarray,
    U_target: np.ndarray,
    n_iter: int = 100,
    c0: float = 0.05,
    alpha: float = 0.03,
    n: int = 10,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simultaneous-perturbation phase correction to maximize fidelity with ``U_target``."""
    if rng is None:
        rng = np.random.default_rng(42)
    all_pairs = make_all_pairs(n)
    n_mzis = len(all_pairs)
    params = np.concatenate([thetas_noisy, phis_noisy, out_noisy])
    dim = len(params)

    def loss(p: np.ndarray) -> float:
        U_sim = build_unitary(
            p[:n_mzis], p[n_mzis:2 * n_mzis], p[2 * n_mzis:], n=n, all_pairs=all_pairs
        )
        return 1.0 - fidelity(U_target, U_sim)

    for k in range(1, n_iter + 1):
        ck = c0 / (k ** 0.16)
        ak = alpha / (k ** 0.60)
        delta = rng.choice([-1.0, 1.0], size=dim)
        grad_est = (loss(params + ck * delta) - loss(params - ck * delta)) / (2.0 * ck * delta)
        params -= ak * grad_est

    return params[:n_mzis], params[n_mzis:2 * n_mzis], params[2 * n_mzis:]


def run_benchmark(
    n: int = 10,
    n_trials: int = 500,
    sigma_phase: float = 0.04,
    xt_factor: float = 0.05,
    n_iter: int = 100,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, np.ndarray]:
    """Run Monte Carlo fidelity benchmark on an N x N Clements MZI mesh."""
    rng = np.random.default_rng(seed)
    all_pairs = make_all_pairs(n)
    n_mzis = len(all_pairs)

    fid_ideal = np.empty(n_trials, dtype=float)
    fid_direct = np.empty(n_trials, dtype=float)
    fid_corrected = np.empty(n_trials, dtype=float)

    if verbose:
        print(f"Benchmarking {n}x{n} CMXU ({n_mzis} MZIs) with {n_trials} random unitaries...")
        print(f"  Phase noise sigma = {sigma_phase} rad | Crosstalk factor = {xt_factor}")

    for idx in range(n_trials):
        th_true = rng.uniform(0, 2 * np.pi, n_mzis)
        phi_true = rng.uniform(0, 2 * np.pi, n_mzis)
        out_true = rng.uniform(0, 2 * np.pi, n)
        U_target = build_unitary(th_true, phi_true, out_true, n=n, all_pairs=all_pairs)

        fid_ideal[idx] = fidelity(U_target, U_target)

        th_noisy = _apply_crosstalk(th_true + rng.normal(0, sigma_phase, n_mzis), xt_factor)
        phi_noisy = _apply_crosstalk(phi_true + rng.normal(0, sigma_phase, n_mzis), xt_factor)
        out_noisy = out_true + rng.normal(0, sigma_phase, n)
        U_direct = build_unitary(th_noisy, phi_noisy, out_noisy, n=n, all_pairs=all_pairs)
        fid_direct[idx] = fidelity(U_target, U_direct)

        th_corr, phi_corr, out_corr = correct_phases(
            th_noisy.copy(), phi_noisy.copy(), out_noisy.copy(),
            U_target, n_iter=n_iter, n=n, rng=rng,
        )
        U_corrected = build_unitary(th_corr, phi_corr, out_corr, n=n, all_pairs=all_pairs)
        fid_corrected[idx] = fidelity(U_target, U_corrected)

        if verbose and (idx + 1) % max(1, n_trials // 5) == 0:
            print(f"  {idx + 1}/{n_trials} done")

    return {"ideal": fid_ideal, "direct": fid_direct, "corrected": fid_corrected}


def save_histogram(results: Dict[str, np.ndarray], output_path: str, n: int = 10) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fid_direct = results["direct"]
    fid_corrected = results["corrected"]
    bins = np.linspace(max(0.0, min(fid_direct.min(), fid_corrected.min()) - 0.02), 1.005, 35)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(
        fid_direct, bins=bins, alpha=0.6, color="#e06020",
        label=f"Direct  <F>={fid_direct.mean():.3f}+/-{fid_direct.std():.3f}",
        edgecolor="white", linewidth=0.5,
    )
    ax.hist(
        fid_corrected, bins=bins, alpha=0.75, color="#2266cc",
        label=f"Corrected  <F>={fid_corrected.mean():.3f}+/-{fid_corrected.std():.3f}",
        edgecolor="white", linewidth=0.5,
    )
    ax.axvline(fid_direct.mean(), color="#c04010", lw=1.5, ls="--")
    ax.axvline(fid_corrected.mean(), color="#1144aa", lw=1.5, ls="--")
    ax.set_xlabel("Matrix Fidelity F", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title(
        f"{n}x{n} CMXU Fidelity: Direct vs. Corrected Programming\n"
        f"(N = {len(fid_direct)} random unitaries)",
        fontsize=12,
    )
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark N x N Clements MZI mesh fidelity.")
    parser.add_argument("--size", type=int, default=10, help="Mesh dimension N (default: 10)")
    parser.add_argument("--trials", type=int, default=500, help="Number of random unitaries (default: 500)")
    parser.add_argument("--sigma", type=float, default=0.04, help="Phase noise std-dev in rad (default: 0.04)")
    parser.add_argument("--crosstalk", type=float, default=0.05, help="Crosstalk factor (default: 0.05)")
    parser.add_argument("--iters", type=int, default=100, help="SPSA correction iterations (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    parser.add_argument("--output", type=str, default="cmxu_fidelity_histogram.png", help="Output PNG path")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving histogram PNG")
    args = parser.parse_args()

    results = run_benchmark(
        n=args.size,
        n_trials=args.trials,
        sigma_phase=args.sigma,
        xt_factor=args.crosstalk,
        n_iter=args.iters,
        seed=args.seed,
    )
    print("\n" + "=" * 55)
    print(f"CMXU {args.size}x{args.size} Fidelity Benchmark Results")
    print("=" * 55)
    for key in ("ideal", "direct", "corrected"):
        arr = results[key]
        print(f"  {key.capitalize():<10}: <F> = {arr.mean():.4f} +/- {arr.std():.4f}")
    print("=" * 55)

    if not args.no_plot:
        save_histogram(results, args.output, n=args.size)
        print(f"Histogram saved -> {args.output}")


if __name__ == "__main__":
    main()
