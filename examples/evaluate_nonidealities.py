#!/usr/bin/env python3
"""Compare PCNN output sensitivity across physical non-ideality configurations."""

from __future__ import annotations

import numpy as np

from photonic_cnn import NonIdealityConfig, load_pretrained_pcnn


def main() -> None:
    rng = np.random.default_rng(42)
    sample = rng.uniform(0.0, 1.0, (28, 28))

    profiles = [
        ("Ideal (no loss/disorder)", None, 0.0),
        ("Propagation loss (2 dB/cm)", NonIdealityConfig.propagation_only(), 0.0),
        ("MZI insertion loss (0.2 dB)", NonIdealityConfig.insertion_only(), 0.0),
        ("Fabrication disorder", NonIdealityConfig.fabrication_only(), 0.0),
        ("Thermal crosstalk (XT=0.10)", None, 0.10),
        ("Full HW (all 4 effects)", NonIdealityConfig.full(), 0.10),
    ]

    ref_probs = None
    print(f"{'Profile':<30} {'Top-1':>6} {'Conf':>8} {'Max |dP|':>10} {'L2 |dP|':>10}")
    print("-" * 70)
    for name, cfg, xt in profiles:
        pcnn = load_pretrained_pcnn("pretrained", nonideality_cfg=cfg, crosstalk_factor=xt)
        probs = pcnn.forward(sample)
        if ref_probs is None:
            ref_probs = probs
        diff = np.abs(probs - ref_probs)
        top1 = int(np.argmax(probs))
        print(
            f"{name:<30} {top1:>6d} {probs[top1] * 100:>7.2f}% "
            f"{diff.max():>10.4e} {np.linalg.norm(probs - ref_probs):>10.4e}"
        )


if __name__ == "__main__":
    main()

