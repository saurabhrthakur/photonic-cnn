#!/usr/bin/env python3
"""Run PCNN hardware inference on a synthetic image or your own image file.

Examples:
    python examples/quickstart_inference.py
    python examples/quickstart_inference.py --image digit.png --checkpoint finetuned
    python examples/quickstart_inference.py --image digit.png --noisy --crosstalk 0.10
"""

from __future__ import annotations

import argparse
import numpy as np

from photonic_cnn import (
    NonIdealityConfig,
    load_image_grayscale,
    load_pretrained_pcnn,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="PCNN single-image hardware inference demo.")
    parser.add_argument("--image", type=str, default=None, help="Path to an image file (resized to 28x28 grayscale).")
    parser.add_argument("--invert", action="store_true", help="Invert grayscale intensities (useful for dark ink on white background).")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="finetuned",
        help="Bundled alias ('pretrained', 'pretrained_noise_augmented', 'finetuned') or path to .npz.",
    )
    parser.add_argument("--noisy", action="store_true", help="Enable waveguide loss, MZI insertion loss, and phase disorder.")
    parser.add_argument("--crosstalk", type=float, default=0.0, help="Nearest-neighbor thermal crosstalk coefficient (e.g. 0.10).")
    args = parser.parse_args()

    cfg = NonIdealityConfig.full() if args.noisy else None
    pcnn = load_pretrained_pcnn(
        checkpoint=args.checkpoint,
        nonideality_cfg=cfg,
        crosstalk_factor=args.crosstalk,
    )

    if args.image is not None:
        image = load_image_grayscale(args.image, size=(28, 28), invert=args.invert)
        source = args.image
    else:
        rng = np.random.default_rng(0)
        image = rng.uniform(0.0, 1.0, (28, 28))
        source = "random 28x28 test pattern"

    probs = pcnn.forward(image)
    pred = int(np.argmax(probs))

    print(f"Input      : {source}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Noisy HW   : {bool(args.noisy)} | Crosstalk XT={args.crosstalk}")
    print(f"Predicted  : class {pred} (confidence: {probs[pred] * 100:.2f}%)")
    print("Probabilities:", np.array2string(probs, precision=4, suppress_small=True))


if __name__ == "__main__":
    main()

