"""Bundled pre-trained and in-situ fine-tuned PCNN phase checkpoints."""

from pathlib import Path
from typing import Dict

WEIGHTS_DIR = Path(__file__).resolve().parent

AVAILABLE_WEIGHTS: Dict[str, str] = {
    "pretrained": "pcnn_trained_phases.npz",
    "pretrained_noise_augmented": "pcnn_trained_phases_noiseaugmented.npz",
    "finetuned": "pcnn_finetuned_phases.npz",
}


def get_weight_path(name: str = "pretrained") -> Path:
    """Return the path to a bundled checkpoint by alias or filename.

    Args:
        name: One of ``"pretrained"``, ``"pretrained_noise_augmented"``,
            ``"finetuned"``, or an explicit filename inside this directory.
    """
    filename = AVAILABLE_WEIGHTS.get(name, name)
    path = WEIGHTS_DIR / filename
    if not path.is_file():
        valid = ", ".join(sorted(AVAILABLE_WEIGHTS))
        raise FileNotFoundError(
            f"Weight checkpoint {name!r} not found. Available bundled names: {valid}"
        )
    return path


__all__ = ["WEIGHTS_DIR", "AVAILABLE_WEIGHTS", "get_weight_path"]

