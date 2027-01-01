"""Photonic Convolutional Neural Network (PCNN) simulation & training toolkit."""

from .nonidealities import (
    NonIdealityConfig,
    FabricationErrorModel,
    apply_propagation_loss,
    mzi_insertion_scale,
)
from .layout import (
    RectangularCMXU,
    MZITree9x1,
    PhotonicNOFU,
    create_crosstalk_matrix,
    set_nonideality_config,
)
from .core import PCNN
from .transfer import load_and_transfer
from .weights import AVAILABLE_WEIGHTS, get_weight_path
from .datasets import load_mnist_numpy, load_image_grayscale, load_image_folder

__version__ = "0.1.0"


def load_pretrained_pcnn(
    checkpoint: str = "pretrained",
    nonideality_cfg: NonIdealityConfig | None = None,
    crosstalk_factor: float = 0.0,
) -> PCNN:
    """Instantiate a hardware PCNN and load a bundled phase checkpoint.

    Args:
        checkpoint: ``"pretrained"``, ``"pretrained_noise_augmented"``,
            ``"finetuned"``, or a path to a ``.npz`` file.
        nonideality_cfg: Optional :class:`NonIdealityConfig` to enable loss
            and fabrication phase disorder.
        crosstalk_factor: Nearest-neighbor thermal crosstalk coefficient.
            When ``> 0``, initializes the crosstalk matrix on the returned PCNN.
    """
    import numpy as np
    from pathlib import Path

    pcnn = PCNN(n_classes=10, nonideality_cfg=nonideality_cfg)
    pcnn._initialize_fc2_layers()

    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        ckpt_path = get_weight_path(checkpoint)

    data = np.load(ckpt_path)
    if "theta" in data.files:
        pcnn.set_all_parameters(data["theta"])
    else:
        load_and_transfer(pcnn, str(ckpt_path))

    if crosstalk_factor > 0.0:
        pcnn.initialize_hardware_imperfections(crosstalk_factor=crosstalk_factor)

    return pcnn


def __getattr__(name: str):
    # Keep PyTorch optional so pure-NumPy simulation works without torch installed.
    if name in {"PhotonicPCNNPyTorch", "ClementsMesh", "PhaseNoiseAugmentation"}:
        from . import digital_twin

        return getattr(digital_twin, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "PCNN",
    "NonIdealityConfig",
    "FabricationErrorModel",
    "apply_propagation_loss",
    "mzi_insertion_scale",
    "RectangularCMXU",
    "MZITree9x1",
    "PhotonicNOFU",
    "create_crosstalk_matrix",
    "set_nonideality_config",
    "load_and_transfer",
    "load_pretrained_pcnn",
    "AVAILABLE_WEIGHTS",
    "get_weight_path",
    "load_mnist_numpy",
    "load_image_grayscale",
    "load_image_folder",
    "PhotonicPCNNPyTorch",
    "ClementsMesh",
    "PhaseNoiseAugmentation",
]

