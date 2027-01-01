"""Dataset and image loading utilities for Photonic CNN (no TensorFlow required).

Supports:
  1. Local ``mnist_pcnn_10class.npz`` cache
  2. ``torchvision.datasets.MNIST`` (if installed)
  3. ``sklearn.datasets.fetch_openml`` (if installed)
  4. Direct stdlib download of MNIST IDX ``.gz`` files (optional fallback)
  5. Single custom image loading and image-folder dataset loading via Pillow
"""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

MNIST_URLS = {
    "train_images": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _read_idx_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid MNIST image magic number {magic} in {gz_path}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows, cols).astype(np.float64) / 255.0


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid MNIST label magic number {magic} in {gz_path}")
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)


def load_mnist_numpy(
    data_dir: Optional[str | os.PathLike[str]] = None,
    npz_path: Optional[str | os.PathLike[str]] = None,
    download: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST as normalized float64 NumPy arrays in ``[0, 1]``.

    Returns:
        ``(X_train, y_train, X_test, y_test)`` with images shaped ``(N, 28, 28)``.
    """
    candidates: List[Path] = []
    if npz_path is not None:
        candidates.append(Path(npz_path))
    cache_dir = Path(data_dir) if data_dir is not None else Path.cwd() / "data"
    candidates.extend([
        Path.cwd() / "mnist_pcnn_10class.npz",
        cache_dir / "mnist_pcnn_10class.npz",
    ])

    for path in candidates:
        if path.is_file():
            d = np.load(path)
            X_train = d["X_train"].astype(np.float64).reshape(-1, 28, 28)
            X_test = d["X_test"].astype(np.float64).reshape(-1, 28, 28)
            if X_train.max() > 1.0:
                X_train /= 255.0
                X_test /= 255.0
            y_train = d["y_train"].astype(np.int64)
            y_test = d["y_test"].astype(np.int64)
            return X_train, y_train, X_test, y_test

    # Fallback 1: torchvision
    try:
        from torchvision import datasets as tv_datasets  # type: ignore

        train_ds = tv_datasets.MNIST(str(cache_dir), train=True, download=download)
        test_ds = tv_datasets.MNIST(str(cache_dir), train=False, download=download)
        X_train = train_ds.data.numpy().astype(np.float64) / 255.0
        y_train = train_ds.targets.numpy().astype(np.int64)
        X_test = test_ds.data.numpy().astype(np.float64) / 255.0
        y_test = test_ds.targets.numpy().astype(np.int64)
        return X_train, y_train, X_test, y_test
    except Exception:
        pass

    # Fallback 2: scikit-learn
    if download:
        try:
            from sklearn.datasets import fetch_openml  # type: ignore

            mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
            X = mnist.data.astype(np.float64) / 255.0
            y = mnist.target.astype(np.int64)
            return (
                X[:60000].reshape(-1, 28, 28),
                y[:60000],
                X[60000:].reshape(-1, 28, 28),
                y[60000:],
            )
        except Exception:
            pass

    # Fallback 3: direct IDX download via stdlib urllib
    if download:
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_files = {}
        for key, url in MNIST_URLS.items():
            dest = cache_dir / f"{key}.gz"
            if not dest.is_file():
                urllib.request.urlretrieve(url, dest)
            local_files[key] = dest
        X_train = _read_idx_images(local_files["train_images"])
        y_train = _read_idx_labels(local_files["train_labels"])
        X_test = _read_idx_images(local_files["test_images"])
        y_test = _read_idx_labels(local_files["test_labels"])
        return X_train, y_train, X_test, y_test

    raise FileNotFoundError(
        "MNIST data not found locally and download=False. "
        "Provide npz_path='mnist_pcnn_10class.npz' or set download=True."
    )


def load_image_grayscale(
    image_path: str | os.PathLike[str],
    size: Tuple[int, int] = (28, 28),
    invert: bool = False,
) -> np.ndarray:
    """Load any image file as a grayscale float64 array in ``[0, 1]``."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required to load image files. Install with: pip install Pillow"
        ) from exc

    with Image.open(image_path) as img:
        gray = img.convert("L").resize(size)
        arr = np.asarray(gray, dtype=np.float64) / 255.0
    if invert:
        arr = 1.0 - arr
    return arr


def load_image_folder(
    root_dir: str | os.PathLike[str],
    size: Tuple[int, int] = (28, 28),
    invert: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load a directory of class subfolders (``root/<class_name>/*.png``).

    Returns:
        ``(images, labels, class_names)`` where ``images`` has shape
        ``(N, size[0], size[1])`` in ``[0, 1]``.
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"Image folder does not exist: {root}")

    class_names = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not class_names:
        raise ValueError(f"No class subdirectories found inside {root}")

    images: List[np.ndarray] = []
    labels: List[int] = []
    for label_idx, cls in enumerate(class_names):
        for img_path in sorted((root / cls).iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(load_image_grayscale(img_path, size=size, invert=invert))
                labels.append(label_idx)

    if not images:
        raise ValueError(f"No supported image files found inside {root}")

    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int64), class_names


__all__ = [
    "load_mnist_numpy",
    "load_image_grayscale",
    "load_image_folder",
]

