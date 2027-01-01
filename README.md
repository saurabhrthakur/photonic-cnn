# Photonic CNN (`photonic-cnn`)

Open-source simulation framework, MZI non-ideality suite, differentiable PyTorch digital twin, and *in-situ* SPSA fine-tuning toolkit for a **Photonic Convolutional Neural Network (PCNN)** — accompanied by pre-trained and fine-tuned phase checkpoints so you can run inference, non-ideality sweeps, and benchmarks out of the box. 

The results of this research are presented in a manuscript currently under peer review, available on [arXiv](https://doi.org/10.48550/arXiv.2604.02429).

> **Research Lineage & Acknowledgment:** This project grew out of an initial replication of the **FICONN** (Fully Integrated Coherent Optical Neural Network) architecture introduced by **Bandyopadhyay et al., *Nature Photonics* 18, 1335–1343 (2024)**. We first replicated FICONN's MZI mesh, NOFU microring activation, thermal crosstalk model, and forward-only training protocol, and then extended those building blocks into the multi-stage convolutional **PCNN** architecture with WDM pooling, depthwise-separable convolutions, and hybrid *ex-situ* / *in-situ* training.

![PCNN Block Diagram](assets/block_diagram_pcnn.png)

---

## Key Modules (Start Here for MZI / PIC Review)

| Module | Purpose |
| :--- | :--- |
| [`src/photonic_cnn/nonidealities.py`](src/photonic_cnn/nonidealities.py) | Parametric physical non-ideality models: waveguide propagation loss (`α` dB/cm), MZI excess insertion loss (`dB/MZI`), and Gaussian fabrication phase disorder (`σ_θ`, `σ_φ`). |
| [`src/photonic_cnn/layout.py`](src/photonic_cnn/layout.py) | Rectangular Clements MZI meshes (`RectangularCMXU`), 9→1 MZI combiner trees (`MZITree9x1`), WDM pooling, microring NOFU activation, O/E/O interface, and nearest-neighbor thermal crosstalk matrix. |
| [`src/photonic_cnn/benchmarks.py`](src/photonic_cnn/benchmarks.py) | Monte Carlo Haar-random 10×10 Clements MZI mesh fidelity benchmark (`Direct` vs. SPSA-`Corrected` phase programming under noise and thermal crosstalk). |
| [`src/photonic_cnn/core.py`](src/photonic_cnn/core.py) | End-to-end 7-stage `PCNN` hardware simulator (1,796 trainable parameters). |
| [`src/photonic_cnn/digital_twin.py`](src/photonic_cnn/digital_twin.py) | Differentiable PyTorch twin (`complex128`) with `PhaseNoiseAugmentation` for *ex-situ* GPU pre-training and custom image-folder training. |
| [`src/photonic_cnn/in_situ.py`](src/photonic_cnn/in_situ.py) | Backpropagation-free *in-situ* SPSA & finite-difference fine-tuning with Adam warm restarts and layer-wise learning rates. |
| [`tests/test_twin_parity.py`](tests/test_twin_parity.py) | Layer-by-layer numerical parity checks between the NumPy hardware simulator and PyTorch digital twin. |
| [`examples/gds_prototype/`](examples/gds_prototype/README.md) | **Early exploratory GDSFactory PCell prototype** (`ficonn_layout_gdsfactory.py` + `full_onn.gds`) — explicitly labeled as *not* DRC/LVS-signed-off or tape-out-ready. |

---

## Architecture Summary

Exact component counts from `PCNN(n_classes=10)` (verified by `tests/test_core_and_nonidealities.py`):

| Stage | Photonic Block | MZIs / Units | Trainable Params |
| :--- | :--- | :---: | :---: |
| **Conv1** | 10×10 Clements CMXU (3×3 delay-line taps → 4 channels) | 45 MZIs | 100 |
| **Pool1** | All-optical 2×2 max pooling (bistable disks + GST) | — | — |
| **Conv2A** | Depthwise 4 × (9→1 binary MZI combiner trees) | 32 MZIs (4×8) | 64 |
| **Conv2B** | Pointwise 8×8 Clements CMXU (4→8 channels) | 28 MZIs | 64 |
| **Pool2** | WDM-multiplexed 2×2 max pooling (8 C-band wavelengths) | — | — |
| **FC1** | MMI tree (200→32, 168 MMIs) + 32×32 Clements CMXU | 496 MZIs + 168 MMIs | 1,360 |
| **NOFU** | 32 microring nonlinear activation units | 32 rings | 64 |
| **FC2** | MMI tree (32→10, 22 MMIs) + 10×10 Clements CMXU | 45 MZIs + 22 MMIs | 144 |
| **Total** | **646 MZIs + 190 MMIs + 32 NOFU rings** | | **1,796** |

---

## Installation

From GitHub (or locally while PyPI release is finalized):

```bash
git clone https://github.com/saurabhrthakur/photonic-cnn.git
cd photonic-cnn
pip install -e .
```

Optional extras:

```bash
pip install -e ".[torch]"    # PyTorch differentiable digital twin & parity tests
pip install -e ".[vision]"   # PyTorch + torchvision
pip install -e ".[gds]"      # GDSFactory for exploring examples/gds_prototype/
pip install -e ".[dev]"      # pytest, build, twine
```

*(Pure-NumPy simulation, bundled checkpoints, non-ideality sweeps, CMXU benchmarks, and power estimation require no PyTorch or TensorFlow.)*

---

## Quickstart

### 1. Run Inference in Python (with Bundled Checkpoints)

Three checkpoints are bundled inside `photonic_cnn.weights`:
- `"pretrained"` — *ex-situ* PyTorch digital twin (`97.45%` on MNIST test set)
- `"pretrained_noise_augmented"` — noise-augmented pre-training checkpoint
- `"finetuned"` — *in-situ* SPSA fine-tuned checkpoint (`94.49%` under full non-idealities + crosstalk `XT=0.10`)

```python
import numpy as np
from photonic_cnn import NonIdealityConfig, load_pretrained_pcnn

pcnn = load_pretrained_pcnn(
    checkpoint="finetuned",
    nonideality_cfg=NonIdealityConfig.full(sigma_theta=0.02, sigma_phi=0.05),
    crosstalk_factor=0.10,
)

image = np.random.rand(28, 28)  # or load_image_grayscale("digit.png", invert=True)
probs = pcnn.forward(image)
print(f"Predicted class: {probs.argmax()} ({probs.max() * 100:.2f}%)")
```

### 2. CLI Commands

```bash
# 10x10 Clements MZI mesh fidelity benchmark (500 random unitaries)
pcnn-cmxu-bench --trials 500 --sigma 0.04 --crosstalk 0.05 --output cmxu_fidelity_histogram.png

# Bottom-up power, latency, and energy benchmark
pcnn-power

# Transfer pre-trained PyTorch phases to hardware simulator & evaluate on MNIST
pcnn-transfer --weights pretrained --n-test 1000 --sweep-n 200

# In-situ SPSA fine-tuning under full hardware non-idealities
pcnn-finetune --profile full --crosstalk 0.10 --steps 500 --n-eval 10000 --weights pretrained

# Pre-train differentiable PyTorch digital twin (requires .[torch])
pcnn-train --epochs 50 --batch-size 32 --noise-augment
```

### 3. Train on Your Own Images

Organize up to 10 class subfolders (`my_data/<class_name>/*.png`) and run:

```bash
python examples/train_custom_images.py --data-dir ./my_data --epochs 20 --output custom_phases.npz
python examples/quickstart_inference.py --image ./my_data/class_0/sample.png --checkpoint custom_phases.npz
```

### 4. Sweep Physical Non-Idealities

```bash
python examples/evaluate_nonidealities.py
```

---

## Published Simulation Results (MNIST, 10,000 Test Images)

| Stage / Hardware Profile | Test Accuracy |
| :--- | :---: |
| PyTorch digital twin (*ex-situ* pre-training) | **97.45%** |
| Ideal hardware transfer (no non-idealities) | **84.96%** |
| Full hardware (`α=2.0 dB/cm`, `0.2 dB/MZI`, `σ_θ=0.02`, `σ_φ=0.05 rad`, `XT=0.10`) | **83.54%** |
| Post *in-situ* SPSA fine-tuning (best checkpoint, step 300) | **94.49%** (`+10.95%` recovery) |

![PCNN Training and SPSA Recovery](assets/pcnn_training_combined.png)

![10x10 CMXU Fidelity Benchmark](assets/cmxu_fidelity_histogram.png)

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

`tests/test_twin_parity.py` automatically skips when PyTorch is not installed.

---

## Acknowledgments & References

This work builds directly upon our replication of the **FICONN** model presented by Bandyopadhyay et al.:

- **Foundational Reference:** Bandyopadhyay, S., Sludds, A., Krastanov, S., Hamerly, R., Harris, N., Bunandar, D., Streshinsky, M., Hochberg, M., & Englund, D. *"Single-chip photonic deep neural network with forward-only training."* **Nature Photonics**, 18(12), 1335–1343 (2024).

## Citation & License

Released under the [MIT License](LICENSE). If you use this code in your research, please cite:

```bibtex
@misc{ranjan2026pcnn,
  title  = {Photonic convolutional neural network with pre-trained in situ training},
  author = {Ranjan, Saurabh and Thakral, Sonika and Sehgal, Amit},
  year   = {2026},
  url    = {https://github.com/saurabhrthakur/photonic-cnn}
}
```

Contact: `saurabh.22549@sscbs.du.ac.in`

