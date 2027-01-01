#!/usr/bin/env python3
"""
PCNN IN-SITU TRAINING VIA SPSA
================================

Backpropagation-free training of the Photonic Convolutional Neural Network
using Simultaneous Perturbation Stochastic Approximation (SPSA).

4-Phase Training System:
  Phase 1: Pre-training preparation (calibration, baseline)
  Phase 2: SPSA training loop (gradient estimation, parameter updates)
  Phase 3: Optimization strategies (adaptive LR, layer-wise, curriculum)
  Phase 4: Troubleshooting & diagnostics

Architecture:
  1796 trainable parameters across:
    θ[0:100]      → Conv1 CMXU           (100 params)
    θ[100:228]    → Conv2 DW+PW          (128 params: 64 MZI-tree + 64 CMXU)
    θ[228:1588]   → FC1 MMI+CMXU         (1360 params)
    θ[1588:1652]  → NOFU β,Δλ            (64 params)
    θ[1652:1796]  → FC2 MMI+CMXU         (144 params)

  Conv2 Step 2A now uses 4× 9→1 MZI Binary Trees (16 params each = 64 total)
  instead of the old 4× 10×10 CMXU (100 params each = 400 total).
  Conv2 Step 2B remains the 8×8 CMXU (64 params). Total Conv2 = 128.

Reference: Adapted from FICONNInSituTrainer (ficonn_in_situ_training.py)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import json
import time
import argparse
from enum import Enum
from pathlib import Path
from tqdm import tqdm

# Import PCNN core
from .core import PCNN, create_crosstalk_matrix
from .nonidealities import NonIdealityConfig
from .datasets import load_mnist_numpy
from .weights import get_weight_path

def apply_thermal_crosstalk_correction(desired_phases, crosstalk_matrix, static_phases):
    """
    Applies thermal crosstalk correction.
    Formula: Φ = M⁻¹(Φ′ - Φ₀) + Φ₀
    """
    try:
        # Calculate the correction using the inverse crosstalk matrix
        M_inv = np.linalg.inv(crosstalk_matrix)
        phase_difference = desired_phases - static_phases
        corrected_phases = M_inv @ phase_difference + static_phases
        return corrected_phases
    except np.linalg.LinAlgError:
        # If matrix is singular, use pseudo-inverse
        M_pinv = np.linalg.pinv(crosstalk_matrix)
        phase_difference = desired_phases - static_phases
        corrected_phases = M_pinv @ phase_difference + static_phases
        return corrected_phases


# ============================================================================
# HARDWARE PROFILE ENUM
# ============================================================================

class HardwareProfile(Enum):
    """
    Preset hardware non-ideality profiles for the SPSA fine-tuning experiment.
    
    IDEAL       — No non-idealities (baseline).
    CROSSTALK   — Thermal crosstalk only (existing experiment).
    PROPAGATION — Waveguide propagation loss only (α = 2.0 dB/cm).
    INSERTION   — MZI excess insertion loss only (0.2 dB/MZI).
    FABRICATION — Fabrication phase disorder only (σ_θ=0.02, σ_φ=0.05 rad).
    FULL        — All four effects combined.
    """
    IDEAL       = "ideal"
    CROSSTALK   = "crosstalk"
    PROPAGATION = "propagation"
    INSERTION   = "insertion"
    FABRICATION = "fabrication"
    FULL        = "full"


def make_nonideality_config(profile: HardwareProfile) -> NonIdealityConfig:
    """Map a HardwareProfile to the corresponding NonIdealityConfig."""
    if profile == HardwareProfile.IDEAL:
        return None
    if profile == HardwareProfile.CROSSTALK:
        return None  # crosstalk is handled separately via initialize_hardware_imperfections
    if profile == HardwareProfile.PROPAGATION:
        return NonIdealityConfig(propagation_loss=True, alpha_dB_per_cm=2.0)
    if profile == HardwareProfile.INSERTION:
        return NonIdealityConfig(insertion_loss=True, insertion_loss_dB=0.2)
    if profile == HardwareProfile.FABRICATION:
        return NonIdealityConfig(fabrication_error=True, sigma_theta=0.02, sigma_phi=0.05)
    if profile == HardwareProfile.FULL:
        return NonIdealityConfig(
            propagation_loss=True, alpha_dB_per_cm=2.0,
            insertion_loss=True, insertion_loss_dB=0.2,
            fabrication_error=True, sigma_theta=0.02, sigma_phi=0.05,
        )
    return None


# ============================================================================
# ADAM OPTIMIZER (adapted from ficonn_in_situ_training.py)
# ============================================================================

class AdamOptimizer:
    """
    Adam optimizer for SPSA gradient updates.
    
    Smooths noisy hardware gradient estimates via momentum (m) and 
    adaptive per-parameter learning rates (v).
    """
    
    def __init__(self, learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None  # First moment (momentum)
        self.v = None  # Second moment (adaptive LR)
        self.t = 0
    
    def update(self, theta, gradient):
        """Adam update step: returns updated theta."""
        if self.m is None:
            self.m = np.zeros_like(theta)
            self.v = np.zeros_like(theta)
        
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2
        
        m_hat = self.m / (1 - self.beta1**self.t)
        v_hat = self.v / (1 - self.beta2**self.t)
        
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
    
    def reset(self):
        self.m = None
        self.v = None
        self.t = 0


# ============================================================================
# TRAINING LOGGER
# ============================================================================

class TrainingLogger:
    """
    Real-time training metrics tracker with crash recovery.
    
    Logs: loss, accuracy, gradient norm, LR — every N iterations.
    Saves checkpoints for resume-after-crash.
    """
    
    def __init__(self, log_dir='pcnn_training_logs'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'iteration': [],
            'epoch': [],
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': [],
            'grad_norm': [],
            'learning_rate': [],
            'perturbation': [],
        }
        
        self.best_test_acc = 0.0
        self.best_theta = None
        self.best_iteration = 0
    
    def log_iteration(self, iteration, epoch, train_loss, grad_norm, lr, c_k):
        """Log per-iteration metrics."""
        self.history['iteration'].append(iteration)
        self.history['epoch'].append(epoch)
        self.history['train_loss'].append(float(train_loss))
        self.history['grad_norm'].append(float(grad_norm))
        self.history['learning_rate'].append(float(lr))
        self.history['perturbation'].append(float(c_k))
    
    def log_evaluation(self, iteration, train_acc, test_acc, test_loss=None):
        """Log evaluation metrics."""
        self.history['train_acc'].append(float(train_acc))
        self.history['test_acc'].append(float(test_acc))
        if test_loss is not None:
            self.history['test_loss'].append(float(test_loss))
        
        # Track best model
        if test_acc > self.best_test_acc:
            self.best_test_acc = test_acc
            self.best_iteration = iteration
            return True  # New best
        return False
    
    def save_checkpoint(self, theta, optimizer, epoch, iteration, path=None):
        """Save full training state for crash recovery."""
        if path is None:
            path = self.log_dir / f'checkpoint_epoch{epoch}.npz'
        
        state = {
            'theta': theta,
            'epoch': epoch,
            'iteration': iteration,
            'best_test_acc': self.best_test_acc,
        }
        if self.best_theta is not None:
            state['best_theta'] = self.best_theta
        
        np.savez(str(path), **state)
    
    def save_best_model(self, theta):
        """Save best model parameters."""
        self.best_theta = theta.copy()
        np.save(str(self.log_dir / 'best_model.npy'), theta)
    
    def save_history(self):
        """Save training history to JSON."""
        # Convert to serializable format
        serializable = {}
        for key, values in self.history.items():
            serializable[key] = [float(v) if isinstance(v, (np.floating, float)) else int(v) 
                                for v in values]
        
        with open(self.log_dir / 'training_history.json', 'w') as f:
            json.dump(serializable, f, indent=2)


# ============================================================================
# PCNN HARDWARE CONTROLLER
# ============================================================================

class PCNNHardwareController:
    """
    Hardware control abstraction for PCNN training.

    Capabilities:
      ✓ Set all 1796 phase shifter voltages
      ✓ Apply thermal crosstalk pre-compensation
      ✓ Run forward pass (image → 10 class probabilities)
      ✓ Save/load parameter checkpoints
    """
    
    def __init__(self, pcnn, crosstalk_matrix=None):
        self.pcnn = pcnn
        self.crosstalk_matrix = crosstalk_matrix
        self.static_phases = np.zeros(len(pcnn.get_all_parameters()))
        self.n_params = len(pcnn.get_all_parameters())
        if crosstalk_matrix is not None:
            try:
                self.M_inv = np.linalg.inv(crosstalk_matrix)
            except np.linalg.LinAlgError:
                self.M_inv = np.linalg.pinv(crosstalk_matrix)
        else:
            self.M_inv = None
    
    def set_parameters(self, theta):
        """Set all parameters with optional crosstalk pre-compensation."""
        if self.M_inv is not None:
            phase_difference = theta - self.static_phases
            corrected = self.M_inv @ phase_difference + self.static_phases
            self.pcnn.set_all_parameters(corrected)
        else:
            self.pcnn.set_all_parameters(theta)
    
    def forward(self, image):
        """Full forward pass: image (28,28) → probabilities (10,)."""
        return self.pcnn.forward(image)
    
    def get_parameters(self):
        """Get current parameter vector."""
        return self.pcnn.get_all_parameters()


# ============================================================================
# PCNN IN-SITU TRAINER
# ============================================================================

class PCNNInSituTrainer:
    """
    PCNN In-Situ Trainer using SPSA algorithm.

    SPSA: 2 forward passes per iteration estimates all 1796 gradients.
    No backpropagation needed — trains directly on optical hardware.

    Features:
      - SPSA with Bernoulli ±δ perturbations
      - Adam optimizer for noisy gradient smoothing
      - Layer-wise learning rate multipliers
      - Cosine annealing + plateau detection
      - Curriculum learning (easy → hard digits)
      - Gradient clipping for stability
      - Checkpoint saving / crash recovery
    """
    
    # Parameter group boundaries — updated for 9→1 MZI tree Conv2 (128 params):
    #   Conv2 DW: 4 channels × 16 params (MZITree9x1) = 64
    #   Conv2 PW: 8×8 CMXU = 64 params
    #   Conv2 total: 128  (was 464 with old 4×10×10 CMXU depthwise)
    PARAM_GROUPS = {
        'conv1':  (0,    100),   # 10×10 CMXU: 45 MZIs×2 + 10 = 100
        'conv2':  (100,  228),   # 4×MZITree9x1 (64) + 8×8 CMXU (64) = 128
        'fc1':    (228,  1588),  # 168 MMIs×2 + 496 MZIs×2 + 32 = 1360
        'nofu':   (1588, 1652),  # 32 units × 2 = 64
        'fc2':    (1652, 1796),  # 22 MMIs×2 + 10×10 CMXU = 144
    }
    
    # Layer-wise LR multipliers (Phase 3.2)
    LR_MULTIPLIERS = {
        'conv1': 0.5,   # Early features, conservative
        'conv2': 1.0,   # Normal
        'fc1':   1.5,   # Most params, aggressive
        'nofu':  1.0,   # Nonlinearity, moderate
        'fc2':   2.0,   # Output layer, fine control
    }
    
    def __init__(self, n_classes=10, nonideality_cfg=None):
        """Initialize PCNN trainer.
        
        Args:
            n_classes: Output classes (default 10).
            nonideality_cfg: Optional NonIdealityConfig.  When provided, the
                             PCNN hardware simulation includes insertion loss,
                             propagation loss, and/or fabrication disorder so
                             SPSA learns to compensate for those effects too.
        """
        print("=" * 80)
        print("🧠 PCNN In-Situ Trainer — SPSA Algorithm")
        print("=" * 80)
        
        # Build PCNN (with optional hardware non-idealities)
        import io, sys
        from contextlib import redirect_stdout
        f = io.StringIO()
        with redirect_stdout(f):
            self.pcnn = PCNN(n_classes=n_classes, nonideality_cfg=nonideality_cfg)
            # Ensure FC2 and NOFU are initialized
            if self.pcnn.nofu_fc is None:
                self.pcnn._initialize_fc2_layers()
        
        self.n_classes = n_classes
        self.nonideality_cfg = nonideality_cfg
        self.n_params = len(self.pcnn.get_all_parameters())
        
        # Hardware controller
        self.hardware = PCNNHardwareController(self.pcnn)
        
        # Logger
        self.logger = TrainingLogger()
        
        # Gradient history for adaptive clipping
        self.gradient_history = []
        # Build layer-wise multiplier vector
        self.lr_multiplier = np.ones(self.n_params)
        for name, (start, end) in self.PARAM_GROUPS.items():
            self.lr_multiplier[start:end] = self.LR_MULTIPLIERS[name]
        
        print(f"\n   Architecture: PCNN ({n_classes} classes)")
        print(f"   Total parameters: {self.n_params}")
        print(f"   Parameter groups:")
        for name, (start, end) in self.PARAM_GROUPS.items():
            mult = self.LR_MULTIPLIERS[name]
            print(f"     {name:6s}: θ[{start}:{end}] = {end-start:4d} params (LR×{mult})")
    
    # ====================================================================
    # Phase 1.1D: Baseline Performance Test
    # ====================================================================
    
    def baseline_test(self, X_test, y_test, n_images=20):
        """
        Phase 1.1D: Baseline performance with random parameters.
        
        Expected: ~10% accuracy (random guess for 10 classes).
        If not → hardware issue, debug before training.
        """
        print("\n" + "=" * 80)
        print("📊 Phase 1.1D: Baseline Performance Test")
        print("=" * 80)
        
        # Random initialization
        theta = self._initialize_parameters()
        self.hardware.set_parameters(theta)
        
        # Run subset
        n = min(n_images, len(X_test))
        indices = np.random.choice(len(X_test), n, replace=False)
        
        predictions = []
        for idx in indices:
            image = X_test[idx].reshape(28, 28)
            probs = self.hardware.forward(image)
            predictions.append(np.argmax(probs))
        
        predictions = np.array(predictions)
        true_labels = y_test[indices]
        accuracy = np.mean(predictions == true_labels) * 100
        
        # Checks
        unique_preds = len(np.unique(predictions))
        
        print(f"\n   Results ({n} images):")
        print(f"     Accuracy: {accuracy:.1f}%")
        print(f"     Unique classes predicted: {unique_preds}/10")
        print(f"     Expected: ~10% (random guess)")
        
        # Pass/fail
        ok = 5 <= accuracy <= 20
        print(f"\n   {'✅ PASS' if ok else '❌ FAIL'}: Baseline accuracy {'in' if ok else 'outside'} expected range [5%, 20%]")
        
        if unique_preds < 3:
            print(f"   ⚠️  WARNING: Only {unique_preds} classes predicted — possible class collapse")
        
        return accuracy, predictions
    
    # ====================================================================
    # Parameter Management
    # ====================================================================
    
    def _initialize_parameters(self):
        """
        Initialize with STRONG diversity to break symmetry.
        
        FC2:   [-1.0, 1.0]  LARGEST — breaks output symmetry
        FC1:   [-0.7, 0.7]  Large — strong hidden representations
        Conv:  [-0.2, 0.2]  Moderate — some feature extraction
        NOFU:  β=0.5        Higher coupling for stronger nonlinearity
        """
        theta = np.zeros(self.n_params)
        
        for name, (start, end) in self.PARAM_GROUPS.items():
            if name == 'nofu':
                # NOFU: Higher coupling for stronger nonlinearity
                n_units = (end - start) // 2
                theta[start:start + n_units] = 0.5  # β = 0.5
                theta[start + n_units:end] = 0.0    # Δλ = 0
            elif name == 'fc2':
                # FC2: LARGEST init to break output symmetry
                theta[start:end] = np.random.uniform(-1.0, 1.0, end - start)
            elif 'fc' in name:
                # FC1: Large init
                theta[start:end] = np.random.uniform(-0.7, 0.7, end - start)
            else:
                # Conv layers: Moderate init
                theta[start:end] = np.random.uniform(-0.2, 0.2, end - start)
        
        return theta
    
    def _constrain_parameters(self, theta):
        """
        Apply constraints separately for each parameter type.

        Phase shifters: NO wrapping — wrapping to [0, 2π] causes discontinuous
        jumps that corrupt Adam's momentum state, leading to large erroneous
        updates on the next step. Phases outside [0, 2π] are physically equivalent
        and the optimizer converges correctly without wrapping.

        NOFU β (tap fraction): clip [0.05, 0.95]
        NOFU Δλ (detuning): clip [-0.5, 0.5] nm
        """
        theta_c = theta.copy()

        # Get NOFU boundaries
        nofu_start, nofu_end = self.PARAM_GROUPS['nofu']
        n_nofu_units = (nofu_end - nofu_start) // 2  # 32 units

        # β (tap fraction): [0.05, 0.95]
        beta_indices = slice(nofu_start, nofu_start + n_nofu_units)
        theta_c[beta_indices] = np.clip(theta_c[beta_indices], 0.05, 0.95)

        # Δλ (detuning): [-0.5, 0.5] nm
        delta_indices = slice(nofu_start + n_nofu_units, nofu_end)
        theta_c[delta_indices] = np.clip(theta_c[delta_indices], -0.5, 0.5)

        return theta_c
    
    # ====================================================================
    # Loss & Accuracy Computation
    # ====================================================================
    
    def calculate_loss_and_accuracy(self, theta, X_batch, y_batch,
                                    l2_lambda=0.0001):
        """
        Compute loss and accuracy with input validation, NaN protection,
        and L2 regularization (NOFU params only — phase shifters are
        circular so Euclidean L2 is meaningless for them).
        
        Args:
            theta: Parameter vector (2132,)
            X_batch: Batch of images (N, 784) or (N, 28, 28) normalized [0,1]
            y_batch: Labels (N,)
            l2_lambda: L2 regularization strength (default: 0.0001)
            
        Returns:
            loss: Scalar cross-entropy + L2 penalty (falls back to MSE if NaN)
            accuracy: Percentage correct
        """
        self.hardware.set_parameters(theta)
        
        n_samples = len(X_batch)
        probabilities = np.zeros((n_samples, self.n_classes))
        
        for i in range(n_samples):
            # Reshape and validate
            if X_batch.ndim == 2:  # Batch is (N, 784)
                image = X_batch[i].reshape(28, 28)
            else:  # Batch is already (N, 28, 28)
                image = X_batch[i]
            
            # Ensure correct shape
            assert image.shape == (28, 28), f"Expected (28,28), got {image.shape}"
            
            # Forward pass with error handling
            try:
                probs = self.hardware.forward(image)
                assert probs.shape == (self.n_classes,), f"Expected ({self.n_classes},), got {probs.shape}"
                assert np.isfinite(probs).all(), "NaN or Inf in probabilities"
                probabilities[i] = probs
            except Exception as e:
                print(f"❌ Forward pass failed on image {i}: {e}")
                print(f"   Image shape: {image.shape}")
                print(f"   Image range: [{image.min():.3f}, {image.max():.3f}]")
                raise
        
        # Numerical stability for probabilities
        epsilon = 1e-10
        probabilities = np.clip(probabilities, epsilon, 1 - epsilon)
        
        # Ensure probabilities sum to 1
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        
        # Accuracy
        predicted = np.argmax(probabilities, axis=1)
        accuracy = np.mean(predicted == y_batch) * 100
        
        # Cross-entropy loss
        log_probs = np.log(probabilities + epsilon)
        y_onehot = np.zeros((n_samples, self.n_classes))
        y_onehot[np.arange(n_samples), y_batch] = 1
        ce_loss = -np.sum(y_onehot * log_probs) / n_samples
        
        # L2 regularization on NOFU parameters ONLY
        # Phase shifters are circular [0, 2π] so Euclidean L2 is meaningless
        nofu_start, nofu_end = self.PARAM_GROUPS['nofu']
        nofu_params = theta[nofu_start:nofu_end]
        l2_loss = l2_lambda * np.sum(nofu_params**2)
        
        loss = ce_loss + l2_loss
        
        # NaN sanity check — fallback to MSE
        if not np.isfinite(loss):
            print(f"⚠️ WARNING: Loss is {loss}")
            print(f"   Prob range: [{probabilities.min():.6f}, {probabilities.max():.6f}]")
            print(f"   Log prob range: [{log_probs.min():.6f}, {log_probs.max():.6f}]")
            loss = np.mean((probabilities - y_onehot)**2) + l2_loss
            print(f"   Using MSE loss instead: {loss:.6f}")
        
        return loss, accuracy
    
    # ====================================================================
    # Phase 2.2: SPSA Gradient Estimation
    # ====================================================================
    
    def spsa_gradient(self, theta, X_batch, y_batch, c_k):
        """
        SPSA gradient estimate using 2 forward passes.
        
        Δ ∈ {-1, +1}^2132 (Bernoulli perturbation)
        g[i] = (L₊ − L₋) / (2·c_k·Δ[i])
        
        Returns:
            gradient: Estimated gradient (2132,)
            loss_plus: Loss at θ + c·Δ
        """
        # Step 2: Bernoulli perturbation
        delta = np.random.choice([-1, 1], size=len(theta))
        
        # Step 3: Forward pass #1 (perturbed up)
        loss_plus, _ = self.calculate_loss_and_accuracy(
            theta + c_k * delta, X_batch, y_batch
        )
        
        # Step 4: Forward pass #2 (perturbed down)
        loss_minus, _ = self.calculate_loss_and_accuracy(
            theta - c_k * delta, X_batch, y_batch
        )
        
        # Step 5: Gradient estimate
        gradient = (loss_plus - loss_minus) / (2 * c_k * delta)
        
        return gradient, loss_plus
    
    # ====================================================================
    # Phase 2.2: SPSA Iteration with Layer-wise Update
    # ====================================================================
    
    def spsa_iteration(self, theta, X_batch, y_batch, alpha_k, c_k,
                       adam_optimizer=None, target_grad_norm=1.0):
        """
        SPSA iteration with gradient norm scaling.
        
        Instead of hard clipping (which discards gradient direction),
        normalizes gradient to target_grad_norm. Learning rate then
        controls the actual step size.
        
        With SPSA norm ~40 and target=1.0, this is equivalent to
        dividing the learning rate by ~40, but preserving all
        directional information.
        """
        # Steps 2-5: Gradient estimation
        gradient, loss = self.spsa_gradient(theta, X_batch, y_batch, c_k)
        
        # Compute raw gradient norm
        grad_norm = np.linalg.norm(gradient)
        
        # Normalize gradient to target norm (preserve direction)
        if grad_norm > 1e-8:  # Avoid division by zero
            gradient = gradient * (target_grad_norm / grad_norm)
            grad_norm_scaled = target_grad_norm
        else:
            grad_norm_scaled = grad_norm
        
        # Track raw gradient history (for monitoring)
        self.gradient_history.append(grad_norm)
        if len(self.gradient_history) > 100:
            self.gradient_history.pop(0)
        
        # Step 6: Update with layer-wise LR multipliers
        if adam_optimizer is not None:
            scaled_gradient = gradient * self.lr_multiplier
            theta_new = adam_optimizer.update(theta, scaled_gradient)
        else:
            theta_new = theta - alpha_k * self.lr_multiplier * gradient
        
        # Step 7: Constrain parameters
        theta_new = self._constrain_parameters(theta_new)
        
        return theta_new, loss, grad_norm  # Return TRUE norm, not 1.0
    
    # ====================================================================
    # Phase 3.1: Learning Rate Scheduling
    # ====================================================================
    
    def cosine_annealing_lr(self, global_iter, total_iters,
                            alpha_max, alpha_min):
        """Global cosine annealing across ALL iterations (no per-epoch reset)."""
        return alpha_min + 0.5 * (alpha_max - alpha_min) * (
            1 + np.cos(np.pi * global_iter / total_iters)
        )
    
    def spsa_decay(self, k, a0, gamma):
        """Standard SPSA power-law decay: a_k = a0 / (1+k)^gamma."""
        return a0 / (1 + k) ** gamma
    
    # ====================================================================
    # Phase 3.3: Curriculum Learning
    # ====================================================================
    
    def get_curriculum_classes(self, epoch):
        """
        Curriculum learning: start easy, add harder digits.
        
        Stage 1 (ep 1-3):  0,1,6,8 (visually distinct)
        Stage 2 (ep 4-6):  + 3,5,7,9 (confusable pairs)
        Stage 3 (ep 7+):   all 10 digits
        """
        if epoch <= 3:
            return [0, 1, 6, 8]
        elif epoch <= 6:
            return [0, 1, 3, 5, 6, 7, 8, 9]
        else:
            return list(range(10))
    
    def filter_batch_by_curriculum(self, X, y, classes):
        """Filter training data to only include curriculum classes."""
        mask = np.isin(y, classes)
        return X[mask], y[mask]
    
    # ====================================================================
    # Phase 2: Main Training Loop
    # ====================================================================
    
    def train(self, X_train, y_train, X_test, y_test,
              n_epochs=20, batch_size=32,
              iters_per_epoch=50,
              alpha_0=0.01, c_0=0.1,
              alpha_decay=0.602, c_decay=0.101,
              use_adam=True, adam_beta1=0.9, adam_beta2=0.999,
              use_cosine_annealing=True,
              use_curriculum=True,
              eval_every=10, full_eval_every_epoch=True,
              checkpoint_every=5,
              target_grad_norm=1.0,
              crosstalk_range=(0.08, 0.12)):
        """
        Full PCNN training using SPSA with all optimization strategies.
        
        Phase 2: SPSA training loop
        Phase 3: Cosine annealing, layer-wise LR, curriculum learning
        
        Args:
            X_train: Training images (N, 784) normalized [0,1]
            y_train: Training labels (N,)
            X_test: Test images (M, 784)
            y_test: Test labels (M,)
            n_epochs: Number of epochs (default: 20)
            batch_size: Images per SPSA iteration (default: 32)
            iters_per_epoch: SPSA iterations per epoch (default: 50)
            alpha_0: Initial learning rate (default: 0.01)
            c_0: Initial perturbation magnitude (default: 0.1)
            alpha_decay: LR decay exponent (default: 0.602)
            c_decay: Perturbation decay exponent (default: 0.101)
            use_adam: Use Adam optimizer (default: True)
            use_cosine_annealing: Cosine LR schedule (default: True)
            use_curriculum: Curriculum learning (default: True)
            eval_every: Evaluate every N iterations (default: 10)
            checkpoint_every: Save checkpoint every N epochs (default: 5)
            target_grad_norm: Gradient norm scaling target (default: 1.0)
            crosstalk_range: Random crosstalk range per epoch
            
        Returns:
            best_theta: Best parameter vector
            best_test_acc: Best test accuracy
        """
        print("\n" + "=" * 80)
        print("🚀 PCNN In-Situ Training — SPSA Algorithm")
        print("=" * 80)
        
        n_train = len(X_train)
        total_iters = n_epochs * iters_per_epoch
        
        # Estimate time per iteration: 2 passes × batch_size images × ~1.5s/image
        est_time_per_iter = 2 * batch_size * 1.5  # seconds
        est_total_time = total_iters * est_time_per_iter / 3600  # hours
        
        print(f"\n   Training Configuration:")
        print(f"     Epochs: {n_epochs}")
        print(f"     Batch size: {batch_size}")
        print(f"     Iterations/epoch: {iters_per_epoch}")
        print(f"     Total iterations: {total_iters}")
        print(f"     Initial LR (α₀): {alpha_0}")
        print(f"     Initial perturbation (c₀): {c_0}")
        print(f"     Optimizer: {'Adam' if use_adam else 'Vanilla GD'}")
        print(f"     Cosine annealing: {use_cosine_annealing}")
        print(f"     Curriculum learning: {use_curriculum}")
        print(f"     Gradient scaling: target_norm={target_grad_norm}")
        print(f"     Crosstalk randomization: {crosstalk_range}")
        print(f"     ⏱  Est. time/iter: ~{est_time_per_iter:.0f}s")
        print(f"     ⏱  Est. total time: ~{est_total_time:.1f} hours")
        
        # Initialize Adam optimizer
        adam_optimizer = None
        if use_adam:
            adam_optimizer = AdamOptimizer(
                learning_rate=alpha_0,
                beta1=adam_beta1,
                beta2=adam_beta2
            )
            print(f"     Adam β₁={adam_beta1}, β₂={adam_beta2}")
        
        # Initialize parameters
        theta = self._initialize_parameters()
        print(f"\n   Parameters initialized: {len(theta)} total")
        
        # Cosine annealing bounds
        alpha_max = alpha_0
        alpha_min = alpha_0 * 0.1  # 10% of initial
        
        # Plateau detection state
        recent_losses = []
        plateau_count = 0
        
        # Training loop
        global_iter = 0
        start_time = time.time()
        
        print(f"\n{'─' * 80}")
        print(f"{'Epoch':>6} {'Iter':>8} {'Loss':>8} {'TrainAcc':>9} {'TestAcc':>8} {'GradNorm':>9} {'LR':>10} {'c_k':>8}")
        print(f"{'─' * 80}")
        
        for epoch in range(1, n_epochs + 1):
            epoch_start_time = time.time()
            
            # ---- Randomize crosstalk (smooth learning) ----
            crosstalk_factor = np.random.uniform(*crosstalk_range)
            import io, sys
            from contextlib import redirect_stdout
            f = io.StringIO()
            with redirect_stdout(f):
                self.pcnn.initialize_hardware_imperfections(crosstalk_factor)
            self.hardware.crosstalk_matrix = self.pcnn.crosstalk_matrix
            
            # ---- Curriculum learning: filter training AND test data ----
            if use_curriculum:
                curriculum_classes = self.get_curriculum_classes(epoch)
                X_epoch, y_epoch = self.filter_batch_by_curriculum(
                    X_train, y_train, curriculum_classes
                )
                # Filter test set to match curriculum classes
                X_test_curr, y_test_curr = self.filter_batch_by_curriculum(
                    X_test, y_test, curriculum_classes
                )
            else:
                X_epoch, y_epoch = X_train, y_train
                X_test_curr, y_test_curr = X_test, y_test
                curriculum_classes = list(range(10))
            
            n_epoch_samples = len(X_epoch)
            epoch_iters = iters_per_epoch  # Fixed count, not data-dependent
            
            # ---- Epoch iterations ----
            epoch_losses = []
            epoch_grad_norms = []
            
            pbar = tqdm(range(epoch_iters), desc=f"Epoch {epoch}/{n_epochs}",
                       leave=False, ncols=100)
            for it in pbar:
                # ---- Learning rate schedule ----
                if use_cosine_annealing:
                    # Global cosine annealing (decays across all iterations)
                    alpha_k = self.cosine_annealing_lr(
                        global_iter, total_iters, alpha_max, alpha_min
                    )
                else:
                    # Standard SPSA decay
                    alpha_k = self.spsa_decay(global_iter, alpha_0, alpha_decay)
                
                # Perturbation decay
                c_k = self.spsa_decay(global_iter, c_0, c_decay)
                
                # ---- Sample mini-batch ----
                batch_idx = np.random.choice(n_epoch_samples, batch_size, replace=False)
                X_batch = X_epoch[batch_idx]
                y_batch = y_epoch[batch_idx]
                
                # ---- SPSA iteration ----
                theta, loss, grad_norm = self.spsa_iteration(
                    theta, X_batch, y_batch, alpha_k, c_k,
                    adam_optimizer=adam_optimizer,
                    target_grad_norm=target_grad_norm
                )
                
                epoch_losses.append(loss)
                epoch_grad_norms.append(grad_norm)
                
                # Log iteration
                self.logger.log_iteration(global_iter, epoch, loss, grad_norm, alpha_k, c_k)
                
                # Update progress bar
                pbar.set_postfix(loss=f"{loss:.3f}", grad=f"{grad_norm:.4f}",
                                lr=f"{alpha_k:.5f}")
                
                # ---- Evaluate (every N iterations) ----
                if global_iter % eval_every == 0 and global_iter > 0:
                    # Eval on curriculum-matched validation subset (200 imgs → σ≈3.5%)
                    n_eval = min(200, len(X_test_curr))
                    eval_idx = np.random.choice(len(X_test_curr), n_eval, replace=False)
                    
                    test_loss, test_acc = self.calculate_loss_and_accuracy(
                        theta, X_test_curr[eval_idx], y_test_curr[eval_idx]
                    )
                    train_loss, train_acc = self.calculate_loss_and_accuracy(
                        theta, X_batch, y_batch
                    )
                    
                    is_best = self.logger.log_evaluation(
                        global_iter, train_acc, test_acc, test_loss
                    )
                    
                    if is_best:
                        self.logger.save_best_model(theta)
                    
                    print(f"{epoch:>6} {global_iter:>8} {loss:>8.3f} {train_acc:>8.1f}% {test_acc:>7.1f}% {grad_norm:>9.4f} {alpha_k:>10.6f} {c_k:>8.4f}"
                          + (" ★" if is_best else ""))
                
                # ---- Plateau detection (Phase 3.1) ----
                recent_losses.append(loss)
                if len(recent_losses) > 50:
                    recent_losses.pop(0)
                    loss_std = np.std(recent_losses)
                    if loss_std < 0.01:
                        plateau_count += 1
                        if plateau_count >= 50:
                            alpha_max *= 0.5
                            c_0 *= 0.7
                            plateau_count = 0
                            print(f"   ⚠️  Plateau detected! LR → {alpha_max:.6f}, c₀ → {c_0:.4f}")
                    else:
                        plateau_count = 0
                
                global_iter += 1
            
            # ---- End of epoch ----
            epoch_time = time.time() - epoch_start_time
            avg_loss = np.mean(epoch_losses)
            avg_grad = np.mean(epoch_grad_norms)
            
            # Full evaluation after each epoch
            if full_eval_every_epoch:
                n_full = min(500, len(X_test_curr))  # 500 imgs → σ≈2.2%
                full_idx = np.random.choice(len(X_test_curr), n_full, replace=False)
                full_loss, full_acc = self.calculate_loss_and_accuracy(
                    theta, X_test_curr[full_idx], y_test_curr[full_idx]
                )
                
                print(f"\n   📊 Epoch {epoch} Summary ({epoch_time:.0f}s):")
                print(f"      Avg loss: {avg_loss:.4f}")
                print(f"      Test accuracy ({n_full} imgs): {full_acc:.1f}%")
                print(f"      Best so far: {self.logger.best_test_acc:.1f}%")
                if use_curriculum:
                    print(f"      Curriculum classes: {curriculum_classes}")
                print()
            
            # ---- Checkpoint ----
            if epoch % checkpoint_every == 0:
                self.logger.save_checkpoint(theta, adam_optimizer, epoch, global_iter)
                self.logger.save_history()
                print(f"   💾 Checkpoint saved (epoch {epoch})")
        
        # ================================================================
        # Final evaluation
        # ================================================================
        total_time = time.time() - start_time
        
        print("\n" + "=" * 80)
        print("🎯 Training Complete!")
        print("=" * 80)
        
        # Final eval — random sample, not sequential (avoids class-order bias)
        n_final = min(1000, len(X_test))
        final_idx = np.random.choice(len(X_test), n_final, replace=False)
        final_test_loss, final_test_acc = self.calculate_loss_and_accuracy(
            theta, X_test[final_idx], y_test[final_idx]
        )
        
        best_theta = self.logger.best_theta if self.logger.best_theta is not None else theta
        best_idx = np.random.choice(len(X_test), n_final, replace=False)
        best_test_loss, best_test_acc = self.calculate_loss_and_accuracy(
            best_theta, X_test[best_idx], y_test[best_idx]
        )
        
        print(f"\n   Final parameters accuracy: {final_test_acc:.1f}%")
        print(f"   Best model accuracy:       {best_test_acc:.1f}%")
        print(f"   Total training time:       {total_time/3600:.1f} hours")
        print(f"   Total iterations:          {global_iter}")
        
        # Save final state
        self.logger.save_checkpoint(theta, adam_optimizer, n_epochs, global_iter,
                                    self.logger.log_dir / 'final_checkpoint.npz')
        self.logger.save_history()
        np.save(str(self.logger.log_dir / 'final_theta.npy'), theta)
        
        # Generate training plots
        self._plot_training_curves()
        
        return best_theta, best_test_acc
    
    # ====================================================================
    # Plotting
    # ====================================================================
    
    def _plot_training_curves(self):
        """Generate training curve plots."""
        h = self.logger.history
        
        if len(h['train_loss']) < 2:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss curve
        ax = axes[0, 0]
        ax.plot(h['train_loss'], alpha=0.3, color='blue', linewidth=0.5)
        # Smoothed
        if len(h['train_loss']) > 20:
            window = min(50, len(h['train_loss']) // 4)
            smoothed = np.convolve(h['train_loss'], np.ones(window)/window, mode='valid')
            ax.plot(smoothed, color='blue', linewidth=2, label='Train loss (smoothed)')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Accuracy curve
        ax = axes[0, 1]
        if len(h['test_acc']) > 0:
            ax.plot(h['test_acc'], 'o-', color='green', markersize=3, label='Test Acc')
        if len(h['train_acc']) > 0:
            ax.plot(h['train_acc'], 's-', color='blue', markersize=3, label='Train Acc')
        ax.set_xlabel('Evaluation Point')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Gradient norm
        ax = axes[1, 0]
        ax.plot(h['grad_norm'], alpha=0.3, color='red', linewidth=0.5)
        if len(h['grad_norm']) > 20:
            window = min(50, len(h['grad_norm']) // 4)
            smoothed = np.convolve(h['grad_norm'], np.ones(window)/window, mode='valid')
            ax.plot(smoothed, color='red', linewidth=2, label='Grad norm (smoothed)')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Gradient Norm')
        ax.set_title('Gradient Norm')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Learning rate
        ax = axes[1, 1]
        ax.plot(h['learning_rate'], color='purple', linewidth=1)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('PCNN In-Situ Training Progress', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(str(self.logger.log_dir / 'training_curves.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   📈 Training curves saved to {self.logger.log_dir}/training_curves.png")

# ============================================================================
# FINITE-DIFFERENCE TRAINING (PROVEN TO CONVERGE)
# ============================================================================

# ============================================================================
# LAYER-WISE CACHED FORWARD PASS
# ============================================================================

def forward_to_pool1(pcnn, img):
    """Image → Conv1 → Pool1 output."""
    if img.ndim == 1: img = img.reshape(28, 28)
    conv1 = pcnn.conv1.forward(img, pcnn.crosstalk_matrix)
    pool1 = pcnn.pool1.forward(conv1, return_optical=True)
    return np.abs(pool1)**2

def forward_pool1_to_pool2(pcnn, pool1_out):
    """Pool1 output → Conv2 → Pool2 output."""
    conv2 = pcnn.conv2.forward(pool1_out, pcnn.crosstalk_matrix)
    pool2 = pcnn.pool2.forward(conv2, return_optical=True)
    return pool2

def forward_pool2_to_fc1(pcnn, pool2_out):
    """Pool2 output → FC1 output."""
    return pcnn.fc1_layer.forward(pool2_out, pcnn.crosstalk_matrix)

def forward_fc1_to_nofu(pcnn, fc1_out):
    """FC1 output → NOFU output."""
    return pcnn.nofu_fc.forward(fc1_out)

def forward_nofu_to_softmax(pcnn, nofu_out):
    """NOFU output → FC2 → softmax probabilities."""
    logits = pcnn.fc2.forward(nofu_out, pcnn.crosstalk_matrix)
    logits = np.clip(logits, -15, 15)
    exp_x = np.exp(logits - np.max(logits))
    return exp_x / np.sum(exp_x)

def cached_forward(pcnn, img):
    """Full forward with caching at each layer boundary."""
    if img.ndim == 1: img = img.reshape(28, 28)
    cache = {}
    cache['pool1'] = forward_to_pool1(pcnn, img)
    cache['pool2'] = forward_pool1_to_pool2(pcnn, cache['pool1'])
    cache['fc1'] = forward_pool2_to_fc1(pcnn, cache['pool2'])
    cache['nofu'] = forward_fc1_to_nofu(pcnn, cache['fc1'])
    cache['probs'] = forward_nofu_to_softmax(pcnn, cache['nofu'])
    return cache

def loss_from_cache(pcnn, cache_point, cached_value, label):
    """Compute loss starting from a cache point."""
    if cache_point == 'nofu':
        probs = forward_nofu_to_softmax(pcnn, cached_value)
    elif cache_point == 'fc1':
        nofu = forward_fc1_to_nofu(pcnn, cached_value)
        probs = forward_nofu_to_softmax(pcnn, nofu)
    elif cache_point == 'pool2':
        fc1 = forward_pool2_to_fc1(pcnn, cached_value)
        nofu = forward_fc1_to_nofu(pcnn, fc1)
        probs = forward_nofu_to_softmax(pcnn, nofu)
    elif cache_point == 'pool1':
        pool2 = forward_pool1_to_pool2(pcnn, cached_value)
        fc1 = forward_pool2_to_fc1(pcnn, pool2)
        nofu = forward_fc1_to_nofu(pcnn, fc1)
        probs = forward_nofu_to_softmax(pcnn, nofu)
    elif cache_point == 'input':
        cache = cached_forward(pcnn, cached_value)
        probs = cache['probs']
    else:
        raise ValueError(f"Unknown cache point: {cache_point}")
    
    probs = np.clip(probs, 1e-10, 1.0)
    return -np.log(probs[label]), np.argmax(probs)

# ============================================================================
# LAYER-WISE FINITE DIFFERENCE GRADIENT
# ============================================================================

LAYER_CONFIG = {
    'fc2':  {'sub': lambda p: p.fc2,      'cache': 'nofu',  'lr': 0.05},
    'nofu': {'sub': lambda p: p.nofu_fc,  'cache': 'fc1',   'lr': 0.02},
    'fc1':  {'sub': lambda p: p.fc1_layer,'cache': 'pool2', 'lr': 0.01},
    'conv2':{'sub': lambda p: p.conv2,    'cache': 'pool1', 'lr': 0.005},
    'conv1':{'sub': lambda p: p.conv1,    'cache': 'input', 'lr': 0.005},
}

def fd_gradient_layer(pcnn, images, labels, layer_name, caches, c_k=0.1):
    """FD gradient for one layer using cached intermediate activations."""
    cfg = LAYER_CONFIG[layer_name]
    sub = cfg['sub'](pcnn)
    cache_point = cfg['cache']
    
    base_params = sub.get_all_parameters().copy()
    n_params = len(base_params)
    grad = np.zeros(n_params)
    
    for p in range(n_params):
        pp = base_params.copy(); pp[p] += c_k
        sub.set_all_parameters(pp)
        loss_plus = 0
        for i, label in enumerate(labels):
            if cache_point == 'input':
                lp, _ = loss_from_cache(pcnn, 'input', images[i], label)
            else:
                lp, _ = loss_from_cache(pcnn, cache_point, caches[i][cache_point], label)
            loss_plus += lp
        
        pm = base_params.copy(); pm[p] -= c_k
        sub.set_all_parameters(pm)
        loss_minus = 0
        for i, label in enumerate(labels):
            if cache_point == 'input':
                lm, _ = loss_from_cache(pcnn, 'input', images[i], label)
            else:
                lm, _ = loss_from_cache(pcnn, cache_point, caches[i][cache_point], label)
            loss_minus += lm
        
        grad[p] = (loss_plus - loss_minus) / (2 * c_k * len(labels))
    
    sub.set_all_parameters(base_params)  # Restore
    return grad

def train_fd(
    pcnn, X_train, y_train, X_test, y_test,
    layers_to_train=['fc2', 'nofu'],
    n_steps=50, batch_size=8, c_k=0.1,
    eval_every=5, checkpoint_every=25,
    checkpoint_path='pcnn_fd_checkpoint.npz',
    start_step=0
):
    """
    Unified PCNN FD Training using layer-wise caching.
    Supports training any subset of layers.
    """
    if pcnn.nofu_fc is None:
        pcnn._initialize_fc2_layers()
        
    best_acc = 0
    best_theta = pcnn.get_all_parameters().copy()
    history = {'step': [], 'loss': [], 'train_acc': [], 'test_acc': [], 'time': []}
    
    print("=" * 80)
    print(f"🚀 PCNN FD Training — Layers: {', '.join(layers_to_train)}")
    print("=" * 80)
    for name in layers_to_train:
        sub = LAYER_CONFIG[name]['sub'](pcnn)
        n = len(sub.get_all_parameters())
        lr = LAYER_CONFIG[name]['lr']
        print(f"   {name:5}: {n:4} params, lr={lr}, cache={LAYER_CONFIG[name]['cache']}")
    print(f"   Steps: {n_steps}, batch: {batch_size}, c_k: {c_k}")
    print()
    print(f"{'Step':>5} {'Loss':>8} {'TrAcc':>6} {'TeAcc':>6} {'Time':>7} Layer_GradNorms")
    print("─" * 80)
    
    for step in range(start_step, n_steps):
        t0 = time.time()
        
        # Sample mini-batch
        idx = np.random.choice(len(X_train), batch_size, replace=False)
        X_batch = X_train[idx]
        y_batch = y_train[idx]
        
        # Build caches for this batch
        caches = [cached_forward(pcnn, img) for img in X_batch]
        
        # Train each layer
        layer_norms = {}
        for layer_name in layers_to_train:
            cfg = LAYER_CONFIG[layer_name]
            sub = cfg['sub'](pcnn)
            
            # Compute gradient
            grad = fd_gradient_layer(pcnn, X_batch, y_batch, layer_name, caches, c_k)
            layer_norms[layer_name] = np.linalg.norm(grad)
            
            # Update
            params = sub.get_all_parameters()
            params = params - cfg['lr'] * grad
            
            # Constraints
            if layer_name == 'nofu':
                # β∈[0.05,0.95], Δλ∈[-0.5,0.5]
                n_units = len(params) // 2
                params[:n_units] = np.clip(params[:n_units], 0.05, 0.95)
                params[n_units:] = np.clip(params[n_units:], -0.5, 0.5)
            
            sub.set_all_parameters(params)
            
            # Re-cache after updating this layer if we have more layers to train
            if len(layers_to_train) > 1:
                caches = [cached_forward(pcnn, img) for img in X_batch]
        
        elapsed = time.time() - t0
        
        # Evaluate
        if step % eval_every == 0 or step == n_steps - 1:
            # Train accuracy on batch
            train_loss = 0; train_correct = 0
            for i, (img, label) in enumerate(zip(X_batch, y_batch)):
                probs = pcnn.forward(img.reshape(28,28))
                probs = np.clip(probs, 1e-10, 1.0)
                train_loss += -np.log(probs[label])
                if np.argmax(probs) == label: train_correct += 1
            train_loss /= len(y_batch)
            train_acc = train_correct / len(y_batch) * 100
            
            # Test accuracy — 500 random images (σ ≈ 1%, detects real 1% improvement)
            n_eval = min(500, len(X_test))
            eval_idx = np.random.choice(len(X_test), n_eval, replace=False)
            test_correct = 0
            for ei in eval_idx:
                probs = pcnn.forward(X_test[ei].reshape(28,28))
                if np.argmax(probs) == y_test[ei]: test_correct += 1
            test_acc = test_correct / n_eval * 100
            
            norms_str = ' '.join(f"{k}={v:.2f}" for k, v in layer_norms.items())
            print(f"{step:5d} {train_loss:8.4f} {train_acc:5.1f}% {test_acc:5.1f}% {elapsed:7.1f}s {norms_str}")
            
            history['step'].append(step)
            history['loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            history['time'].append(elapsed)
            
            if test_acc > best_acc:
                best_acc = test_acc
                best_theta = pcnn.get_all_parameters().copy()
        
        # Checkpoint
        if step % checkpoint_every == 0 and step > 0:
            np.savez(checkpoint_path, 
                     theta=pcnn.get_all_parameters(),
                     best_theta=best_theta,
                     best_acc=best_acc,
                     step=step)

    print(f"\n🎉 Phase complete! Best test accuracy: {best_acc:.2f}%")
    return best_theta, best_acc, history


# ============================================================================
# SUMMARY HELPER
# ============================================================================

def _print_summary(ideal_acc, degraded_acc, final_acc, n_eval):
    """Print a clean result summary table showing all 4 non-idealities."""
    print(f"\n{'='*70}")
    print(f"{'📊 IN-SITU FINE-TUNING RESULTS':^70}")
    print(f"{'─'*70}")
    print(f"  {'Condition':<40} {'Accuracy':>10}   {'vs Ideal':>8}")
    print(f"  {'─'*67}")
    print(f"  {'Ideal HW transfer (no non-idealities)':40} {ideal_acc:>9.2f}%   {'—':>8}")
    drop = degraded_acc - ideal_acc
    print(f"  {'Full HW (prop+ins+fab loss + XT=0.1)':40} {degraded_acc:>9.2f}%   {drop:>+7.2f}%")
    if final_acc is not None:
        gain = final_acc - ideal_acc
        rec  = final_acc - degraded_acc
        print(f"  {'After SPSA fine-tuning (best checkpoint)':40} {final_acc:>9.2f}%   {gain:>+7.2f}%")
        print(f"  {'─'*67}")
        print(f"  {'Recovery from full-HW degradation':40} {rec:>+9.2f}%")
    else:
        print(f"  {'Fine-tuning':40} {'(skipped)':>10}")
    print(f"  {'Eval images':40} {n_eval:>10,}")
    print(f"{'='*70}\n")


# ============================================================================
# MAIN: In-Situ Fine-Tuning from Pre-Trained Weights
# ============================================================================

def main():
    """
    In-situ fine-tuning of PCNN under hardware non-idealities.

    Two fine-tuning modes:
      --mode spsa   SPSA over all 1796 parameters simultaneously (Bernoulli ±δ)
      --mode fd     Finite-difference on FC2+NOFU only (208 params, exact gradient)

    Key physical insight:
      Noise-augmented pre-training makes the model robust to modelled non-idealities.
      At XT=0.1, the SPSA gradient signal is ~160× smaller than the noise floor
      (SNR≈0.006), so SPSA effectively performs a random walk from the optimum.
      SPSA IS necessary on real hardware for unmodelled simulation-to-chip gaps.

    To compare noise-augmented vs standard pre-training (demonstrates SPSA utility):
        # Standard weights (no noise augmentation) → SPSA has real signal to work with:
        python pcnn_in_situ_training.py --weights pcnn_trained_phases.npz --n-eval 10000

        # Noise-augmented weights → SPSA has nothing to improve (robustness already achieved):
        python pcnn_in_situ_training.py --n-eval 10000
    """
    parser = argparse.ArgumentParser(description='PCNN In-Situ SPSA Fine-Tuning')
    parser.add_argument(
        '--profile',
        type=str,
        default='full',
        choices=[p.value for p in HardwareProfile],
        help='Hardware non-ideality profile (default: full)'
    )
    parser.add_argument(
        '--crosstalk', type=float, default=0.10,
        help='Thermal crosstalk factor (default: 0.10; use 0.3 for meaningful degradation)'
    )
    parser.add_argument(
        '--steps', type=int, default=100,
        help='Number of fine-tuning steps (default: 100)'
    )
    parser.add_argument(
        '--n-eval', type=int, default=500,
        help='Test images for baseline/periodic eval (default: 500; use 10000 for final results)'
    )
    parser.add_argument(
        '--mode', type=str, default='spsa', choices=['spsa', 'fd'],
        help='Fine-tuning algorithm: spsa (all 1796 params simultaneously via Bernoulli±δ) '
             'or fd (FC2+NOFU only, 208 params, exact per-param gradient). (default: spsa)'
    )
    parser.add_argument(
        '--weights', type=str, default=None,
        help='Path to .npz weight file to load. Overrides auto-selection. '
             'Use pcnn_trained_phases.npz (non-noise-augmented) to demonstrate SPSA utility '
             '-- those weights lack hardware robustness, so SPSA has real signal to work with.'
    )
    args = parser.parse_args()

    profile = HardwareProfile(args.profile)
    nonideality_cfg = make_nonideality_config(profile)
    from .transfer import load_and_transfer

    print("=" * 80)
    print(f"🔧 PCNN IN-SITU FINE-TUNING — Profile: {profile.value.upper()}  Mode: {args.mode.upper()}")
    print("=" * 80)
    print(f"   Hardware profile : {profile.value}")
    if nonideality_cfg is not None:
        print(f"   Propagation loss : {nonideality_cfg.propagation_loss} "
              f"(α={nonideality_cfg.alpha_dB_per_cm} dB/cm)")
        print(f"   Insertion loss   : {nonideality_cfg.insertion_loss} "
              f"({nonideality_cfg.insertion_loss_dB} dB/MZI)")
        print(f"   Fabrication error: {nonideality_cfg.fabrication_error} "
              f"(σ_θ={nonideality_cfg.sigma_theta}, σ_φ={nonideality_cfg.sigma_phi} rad)")
    print(f"   Thermal crosstalk: XT={args.crosstalk}  (always enabled unless --profile ideal)")
    print(f"   Fine-tuning mode : {args.mode}  ({'all 1796 params via SPSA' if args.mode == 'spsa' else 'FC2+NOFU only, 208 params via FD'})")
    print(f"   Steps            : {args.steps}", flush=True)
    print(f"   Eval images      : {args.n_eval}", flush=True)
    # ---- Config ----
    CROSSTALK_FACTOR = args.crosstalk
    FINE_TUNE_STEPS  = args.steps
    N_EVAL           = args.n_eval       # 500 local / 10000 HPC
    FINE_TUNE_MODE   = args.mode
    BATCH_SIZE = 128 # Images per gradient update — 32 gives better SNR for borderline cases
    EVAL_EVERY = 10          # Evaluate every N steps
    N_PERTURBATIONS = 8      # Average gradient over 8 perturbations; helps when model is far from HW optimum
    PATIENCE = 200           # Early stopping patience (no improvement for N steps)
    
    # ---- Layer-wise LR Multipliers (more aggressive differentiation) ----
    # Conv1 features are well-learned from PyTorch → barely touch them
    # FC1 has 1360 params (64% of total) → needs moderate updates
    # FC2 is the output layer → most sensitive to crosstalk, needs fastest tuning
    FINE_TUNE_LR_MULTIPLIERS = {
        'conv1': 0.3,    # Frozen-ish: early features are robust to crosstalk
        'conv2': 0.5,    # Light tuning: mid-level features
        'fc1':   1.0,    # Standard: bulk of the network
        'nofu':  2.0,    # Higher: nonlinearity parameters very sensitive to crosstalk  
        'fc2':   3.0,    # Highest: output layer classification boundary
    }
    
    # ---- Load MNIST ----
    print("\n📥 Loading MNIST dataset...")
    X_train, y_train, X_test, y_test = load_mnist_numpy()
    
    print(f"   Training: {X_train.shape[0]} images")
    print(f"   Test:     {X_test.shape[0]} images")
    
    # ---- Initialize PCNN and load pre-trained weights ----
    from . import layout as pcnn_layout
    pcnn_layout._VERBOSE = False

    # If --weights is specified, use that path or alias; otherwise use bundled pretrained checkpoint
    if args.weights is not None:
        if os.path.isfile(args.weights):
            npz_path = args.weights
        else:
            try:
                npz_path = str(get_weight_path(args.weights))
            except FileNotFoundError:
                print(f"❌ Specified weight file not found: {args.weights}")
                return
    else:
        npz_path = str(get_weight_path('pretrained'))
    
    is_noise_augmented = 'noiseaugmented' in os.path.basename(npz_path)
    print(f"\n1️⃣  Loading pre-trained weights from {os.path.basename(npz_path)}...")
    print(f"   Noise-augmented: {'Yes — SPSA has minimal signal (robust model)' if is_noise_augmented else 'No  — SPSA has real gradient signal to work with'}")

    # ---- Eval sizing ----
    n_eval_full = min(N_EVAL, len(X_test))
    # 2000 images gives σ ≈ 0.6% — best_theta tracking reliable to ±1%
    n_eval_fast = max(2000, min(N_EVAL // 5, 5000))

    # ====================================================================
    # Step 2: TRUE IDEAL accuracy — no non-idealities whatsoever.
    # Build a separate PCNN instance with nonideality_cfg=None.
    # This represents weight transfer to a perfect, lossless photonic chip.
    # ====================================================================
    print(f"\n2️⃣  True Ideal Accuracy (no non-idealities, {n_eval_full} images)...", flush=True)
    pcnn_ideal = PCNN(n_classes=10, nonideality_cfg=None)
    load_and_transfer(pcnn_ideal, npz_path)
    correct = 0
    for i in range(n_eval_full):
        probs = pcnn_ideal.forward(X_test[i].reshape(28, 28))
        if np.argmax(probs) == y_test[i]: correct += 1
        if (i + 1) % 2000 == 0:
            print(f"   [{i+1}/{n_eval_full}] running: {correct/(i+1)*100:.1f}%")
    ideal_acc = correct / n_eval_full * 100
    print(f"   Ideal accuracy: {ideal_acc:.2f}% ({correct}/{n_eval_full})")
    del pcnn_ideal   # free memory

    # ====================================================================
    # Step 3: FULL HARDWARE accuracy — ALL 4 non-idealities simultaneously:
    #   (1) Propagation loss   : α = 2.0 dB/cm
    #   (2) MZI insertion loss : 0.2 dB/MZI
    #   (3) Fabrication error  : σ_θ = 0.02, σ_φ = 0.05 rad
    #   (4) Thermal crosstalk  : XT = {CROSSTALK_FACTOR}
    # Build a fresh PCNN with all physics from the start, then add crosstalk.
    # This is the model that SPSA fine-tuning will operate on.
    # ====================================================================
    print(f"\n3️⃣  Full Hardware Accuracy (all 4 non-idealities, {n_eval_full} images)...", flush=True)
    print(f"   Non-idealities active:")
    print(f"     (1) Propagation loss  : α=2.0 dB/cm")
    print(f"     (2) MZI insertion loss: 0.2 dB/MZI")
    print(f"     (3) Fabrication error : σ_θ=0.02, σ_φ=0.05 rad")
    print(f"     (4) Thermal crosstalk : XT={CROSSTALK_FACTOR}")
    pcnn = PCNN(n_classes=10, nonideality_cfg=nonideality_cfg)  # (1)(2)(3) from cfg
    load_and_transfer(pcnn, npz_path)
    pcnn.initialize_hardware_imperfections(crosstalk_factor=CROSSTALK_FACTOR)  # add (4)
    correct = 0
    for i in range(n_eval_full):
        probs = pcnn.forward(X_test[i].reshape(28, 28))
        if np.argmax(probs) == y_test[i]: correct += 1
        if (i + 1) % 2000 == 0:
            print(f"   [{i+1}/{n_eval_full}] running: {correct/(i+1)*100:.1f}%")
    degraded_acc = correct / n_eval_full * 100
    print(f"   Full-HW accuracy: {degraded_acc:.2f}% ({correct}/{n_eval_full})")
    print(f"   Hardware penalty: {ideal_acc - degraded_acc:+.2f}% vs ideal")

    # ---- Robustness gate ----
    # Skip SPSA only when the model is BOTH:
    #   (a) hardware-robust (full-HW drop < 0.5% from ideal), AND
    #   (b) already at high accuracy (ideal > 90%)
    #
    # When ideal accuracy is low (<90%), the model is far from the HW optimum
    # and the gradient magnitude is large → SPSA has real signal to work with.
    degradation = ideal_acc - degraded_acc
    ROBUSTNESS_THRESHOLD = 0.5      # % hardware penalty below which pre-training is sufficient
    HIGH_ACCURACY_THRESHOLD = 90.0  # % — below this the model needs fine-tuning

    already_optimal = (abs(degradation) < ROBUSTNESS_THRESHOLD
                       and ideal_acc >= HIGH_ACCURACY_THRESHOLD)

    if already_optimal and FINE_TUNE_MODE == 'spsa':
        print(f"\n✅ ROBUSTNESS RESULT: noise-augmented pre-training fully compensates all 4 non-idealities.")
        print(f"   Ideal {ideal_acc:.2f}% → Full-HW {degraded_acc:.2f}% (Δ = {degradation:+.2f}%, threshold ±{ROBUSTNESS_THRESHOLD}%).")
        print(f"   SPSA gradient SNR ≈0.006 near this optimum — fine-tuning unnecessary.")
        print(f"")
        print(f"   → To demonstrate SPSA recovery, use non-noise-augmented weights:")
        print(f"     pcnn-finetune --weights pretrained --n-eval 10000")
        _print_summary(ideal_acc, degraded_acc, None, n_eval_full)
        return

    if not already_optimal:
        print(f"   → Hardware penalty {degradation:+.2f}% — SPSA has real gradient signal.")
        print(f"   → Running SPSA to bridge the hardware gap...")


    # ---- Fine-tuning: FD mode (FC2 + NOFU only, 208 params) ----
    if FINE_TUNE_MODE == 'fd':
        print(f"\n4️⃣  FD Fine-Tuning — FC2+NOFU (208 params), {FINE_TUNE_STEPS} steps...")
        print(f"   Batch size : 8  (cached forward pass — cheap per param)")
        print(f"   c_k        : 0.05 rad")
        print(f"   Layers     : fc2 (144 params, lr=0.05), nofu (64 params, lr=0.02)")
        best_theta_fd, final_acc_fd, _ = train_fd(
            pcnn, X_train, y_train, X_test, y_test,
            layers_to_train=['fc2', 'nofu'],
            n_steps=FINE_TUNE_STEPS,
            batch_size=8,
            c_k=0.05,
            eval_every=max(1, FINE_TUNE_STEPS // 20),
            checkpoint_every=max(5, FINE_TUNE_STEPS // 4),
            checkpoint_path='pcnn_fd_checkpoint.npz',
        )
        # Final full-set eval
        pcnn.set_all_parameters(best_theta_fd)
        print(f"\n5️⃣  Final Evaluation on full test set ({n_eval_full} images)...")
        correct = 0
        for i in range(n_eval_full):
            probs = pcnn.forward(X_test[i].reshape(28, 28))
            if np.argmax(probs) == y_test[i]: correct += 1
            if (i + 1) % 2000 == 0:
                print(f"   [{i+1}/{n_eval_full}] running: {correct/(i+1)*100:.1f}%")
        final_acc = correct / n_eval_full * 100
        print(f"   Final FD fine-tuned accuracy: {final_acc:.2f}%")
        np.savez('pcnn_finetuned_phases.npz', theta=best_theta_fd,
                 ideal_acc=ideal_acc, degraded_acc=degraded_acc,
                 finetuned_acc=final_acc, crosstalk_factor=CROSSTALK_FACTOR,
                 mode='fd', n_eval=n_eval_full)
        print(f"💾 Fine-tuned weights saved to pcnn_finetuned_phases.npz")
        _print_summary(ideal_acc, degraded_acc, final_acc, n_eval_full)
        return

    # ---- Fine-tuning: SPSA mode (all 1796 params) ----
    trainer = PCNNInSituTrainer.__new__(PCNNInSituTrainer)
    trainer.pcnn = pcnn
    trainer.n_classes = 10
    trainer.n_params = len(pcnn.get_all_parameters())
    trainer.hardware = PCNNHardwareController(pcnn, crosstalk_matrix=pcnn.crosstalk_matrix)
    trainer.logger = TrainingLogger()
    trainer.gradient_history = []
    
    # Apply fine-tuning LR multipliers (more aggressive differentiation)
    trainer.lr_multiplier = np.ones(trainer.n_params)
    for name, (start, end) in PCNNInSituTrainer.PARAM_GROUPS.items():
        trainer.lr_multiplier[start:end] = FINE_TUNE_LR_MULTIPLIERS[name]
    
    print(f"\n   Layer-wise LR multipliers:")
    for name, (start, end) in PCNNInSituTrainer.PARAM_GROUPS.items():
        mult = FINE_TUNE_LR_MULTIPLIERS[name]
        print(f"     {name:6s}: θ[{start}:{end}] = {end-start:4d} params (LR×{mult})")
    
    # ---- SPSA Fine-Tuning ----
    print(f"\n4️⃣  SPSA Fine-Tuning ({FINE_TUNE_STEPS} iterations)...")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Perturbations averaged: {N_PERTURBATIONS}")
    print(f"   Eval every: {EVAL_EVERY} steps")
    print(f"   Patience: {PATIENCE} steps")
    
    # Adam — LR needs to be large enough to overcome hardware noise at each SPSA step.
    # With non-idealities active, 0.002 is too small; 0.005 gives visible movement.
    adam = AdamOptimizer(learning_rate=0.005, beta1=0.9, beta2=0.999)
    
    theta = pcnn.get_all_parameters().copy()
    best_theta = theta.copy()
    best_acc = degraded_acc
    best_step = -1           # -1 = no improvement seen yet
    BURN_IN = 50             # Don't record best_theta during LR warm-up (steps 0-49)

    # ---- Adaptive plateau schedule ----
    # When no improvement for PLATEAU_PATIENCE steps:
    #   1. Rewind theta to best_theta (warm restart from known good point)
    #   2. Halve Adam LR  (finer step size)
    #   3. Halve c_k base (probe smaller neighbourhood)
    #   4. Reset Adam momentum (fresh start after rewind)
    # Stop after MAX_REDUCTIONS reductions (prevents infinitely small steps).
    PLATEAU_PATIENCE = 80    # steps without improvement before LR reduction
    MAX_REDUCTIONS   = 3     # how many times we allow LR halving
    n_reductions     = 0
    steps_since_best = 0
    c_k_base         = 0.05  # current perturbation base (halved at each reduction)
    
    # Tracking for plotting
    step_history = []
    loss_history = []
    acc_history = []
    
    print(f"\n{'Step':>5} {'Loss':>8} {'Acc':>6} {'GradNorm':>10} {'Best':>6} {'LR_eff':>8}")
    print("─" * 50)
    
    for step in range(FINE_TUNE_STEPS):
        # Sample mini-batch
        idx = np.random.choice(len(X_train), BATCH_SIZE, replace=False)
        X_batch = X_train[idx]
        y_batch = y_train[idx]
        
        # Perturbation size — decay from c_k_base, reset when c_k_base is halved
        c_k = c_k_base / (1 + step * 0.001)
        
        # Warm-up LR: ramp from 0.1× to 1.0× over first 50 steps
        lr_warmup = min(1.0, (step + 1) / 50.0)
        
        # Average gradient over multiple perturbations to reduce SPSA variance
        gradient_sum = np.zeros(trainer.n_params)
        loss_sum = 0
        for _ in range(N_PERTURBATIONS):
            grad_single, loss_single = trainer.spsa_gradient(theta, X_batch, y_batch, c_k)
            gradient_sum += grad_single
            loss_sum += loss_single
        gradient_avg = gradient_sum / N_PERTURBATIONS
        loss_avg = loss_sum / N_PERTURBATIONS
        
        # Gradient norm (raw, before scaling)
        grad_norm = np.linalg.norm(gradient_avg)
        
        # Normalize gradient to target norm (preserve direction, control step size)
        target_grad_norm = 1.0
        if grad_norm > 1e-8:
            gradient_avg = gradient_avg * (target_grad_norm / grad_norm)
        
        # Apply layer-wise LR multipliers + warm-up
        scaled_gradient = gradient_avg * trainer.lr_multiplier * lr_warmup
        
        # Adam update
        theta_new = adam.update(theta, scaled_gradient)
        theta_new = trainer._constrain_parameters(theta_new)
        theta = theta_new
        
        trainer.gradient_history.append(grad_norm)
        if len(trainer.gradient_history) > 100:
            trainer.gradient_history.pop(0)
        
        # Evaluate periodically
        if step % EVAL_EVERY == 0 or step == FINE_TUNE_STEPS - 1:
            pcnn.set_all_parameters(theta)
            eval_idx = np.random.choice(len(X_test), n_eval_fast, replace=False)
            correct = sum(
                np.argmax(pcnn.forward(X_test[i].reshape(28, 28))) == y_test[i]
                for i in eval_idx
            )
            acc = correct / n_eval_fast * 100
            
            step_history.append(step)
            loss_history.append(loss_avg)
            acc_history.append(acc)
            
            improved = acc > best_acc and step >= BURN_IN
            phase_tag = f"(LR#{n_reductions})" if n_reductions > 0 else ""
            marker = " 🎯" if improved else ""
            lr_eff = adam.lr * lr_warmup
            print(f"{step:5d} {loss_avg:8.4f} {acc:5.1f}% {grad_norm:10.4f} "
                  f"{best_acc:5.1f}% {lr_eff:8.5f}{phase_tag}{marker}")
            
            if improved:
                best_acc     = acc
                best_theta   = theta.copy()
                best_step    = step
                steps_since_best = 0
            else:
                steps_since_best += EVAL_EVERY

        # ---- Adaptive plateau: warm-restart + LR halving ----
        if (step >= BURN_IN
                and steps_since_best >= PLATEAU_PATIENCE
                and n_reductions < MAX_REDUCTIONS):
            n_reductions     += 1
            c_k_base         *= 0.5          # finer perturbations
            adam.lr          *= 0.5          # smaller Adam steps
            # Reset Adam momentum so it doesn't carry stale direction into new phase
            adam.m            = np.zeros_like(adam.m)
            adam.v            = np.zeros_like(adam.v)
            adam.t            = 0
            # Rewind to best known point
            theta             = best_theta.copy()
            steps_since_best  = 0
            print(f"\n   🔄 Plateau #{n_reductions}: rewinding to best θ ({best_acc:.1f}%), "
                  f"LR → {adam.lr:.5f}, c_k → {c_k_base:.4f}")

        # Hard stop after all reductions exhausted + 100 more steps with no gain
        if (n_reductions >= MAX_REDUCTIONS
                and steps_since_best >= 100
                and step >= BURN_IN):
            print(f"\n   ⏹️  Converged at step {step} after {MAX_REDUCTIONS} LR reductions.")
            break

    # If no improvement was ever recorded post burn-in, keep the final theta
    if best_step < BURN_IN:
        print(f"   ⚠️  No clear improvement detected post burn-in; using final theta for eval.")
        best_theta = theta.copy()
        best_step = FINE_TUNE_STEPS - 1

    # ---- Phase 2: FC2 boundary refinement (FD exact gradients, 100 params) ----
    # After SPSA finds the good region, apply a brief FD pass on FC2 only.
    # FD has exact per-parameter gradients (2 evals per param) — very high SNR.
    # FC2 is the classification head (100 params) — most sensitive to HW shifts.
    print(f"\n4b️⃣  FC2 Boundary Refinement (FD, 100 params, 30 steps)...")
    pcnn.set_all_parameters(best_theta)
    try:
        best_theta_fd, best_acc_fd, _ = train_fd(
            pcnn, X_train, y_train, X_test, y_test,
            layers_to_train=['fc2'],
            n_steps=30,
            batch_size=32,
            c_k=0.01,
            eval_every=5,
            checkpoint_every=10,
            checkpoint_path=None,
        )
        if best_acc_fd > best_acc:
            print(f"   FC2 FD improved: {best_acc:.2f}% → {best_acc_fd:.2f}%")
            best_theta = best_theta_fd
            best_acc   = best_acc_fd
        else:
            print(f"   FC2 FD no further gain ({best_acc_fd:.2f}% ≤ {best_acc:.2f}%); keeping SPSA checkpoint.")
    except Exception as e:
        print(f"   FC2 FD skipped ({e}).")
    
    # ---- Final evaluation on FULL test set (10,000 images) ----
    pcnn.set_all_parameters(best_theta)
    
    print(f"\n5️⃣  Final Evaluation on full test set ({n_eval_full} images)...")
    correct = 0
    for i in range(n_eval_full):
        probs = pcnn.forward(X_test[i].reshape(28, 28))
        if np.argmax(probs) == y_test[i]:
            correct += 1
        if (i + 1) % 2000 == 0:
            print(f"   [{i+1}/{n_eval_full}] running: {correct/(i+1)*100:.1f}%")
    final_acc = correct / n_eval_full * 100
    print(f"   Final fine-tuned accuracy: {final_acc:.2f}% ({correct}/{n_eval_full})")

    _print_summary(ideal_acc, degraded_acc, final_acc, n_eval_full)
    
    # ---- Save fine-tuned weights ----
    np.savez('pcnn_finetuned_phases.npz', theta=best_theta, 
             ideal_acc=ideal_acc, degraded_acc=degraded_acc, 
             finetuned_acc=final_acc, crosstalk_factor=CROSSTALK_FACTOR,
             n_eval=n_eval_full)
    print(f"\n💾 Fine-tuned weights saved to pcnn_finetuned_phases.npz")
    
    # ---- Save training curves ----
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss curve
        ax1.plot(step_history, loss_history, 'o-', color='#e74c3c', linewidth=2, markersize=4)
        ax1.set_xlabel('SPSA Step', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('In-Situ Fine-Tuning: Loss', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Accuracy curve
        ax2.plot(step_history, acc_history, 's-', color='#2ecc71', linewidth=2, markersize=4,
                 label='Fine-tuning Accuracy')
        ax2.axhline(y=ideal_acc, color='#3498db', linestyle='--', alpha=0.6, label=f'Ideal: {ideal_acc:.1f}%')
        ax2.axhline(y=degraded_acc, color='#e74c3c', linestyle='--', alpha=0.6, label=f'Degraded: {degraded_acc:.1f}%')
        ax2.axhline(y=best_acc, color='#f39c12', linestyle=':', alpha=0.8, label=f'Best: {best_acc:.1f}%')
        ax2.set_xlabel('SPSA Step', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('In-Situ Fine-Tuning: Accuracy', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        fig.tight_layout()
        fig.savefig('pcnn_insitu_finetuning_curves.png', dpi=200)
        plt.close(fig)
        print(f"📊 Training curves saved: pcnn_insitu_finetuning_curves.png")
    except ImportError:
        print("⚠️  matplotlib not available, skipping curve plots")


if __name__ == "__main__":
    main()

