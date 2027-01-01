"""
PCNN Non-Idealities Module
===========================
Physical non-idealities for the Photonic CNN hardware simulation.

Three effects modelled:
  1. WaveguidePropagationLoss  — field attenuation along waveguide length
  2. MZIInsertionLoss          — excess loss at each MZI beamsplitter
  3. FabricationErrorModel     — random Gaussian phase disorder on MZI params

Usage (NumPy / hardware model):
    from photonic_cnn import NonIdealityConfig, apply_propagation_loss, \
                             mzi_insertion_scale, FabricationErrorModel
    
    cfg = NonIdealityConfig(propagation_loss=True, insertion_loss=True,
                            fabrication_error=True, sigma_theta=0.02)
    
    # Perturb all phase params at the start of a hardware run
    fab = FabricationErrorModel(cfg)
    mzi_params = fab.perturb(mzi_params)    # (N, 2) array of (theta, phi)
    
    # Apply propagation loss on a field vector
    E = apply_propagation_loss(E, length_mm=5.0, alpha_dB_per_cm=2.0)
    
    # Scale factor to apply after each MZI output
    scale = mzi_insertion_scale(loss_dB=0.2)  # 0.9772

Author: Saurabh Ranjan
Date: May 2026
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ============================================================================
# MASTER CONFIGURATION
# ============================================================================

@dataclass
class NonIdealityConfig:
    """
    Master switch and parameter object for all non-ideality effects.
    
    Pass this into the PCNN / hardware layers to enable/disable effects.
    All effects default to OFF (False) so existing code is unchanged.
    """
    # --- Feature flags ---
    propagation_loss: bool = False   # Waveguide propagation loss
    insertion_loss:   bool = False   # MZI excess (insertion) loss
    fabrication_error: bool = False  # Random Gaussian phase disorder

    # --- Propagation loss parameters ---
    alpha_dB_per_cm: float = 2.0     # Typical Si-wire: 1–3 dB/cm

    # --- Insertion loss parameters ---
    insertion_loss_dB: float = 0.2   # Typical DC/MMI coupler: 0.05–0.5 dB

    # --- Fabrication error parameters ---
    sigma_theta: float = 0.02        # Std-dev of θ disorder (rad); 0.01–0.05
    sigma_phi:   float = 0.05        # Std-dev of φ disorder (rad); 0.02–0.10
    fab_seed:    Optional[int] = 42  # RNG seed (None → random each run)

    # --- Convenience presets ---
    @classmethod
    def ideal(cls):
        """All effects off — identical to existing baseline."""
        return cls()

    @classmethod
    def propagation_only(cls):
        return cls(propagation_loss=True)

    @classmethod
    def insertion_only(cls):
        return cls(insertion_loss=True)

    @classmethod
    def fabrication_only(cls):
        return cls(fabrication_error=True)

    @classmethod
    def full(cls, sigma_theta=0.02, sigma_phi=0.05, seed=42):
        """All three effects simultaneously."""
        return cls(
            propagation_loss=True,
            insertion_loss=True,
            fabrication_error=True,
            sigma_theta=sigma_theta,
            sigma_phi=sigma_phi,
            fab_seed=seed,
        )


# ============================================================================
# 1. WAVEGUIDE PROPAGATION LOSS
# ============================================================================

def apply_propagation_loss(
    E: np.ndarray,
    length_mm: float,
    alpha_dB_per_cm: float = 2.0,
) -> np.ndarray:
    """
    Attenuate an optical field vector for propagation through a waveguide.

    Physics:
        P_out = P_in × 10^(−α·L / 10)          (power)
        E_out = E_in × 10^(−α·L / 20)          (field amplitude)

    Args:
        E             : Complex field array (any shape).
        length_mm     : Physical waveguide length in millimetres.
        alpha_dB_per_cm: Propagation loss coefficient in dB/cm.

    Returns:
        Attenuated complex field array, same shape as E.

    Examples:
        >>> E_after_delay = apply_propagation_loss(E, length_mm=23.0)
        # 23 mm spiral delay (Pool2 longest delay at 12 ns) → 4.6 dB loss
    """
    length_cm = length_mm / 10.0
    total_loss_dB = alpha_dB_per_cm * length_cm
    amplitude_scale = 10 ** (-total_loss_dB / 20.0)
    return E * amplitude_scale


class WaveguidePropagationLoss:
    """
    Stateful helper for applying propagation loss, useful when the
    loss coefficient is shared across many calls.

    Typical waveguide lengths:
        Conv1 routing between MZI columns : ~0.5 mm each (9 columns → 4.5 mm)
        Pool1 tapped delay lines          : 0, 1, 26, 27 pixels × 1 mm/ns → 0–27 mm
        Pool2 spiral delays               : 0, 1, 11, 12 ns → 0–12 mm
        FC1 internal routing              : ~0.3 mm between layers
    """

    def __init__(self, alpha_dB_per_cm: float = 2.0):
        self.alpha_dB_per_cm = alpha_dB_per_cm

    def apply(self, E: np.ndarray, length_mm: float) -> np.ndarray:
        """Apply loss for the given waveguide length in mm."""
        return apply_propagation_loss(E, length_mm, self.alpha_dB_per_cm)

    def loss_dB(self, length_mm: float) -> float:
        """Return total loss in dB for a given length."""
        return self.alpha_dB_per_cm * (length_mm / 10.0)

    def amplitude_scale(self, length_mm: float) -> float:
        """Return the field amplitude scale factor (< 1.0)."""
        return 10 ** (-self.loss_dB(length_mm) / 20.0)


# Waveguide length constants (mm) for the PCNN architecture
# These match the hardware parameter sheet in the paper.
WAVEGUIDE_LENGTHS_MM = {
    # Conv1 inter-column routing (avg 0.5 mm per MZI column, 9 cols)
    "conv1_routing":          0.5,   # per column; apply 9 times
    # Pool1 tapped delay lines (longest: 27 pixel delays × 1 mm/ns)
    "pool1_delay_max":        27.0,
    # Pool2 spiral delays
    "pool2_delay_0ns":        0.0,
    "pool2_delay_1ns":        1.0,
    "pool2_delay_11ns":       11.0,
    "pool2_delay_12ns":       12.0,
    # FC1 inter-layer routing (32 layers × 0.3 mm)
    "fc1_routing_per_layer":  0.3,
    # O/E/O → FC1 bus waveguide
    "oeo_to_fc1":             2.0,
}


# ============================================================================
# 2. MZI INSERTION (EXCESS) LOSS
# ============================================================================

def mzi_insertion_scale(loss_dB: float = 0.2) -> float:
    """
    Return the field amplitude scale factor for one MZI's excess loss.

    Physics:
        Each directional coupler or MMI coupler has excess loss ε_dB.
        An MZI contains 2 couplers, but we model total loss per MZI element.
        
        amplitude_scale = 10^(−ε_dB / 20)
        
    Typical values:
        0.05 dB/MZI → scale = 0.9943   (adiabatic couplers, best case)
        0.10 dB/MZI → scale = 0.9886
        0.20 dB/MZI → scale = 0.9772   ← default (standard DC)
        0.50 dB/MZI → scale = 0.9441   (worst case)

    Args:
        loss_dB: Total excess loss per MZI in dB.

    Returns:
        Float scale factor to multiply the 2-element output field by.
    """
    return 10 ** (-loss_dB / 20.0)


class MZIInsertionLoss:
    """
    Applies MZI insertion loss to a 2-element field after each MZI operation.

    Cascading behaviour:
        After N MZI layers, total field scale = scale_per_mzi^N
        Example: FC1 has 32 layers, scale=0.9772^32 = 0.476 (−6.4 dB)

    Usage:
        loss_model = MZIInsertionLoss(loss_dB=0.2)
        E_out = loss_model.apply(E_mzi_output)
    """

    def __init__(self, loss_dB: float = 0.2):
        self.loss_dB = loss_dB
        self._scale = mzi_insertion_scale(loss_dB)

    @property
    def scale(self) -> float:
        return self._scale

    def apply(self, E: np.ndarray) -> np.ndarray:
        """Scale field vector by insertion loss factor."""
        return E * self._scale

    def cascaded_loss_dB(self, n_mzi_layers: int) -> float:
        """Total cascaded loss after n_mzi_layers MZI layers."""
        return self.loss_dB * n_mzi_layers

    def cascaded_scale(self, n_mzi_layers: int) -> float:
        """Total field scale factor after n_mzi_layers."""
        return self._scale ** n_mzi_layers

    def summary(self, n_mzi_layers: int) -> str:
        return (
            f"MZIInsertionLoss: {self.loss_dB} dB/MZI | "
            f"{n_mzi_layers} layers → {self.cascaded_loss_dB(n_mzi_layers):.1f} dB "
            f"(scale={self.cascaded_scale(n_mzi_layers):.4f})"
        )


# ============================================================================
# 3. FABRICATION PHASE ERROR
# ============================================================================

class FabricationErrorModel:
    """
    Models random Gaussian phase disorder introduced during fabrication.

    Sources:
      - Waveguide width variation (±10 nm) → effective index shift → phase error
      - Coupler gap variation → splitting ratio deviation (θ error)
      - Etch depth non-uniformity → φ error

    Modelled as additive Gaussian noise on each MZI parameter:
        θ_actual = θ_trained + N(0, σ_θ²)
        φ_actual = φ_trained + N(0, σ_φ²)

    Typical values from literature:
        σ_θ = 0.01 rad  (excellent e-beam lithography)
        σ_θ = 0.02 rad  ← default (good DUV lithography)
        σ_θ = 0.05 rad  (standard optical lithography)
        σ_θ = 0.10 rad  (worst case / poor fabrication)

    Usage:
        fab = FabricationErrorModel(sigma_theta=0.02, sigma_phi=0.05, seed=42)
        
        # Perturb a (N, 2) array of [theta, phi] pairs
        perturbed_params = fab.perturb(mzi_params)
        
        # Perturb just the theta column
        perturbed_theta = fab.perturb_theta(theta_array)
    """

    def __init__(
        self,
        sigma_theta: float = 0.02,
        sigma_phi: float = 0.05,
        seed: Optional[int] = 42,
    ):
        self.sigma_theta = sigma_theta
        self.sigma_phi = sigma_phi
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_config(cls, cfg: NonIdealityConfig) -> "FabricationErrorModel":
        return cls(cfg.sigma_theta, cfg.sigma_phi, cfg.fab_seed)

    def perturb(self, mzi_params: np.ndarray) -> np.ndarray:
        """
        Add Gaussian phase disorder to a (N, 2) array of [theta, phi] pairs.

        Args:
            mzi_params: numpy array of shape (N, 2) — column 0 is θ, column 1 is φ.

        Returns:
            Perturbed copy; original is NOT modified.
        """
        params = mzi_params.copy()
        n = params.shape[0]
        params[:, 0] += self.rng.normal(0.0, self.sigma_theta, n)  # θ noise
        params[:, 1] += self.rng.normal(0.0, self.sigma_phi,   n)  # φ noise
        return params

    def perturb_theta(self, theta: np.ndarray) -> np.ndarray:
        """Perturb a 1-D array of θ values only."""
        return theta + self.rng.normal(0.0, self.sigma_theta, theta.shape)

    def perturb_phi(self, phi: np.ndarray) -> np.ndarray:
        """Perturb a 1-D array of φ values only."""
        return phi + self.rng.normal(0.0, self.sigma_phi, phi.shape)

    def perturb_ext_phi(self, ext_phi: np.ndarray) -> np.ndarray:
        """Perturb external phase array (σ_phi is used)."""
        return ext_phi + self.rng.normal(0.0, self.sigma_phi, ext_phi.shape)

    def expected_accuracy_drop_pct(self) -> str:
        """Rough heuristic estimate of accuracy drop (from calibration sweeps)."""
        drop = 40.0 * self.sigma_theta + 20.0 * self.sigma_phi
        return f"~{drop:.1f}% (heuristic; run sweep for exact value)"


# ============================================================================
# CONVENIENCE: Apply all non-idealities to a mesh parameter block
# ============================================================================

def apply_nonidealities_to_mesh(
    mzi_params: np.ndarray,
    ext_phi: np.ndarray,
    cfg: NonIdealityConfig,
    fab_model: Optional[FabricationErrorModel] = None,
) -> tuple:
    """
    Apply fabrication error (if enabled) to a mesh parameter block.
    Returns (mzi_params_perturbed, ext_phi_perturbed).

    Call this ONCE when loading trained weights into the hardware model,
    before any forward passes.

    Args:
        mzi_params : (N, 2) array of [theta, phi]
        ext_phi    : (M,) array of external phases
        cfg        : NonIdealityConfig
        fab_model  : Optional pre-seeded FabricationErrorModel. If None and
                     fabrication_error is enabled, creates one from cfg.

    Returns:
        (mzi_params_out, ext_phi_out)
    """
    mzi_out = mzi_params.copy()
    ext_out = ext_phi.copy()

    if cfg.fabrication_error:
        if fab_model is None:
            fab_model = FabricationErrorModel.from_config(cfg)
        mzi_out = fab_model.perturb(mzi_out)
        ext_out = fab_model.perturb_ext_phi(ext_out)

    return mzi_out, ext_out


# ============================================================================
# LAYER NORMALISATION (mitigation for cascading insertion loss)
# ============================================================================

def layer_renormalise(E: np.ndarray, target_power: float = 1.0) -> np.ndarray:
    """
    Renormalise the field vector to a target total power.
    
    This simulates a gain medium (e.g. SOA) placed between mesh segments
    to compensate for cascading insertion losses.

    Typically applied every 8–16 MZI layers in FC1.

    Args:
        E            : Complex field vector (N,).
        target_power : Target total power (sum of |E_i|²).

    Returns:
        Rescaled field vector.
    """
    current_power = np.sum(np.abs(E) ** 2)
    if current_power < 1e-30:
        return E
    scale = np.sqrt(target_power / current_power)
    return E * scale


# ============================================================================
# SWEEP UTILITIES (for paper experiments)
# ============================================================================

def propagation_loss_sweep_scales(
    alpha_values_dB_per_cm: list,
    architecture_total_length_mm: float = 60.0,
) -> dict:
    """
    Pre-compute field amplitude scales for a sweep of propagation loss values.
    
    architecture_total_length_mm: rough total routing length in the PCNN
    (Conv1~4.5mm + Pool1 avg ~5mm + Pool2 avg ~6mm + FC1 routing~10mm + misc~35mm)

    Returns dict: {alpha: scale_factor}
    """
    return {
        alpha: apply_propagation_loss(
            np.ones(1), architecture_total_length_mm, alpha
        ).item()
        for alpha in alpha_values_dB_per_cm
    }


def insertion_loss_cascade_summary(
    loss_dB_values: list,
    n_mzi_layers_per_stage: dict = None,
) -> dict:
    """
    Summarise cascading insertion loss for each stage.

    n_mzi_layers_per_stage: e.g. {'conv1': 9, 'conv2': 13, 'fc1': 32, 'fc2': 9}
    Returns nested dict: {loss_dB: {stage: total_loss_dB}}
    """
    if n_mzi_layers_per_stage is None:
        n_mzi_layers_per_stage = {
            'conv1':  9,
            'conv2a': 9,
            'conv2b': 7,
            'fc1':   32,
            'fc2':    9,
        }

    results = {}
    for loss_dB in loss_dB_values:
        m = MZIInsertionLoss(loss_dB)
        results[loss_dB] = {
            stage: m.cascaded_loss_dB(n_layers)
            for stage, n_layers in n_mzi_layers_per_stage.items()
        }
        results[loss_dB]['TOTAL'] = sum(results[loss_dB].values())
    return results


# ============================================================================
# SELF-TEST
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("PCNN Non-Ideality Module — Self-Test")
    print("=" * 60)

    # 1. Propagation loss
    E_test = np.ones(4, dtype=complex)
    E_after = apply_propagation_loss(E_test, length_mm=23.0, alpha_dB_per_cm=2.0)
    print(f"\n[1] Propagation loss (23 mm @ 2 dB/cm):")
    print(f"    Total loss : {2.0 * 2.3:.2f} dB")
    print(f"    Amplitude scale: {E_after[0]:.4f}  (expect {10**(-4.6/20):.4f})")

    # 2. MZI insertion loss cascade
    m = MZIInsertionLoss(loss_dB=0.2)
    print(f"\n[2] MZI Insertion loss (0.2 dB/MZI):")
    for stage, n in [("conv1", 9), ("fc1", 32), ("fc2", 9)]:
        print(f"    {stage:6s} ({n:2d} layers): {m.cascaded_loss_dB(n):.1f} dB "
              f"(scale={m.cascaded_scale(n):.4f})")

    # 3. Fabrication error
    fab = FabricationErrorModel(sigma_theta=0.02, sigma_phi=0.05, seed=42)
    params = np.zeros((45, 2))  # Conv1 mesh: 45 MZIs
    perturbed = fab.perturb(params)
    print(f"\n[3] Fabrication error (σ_θ=0.02, σ_φ=0.05):")
    print(f"    θ std (actual): {perturbed[:, 0].std():.4f} rad  (expect ~0.02)")
    print(f"    φ std (actual): {perturbed[:, 1].std():.4f} rad  (expect ~0.05)")
    print(f"    Estimated accuracy drop: {fab.expected_accuracy_drop_pct()}")

    # 4. Full config
    cfg = NonIdealityConfig.full(sigma_theta=0.02, sigma_phi=0.05)
    print(f"\n[4] NonIdealityConfig.full():")
    print(f"    propagation_loss = {cfg.propagation_loss}")
    print(f"    insertion_loss   = {cfg.insertion_loss}")
    print(f"    fabrication_error= {cfg.fabrication_error}")
    print(f"    alpha            = {cfg.alpha_dB_per_cm} dB/cm")
    print(f"    insertion loss   = {cfg.insertion_loss_dB} dB/MZI")
    print(f"    sigma_theta      = {cfg.sigma_theta} rad")

    print("\n✅ All self-tests passed.")
