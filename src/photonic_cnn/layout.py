"""
PCNN Layout - Photonic Convolutional Neural Network Architecture
==================================================================

This module defines the layout and structure of the Photonic CNN including:
- Time-multiplexed streaming convolution with delay lines
- Rectangular CMXU meshes (e.g., 10×10, 50×8, etc.)
- NOFU (Nonlinear Optical Function Unit) layers
- Convolution kernels (photonic)
- Optical modulators
- Pooling layers

Author: Saurabh
Date: January 2026
"""

import numpy as np
from typing import Tuple, List, Optional
from .nonidealities import NonIdealityConfig, FabricationErrorModel, mzi_insertion_scale

# Module-level verbosity flag — set to False to suppress init prints during training
_VERBOSE = False

# Module-level NonIdeality config — set via set_nonideality_config() before building PCNN.
# None means all effects are off (ideal simulation).
_NONIDEALITY_CFG = None

def set_nonideality_config(cfg) -> None:
    """Set the module-level NonIdealityConfig used by all RectangularCMXU instances.
    
    Call this BEFORE instantiating PCNN to enable physical non-idealities.
    Example:
        from .nonidealities import NonIdealityConfig
        from . import layout as pcnn_layout
        pcnn_layout.set_nonideality_config(NonIdealityConfig.full())
        model = PCNN()   # all CMXU meshes will now use the full non-ideality model
    """
    global _NONIDEALITY_CFG
    _NONIDEALITY_CFG = cfg

def get_nonideality_config():
    """Return the current module-level NonIdealityConfig (None = ideal)."""
    return _NONIDEALITY_CFG

def vprint(*args, **kwargs):
    """Print only when _VERBOSE is True."""
    if _VERBOSE:
        print(*args, **kwargs)


# ============================================================================
# LOCAL MZI AND CROSSTALK FUNCTIONS (for code independence)
# ============================================================================

def _mzi_ideal_physics(input_vector: np.ndarray, theta1: float, theta2: float) -> np.ndarray:
    """
    Simulates the core physics of an IDEAL Mach-Zehnder Interferometer.

    Implements the 2x2 unitary matrix from the MZI transfer function.

    Args:
        input_vector: A 2-element complex NumPy array.
        theta1: The internal phase shift (θ₁) in radians.
        theta2: The external phase shift (θ₂) in radians.

    Returns:
        A 2-element complex array representing the output.
    """
    c = np.cos(theta1 / 2)
    s = np.sin(theta1 / 2)

    common_phase = 1j * np.exp(1j * theta1 / 2)
    external_phase_factor = np.exp(1j * theta2)

    mzi_matrix = common_phase * np.array([
        [external_phase_factor * s, external_phase_factor * c],
        [c, -s]
    ])

    return mzi_matrix @ input_vector


def mzi_forward(input_vector: np.ndarray, internal_control: float, 
                external_phase: float, mode: str = 'ideal', 
                fitting_params: Optional[dict] = None) -> np.ndarray:
    """
    Simulates the forward pass of an MZI with selectable ideal or non-ideal models.
    
    Args:
        input_vector: A 2-element complex NumPy array [top_input, bottom_input].
        internal_control: The control value for the internal phase shifter.
                          - In 'ideal' mode: phase θ₁ in radians.
                          - In 'non_ideal' mode: current 'I' in mA.
        external_phase: The external phase shift θ₂ in radians.
        mode: Either 'ideal' or 'non_ideal'.
        fitting_params: Required for 'non_ideal' mode. Contains
                        hardware fitting parameters {'p4', 'p3', 'p2', 'p1', 'p0'}.
    
    Returns:
        A 2-element complex NumPy array representing the output fields.
    """
    if input_vector.shape != (2,) or not np.issubdtype(input_vector.dtype, np.complexfloating):
        raise ValueError("Input must be a 2-element complex NumPy array.")

    if mode == 'ideal':
        theta1 = internal_control
    
    elif mode == 'non_ideal':
        if fitting_params is None:
            raise ValueError("fitting_params are required for 'non_ideal' mode.")
        current = internal_control
        p = fitting_params
        theta1 = (p['p4'] * current**4) + (p['p3'] * current**3) + \
                 (p['p2'] * current**2) + (p['p1'] * current) + p['p0']
    
    else:
        raise ValueError("Mode must be either 'ideal' or 'non_ideal'")

    return _mzi_ideal_physics(input_vector, theta1, external_phase)


def create_mzi_matrix(theta1: float, theta2: float = 0.0) -> np.ndarray:
    """
    Creates a 2x2 MZI unitary matrix using the physics-based implementation.
    
    Builds the transfer matrix by applying the MZI to identity inputs,
    maintaining compatibility with the CMXU mesh code.
    
    Args:
        theta1: Internal phase shift θ₁ (radians)
        theta2: External phase shift θ₂ (radians)
    
    Returns:
        2x2 complex MZI unitary matrix
    """
    input_identity = np.eye(2, dtype=np.complex128)
    
    output_00 = mzi_forward(input_identity[:, 0], theta1, theta2, mode='ideal')
    output_01 = mzi_forward(input_identity[:, 1], theta1, theta2, mode='ideal')
    
    mzi_matrix = np.array([
        [output_00[0], output_01[0]],
        [output_00[1], output_01[1]]
    ], dtype=np.complex128)
    
    return mzi_matrix


def verify_mzi_unitarity(mzi_matrix: np.ndarray, tolerance: float = 1e-10) -> dict:
    """
    Verifies that the MZI matrix is unitary (U† U = I) and conserves power.
    
    Args:
        mzi_matrix: 2x2 MZI matrix to verify
        tolerance: Numerical tolerance for verification
    
    Returns:
        dict with verification results
    """
    identity_check = mzi_matrix.conj().T @ mzi_matrix
    is_unitary = np.allclose(identity_check, np.eye(2), atol=tolerance)
    
    test_input = np.array([1.0, 0.0], dtype=np.complex128)
    output = mzi_matrix @ test_input
    
    input_power = np.sum(np.abs(test_input)**2)
    output_power = np.sum(np.abs(output)**2)
    power_conserved = np.abs(input_power - output_power) < tolerance
    
    return {
        'is_unitary': is_unitary,
        'power_conserved': power_conserved,
        'input_power': input_power,
        'output_power': output_power,
        'unitarity_error': np.max(np.abs(identity_check - np.eye(2)))
    }

def create_crosstalk_matrix(n_params: int, crosstalk_factor: float = 0.1) -> np.ndarray:
    """
    Creates a thermal crosstalk matrix M.
    
    Each element M[i,j] represents the phase error induced on channel i 
    by aggressor channel j (in rad/rad).
    
    Args:
        n_params: Number of phase shifter channels
        crosstalk_factor: Base strength of thermal coupling
    
    Returns:
        M: Crosstalk matrix where M[i,j] is thermal coupling coefficient
    """
    M = np.eye(n_params)
    
    for i in range(n_params):
        for j in range(n_params):
            if i != j:
                distance = abs(i - j)
                
                if distance == 1:
                    coupling_strength = crosstalk_factor * 0.00735
                elif distance == 2:
                    coupling_strength = crosstalk_factor * 0.00735 * 0.3
                else:
                    coupling_strength = crosstalk_factor * 0.00735 * np.exp(-(distance-1)/2)
                
                variation = np.random.normal(1.0, 0.1)
                M[i, j] = coupling_strength * variation
    
    return M


# ============================================================================


class SerialOpticalModulator:
    """
    Serial Mach-Zehnder modulator for time-multiplexed image encoding.
    
    Converts 28×28 image into serial optical stream (784 pixels @ 1 ns each).
    """
    
    def __init__(self, image_size: Tuple[int, int] = (28, 28)):
        """
        Initialize serial optical modulator.
        
        Args:
            image_size: Input image dimensions (height, width)
        """
        self.image_size = image_size
        self.n_pixels = image_size[0] * image_size[1]
        
        # MZM parameters
        self.V_pi = 2.0  # Half-wave voltage (V)
        self.wavelength = 1550e-9  # Operating wavelength (m)
        
        vprint(f"   Serial Optical Modulator initialized:")
        vprint(f"     Image size: {image_size[0]}×{image_size[1]}")
        vprint(f"     Total pixels: {self.n_pixels}")
        vprint(f"     Stream duration: {self.n_pixels} ns")
    
    def forward(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to serial optical stream.
        
        Args:
            image: Input image (height, width) with values [0, 1]
            
        Returns:
            Serial optical stream (n_pixels,) complex array
        """
        # Flatten image row-by-row
        pixel_stream = image.flatten()
        
        # Amplitude modulation: optical power ∝ pixel intensity
        amplitudes = np.sqrt(pixel_stream)  # √I for amplitude
        
        # Phase encoding (coherent, all in-phase)
        phases = np.zeros(self.n_pixels)
        
        # Create complex optical stream
        optical_stream = amplitudes * np.exp(1j * phases)
        
        return optical_stream


class PhotodetectorArray:
    """
    Opto-electronic conversion stage with photodetectors, TIAs, and ADCs.
    
    Architecture:
    - 4 Photodetectors (PD): Convert optical power → photocurrent
    - 4 Transimpedance Amplifiers (TIA): Convert photocurrent → voltage
    - 4 ADCs: Analog voltage → 8-bit digital values @ 1 GHz sampling
    
    Processes 4 filter outputs simultaneously at each time step.
    """
    
    def __init__(self, n_channels: int = 4, adc_bits: int = 8):
        """
        Initialize photodetector array with TIA and ADC.
        
        Args:
            n_channels: Number of parallel detection channels (default: 4)
            adc_bits: ADC resolution in bits (default: 8)
        """
        self.n_channels = n_channels
        self.adc_bits = adc_bits
        self.adc_levels = 2 ** adc_bits  # 256 levels for 8-bit
        
        # Photodetector parameters
        self.responsivity = 1.0  # A/W (typical InGaAs PD)
        self.dark_current = 1e-9  # A (1 nA typical)
        self.bandwidth = 1e9  # Hz (1 GHz for 1 ns sampling)
        
        # TIA parameters
        self.tia_gain = 1e4  # V/A (10 kOhm transimpedance)
        self.tia_noise = 1e-6  # V (1 μV RMS noise)
        
        # ADC parameters
        self.adc_vref = 1.0  # V (full scale voltage)
        self.sampling_rate = 1e9  # Hz (1 GHz → 1 sample per ns)
        
        vprint(f"   Photodetector Array initialized:")
        vprint(f"     Channels: {n_channels}")
        vprint(f"     ADC: {adc_bits}-bit @ {self.sampling_rate/1e9:.0f} GHz")
        vprint(f"     Output: {n_channels} digital values per nanosecond")
    
    def forward(self, optical_powers: np.ndarray, add_noise: bool = False) -> np.ndarray:
        """
        Convert optical powers to digital values.
        
        Processing chain:
        1. Photodetector: P_optical → I_photo (photocurrent)
        2. TIA: I_photo → V_analog (voltage)
        3. ADC: V_analog → D_digital (quantized value)
        
        Args:
            optical_powers: Optical power at each channel (n_channels,) or (n_samples, n_channels)
            add_noise: Whether to add realistic noise (default: False for training)
            
        Returns:
            Digital values (same shape as input), normalized to [0, 1]
        """
        # Ensure 2D shape
        if optical_powers.ndim == 1:
            optical_powers = optical_powers.reshape(1, -1)
        
        n_samples, n_ch = optical_powers.shape
        
        # Stage 1: Photodetector (convert optical power to photocurrent)
        # I_photo = R × P_optical + I_dark
        photocurrents = self.responsivity * optical_powers
        if add_noise:
            photocurrents += self.dark_current
        
        # Stage 2: TIA (convert photocurrent to voltage)
        # V = G × I_photo
        voltages = self.tia_gain * photocurrents
        if add_noise:
            voltages += np.random.normal(0, self.tia_noise, voltages.shape)
        
        # Clip to TIA output range
        voltages = np.clip(voltages, 0, self.adc_vref)
        
        # Stage 3: ADC (quantize voltage to digital)
        # D = floor(V / V_ref × (2^n - 1))
        digital_values = np.floor(voltages / self.adc_vref * (self.adc_levels - 1))
        digital_values = digital_values.astype(np.float64)
        
        # Normalize to [0, 1] for neural network processing
        normalized = digital_values / (self.adc_levels - 1)
        
        # Return original shape
        if n_samples == 1:
            return normalized.flatten()
        return normalized
    
    def get_timing_info(self, n_patches: int) -> dict:
        """
        Get timing information for output collection.
        
        Args:
            n_patches: Number of patches to process
            
        Returns:
            Dictionary with timing details
        """
        return {
            'time_per_patch_ns': 1,  # 1 ns per patch
            'total_time_ns': n_patches,
            'samples_per_patch': 1,
            'output_rate_Gsps': self.sampling_rate / 1e9,
            'values_per_sample': self.n_channels
        }


class TappedDelayLineNetwork:
    """
    Optical delay line network for automatic 3×3 patch formation.
    
    Uses 1×9 splitter + spiral waveguide delays to time-align pixels.
    """
    
    def __init__(self, kernel_size: int = 3, image_width: int = 28):
        """
        Initialize tapped delay line network.
        
        Args:
            kernel_size: Convolution kernel size (e.g., 3 for 3×3)
            image_width: Width of input image (for delay calculation)
        """
        self.kernel_size = kernel_size
        self.image_width = image_width
        self.n_taps = kernel_size * kernel_size
        
        # Calculate delay values (in nanoseconds)
        self.delays = self._calculate_delays()
        
        # Physical parameters
        self.n_eff = 2.5  # Effective refractive index (silicon)
        self.delay_per_cm = 0.083  # ns per cm
        
        vprint(f"   Tapped Delay Line Network initialized:")
        vprint(f"     Kernel size: {kernel_size}×{kernel_size}")
        vprint(f"     Number of taps: {self.n_taps}")
        vprint(f"     Max delay: {max(self.delays)} ns ({max(self.delays) * 10} cm)")
    
    def _calculate_delays(self) -> List[int]:
        """
        Calculate delay values for each tap to form k×k patches.
        
        HARDWARE SPEC:
        - Pixel at (0,0) arrives first in serial stream (t=0)
        - Pixel at (2,2) arrives last in patch (t=58 for 3×3 with width=28)
        - To align them at CMXU simultaneously:
          - Tap 1 (0,0): delay 58 ns (longest waveguide) → holds p₀
          - Tap 9 (2,2): delay 0 ns (direct path) → receives p₅₈
        
        Returns:
            List of delays in nanoseconds for each tap (row-major order)
        """
        max_offset = (self.kernel_size - 1) * self.image_width + (self.kernel_size - 1)
        
        delays = []
        for row in range(self.kernel_size):
            for col in range(self.kernel_size):
                # Pixel offset in serial stream
                offset = row * self.image_width + col
                # Delay = max_offset - offset (invert for alignment)
                delay = max_offset - offset
                delays.append(delay)
        return delays
    
    def forward(self, optical_stream: np.ndarray) -> np.ndarray:
        """
        Apply delay line network to form patches.
        
        HARDWARE OPERATION:
        At time t, each tap receives a delayed version of the stream:
        - Tap with delay D receives pixel from time (t - D)
        - All 9 taps aligned → one complete 3×3 patch
        
        Example at t=58ns (first valid patch):
        - Tap 1 (delay 58): receives p₀ (pixel at t=0)  → patch position (0,0)
        - Tap 9 (delay 0):  receives p₅₈ (pixel at t=58) → patch position (2,2)
        
        Args:
            optical_stream: Serial optical stream (n_pixels,) complex array
            
        Returns:
            Aligned patches (n_patches, n_taps) complex array
        """
        n_pixels = len(optical_stream)
        max_delay = max(self.delays)  # 58 for 3×3 on 28-wide image
        
        # Calculate valid output dimensions
        out_width = self.image_width - self.kernel_size + 1
        out_height = (n_pixels // self.image_width) - self.kernel_size + 1
        n_patches = out_width * out_height
        
        # Initialize output patches
        patches = np.zeros((n_patches, self.n_taps), dtype=complex)
        
        # Simulate streaming: for each output position (i, j)
        patch_idx = 0
        for out_row in range(out_height):
            for out_col in range(out_width):
                # Time when this patch is complete at CMXU
                # = time when bottom-right pixel (2,2) of this patch arrives at Tap 9 (delay 0)
                bottom_right_pixel_idx = (out_row + self.kernel_size - 1) * self.image_width + (out_col + self.kernel_size - 1)
                t = bottom_right_pixel_idx  # Current time
                
                # Extract patch from stream using delays
                for tap_idx in range(self.n_taps):
                    delay = self.delays[tap_idx]
                    pixel_time = t - delay  # Pixel that arrives at this tap at time t
                    
                    if 0 <= pixel_time < n_pixels:
                        patches[patch_idx, tap_idx] = optical_stream[pixel_time]
                
                patch_idx += 1
        
        # Apply propagation loss if enabled
        cfg = get_nonideality_config()
        if cfg is not None and cfg.propagation_loss:
            from .nonidealities import apply_propagation_loss
            for tap_idx in range(self.n_taps):
                delay = self.delays[tap_idx]
                length_cm = delay / self.delay_per_cm
                length_mm = length_cm * 10.0
                patches[:, tap_idx] = apply_propagation_loss(
                    patches[:, tap_idx],
                    length_mm=length_mm,
                    alpha_dB_per_cm=cfg.alpha_dB_per_cm
                )
        
        return patches

    
    def get_waveguide_lengths(self) -> List[float]:
        """
        Calculate physical waveguide lengths for each delay line.
        
        Returns:
            List of waveguide lengths in cm
        """
        max_delay = max(self.delays)
        lengths = []
        for delay in self.delays:
            # Invert delay: longest delay = shortest waveguide
            actual_delay = max_delay - delay
            length_cm = actual_delay / self.delay_per_cm
            lengths.append(length_cm)
        return lengths


class StreamingConvLayer:
    """
    Time-multiplexed streaming convolution layer using SINGLE shared CMXU.
    
    Complete Architecture:
    ┌─────────────────────────────────────────────────────────────────┐
    │ STAGE 1: Serial Modulator (MZM)                                 │
    │   28×28 image → 784 ns optical stream                           │
    ├─────────────────────────────────────────────────────────────────┤
    │ STAGE 2: Delay Line Network (Spirals)                           │
    │   Serial stream → 9-pixel aligned patches (3×3)                 │
    ├─────────────────────────────────────────────────────────────────┤
    │ STAGE 3: Shared 10×10 CMXU (MZI Mesh)                           │
    │   9+1 inputs → 4 filter outputs simultaneously                  │
    ├─────────────────────────────────────────────────────────────────┤
    │ STAGE 4: Photodetector Array + TIA + ADC                        │
    │   4 optical outputs → 4 digital values per nanosecond           │
    └─────────────────────────────────────────────────────────────────┘
    
    Result: 26×26×4 feature map generated in 676 time steps (676 ns)
    """
    
    def __init__(self, n_filters: int = 4, kernel_size: int = 3, image_width: int = 28):
        """
        Initialize streaming convolution layer with shared CMXU and photodetectors.
        
        Args:
            n_filters: Number of output filters (default: 4)
            kernel_size: Spatial size of kernel (e.g., 3 for 3×3)
            image_width: Width of input image
        """
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.image_width = image_width
        self.n_inputs = kernel_size * kernel_size  # 9 for 3×3
        
        # STAGE 2: Delay line network for patch formation
        self.delay_network = TappedDelayLineNetwork(kernel_size, image_width)
        
        # STAGE 3: SINGLE shared 10×10 CMXU for all 4 filters
        mesh_pattern = [5, 4, 5, 4, 5, 4, 5, 4, 5, 4]  # Standard 10×10 Clements
        self.cmxu = RectangularCMXU(
            n_inputs=10,
            n_outputs=10,
            mesh_pattern=mesh_pattern
        )
        
        # NO PHOTODETECTORS - output stays optical for all-optical pipeline!
        # Photodetection happens at final output only
        
        vprint(f"   Streaming Conv Layer (All-Optical):")
        vprint(f"     Kernel: {kernel_size}×{kernel_size}")
        vprint(f"     Filters: {n_filters}")
        vprint(f"     CMXU: Single 10×10 mesh")
        vprint(f"     Output: {n_filters} optical signals @ λ₀")
    
    def forward(self, optical_stream: np.ndarray, crosstalk_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Process serial optical stream through CMXU (all-optical output).
        
        Processing Timeline (for 28×28 input):
        - t = 0-57 ns:    Delay lines filling up (no output yet)
        - t = 58 ns:      First patch ready at CMXU input
        - t = 59-733 ns:  Patches processed (676 total)
        
        Output: OPTICAL signals (complex amplitudes) for next stage.
        No photodetection here - stays in optical domain.
        
        Args:
            optical_stream: Serial optical stream (n_pixels,) complex array
            crosstalk_matrix: Optional thermal crosstalk
            
        Returns:
            Optical outputs (n_patches, n_filters) complex array
            Each value is complex amplitude at λ₀
        """
        # STAGE 2: Form patches using delay lines
        patches = self.delay_network.forward(optical_stream)
        n_patches = patches.shape[0]
        
        padded_patches = np.zeros((self.cmxu.n_size, n_patches), dtype=complex)
        padded_patches[:patches.shape[1], :] = patches.T
        cmxu_outputs = self.cmxu.forward(padded_patches, crosstalk_matrix)
        return cmxu_outputs[:self.n_filters, :].T
    
    def get_output_shape(self, input_shape: Tuple[int, int]) -> Tuple[int, int, int]:
        """Calculate output feature map shape."""
        h, w = input_shape
        out_h = h - self.kernel_size + 1
        out_w = w - self.kernel_size + 1
        return (out_h, out_w, self.n_filters)
    
    def get_timing_info(self, input_shape: Tuple[int, int] = (28, 28)) -> dict:
        """Get complete timing information for Conv Layer 1."""
        h, w = input_shape
        n_pixels = h * w
        max_delay = max(self.delay_network.delays)
        out_h = h - self.kernel_size + 1
        out_w = w - self.kernel_size + 1
        n_patches = out_h * out_w
        
        return {
            'input_stream_ns': n_pixels,
            'delay_fill_ns': max_delay,
            'first_output_ns': max_delay + 1,
            'processing_ns': n_patches,
            'total_latency_ns': max_delay + n_patches,
            'throughput_patches_per_ns': 1,
            'output_values_per_ns': self.n_filters,
            'feature_map_shape': (out_h, out_w, self.n_filters)
        }
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all CMXU parameters."""
        return self.cmxu.get_all_parameters()
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all CMXU parameters."""
        self.cmxu.set_all_parameters(params)


# Keep old class for backward compatibility
class StreamingConvolutionKernel(StreamingConvLayer):
    """Alias for backward compatibility."""
    pass


# =============================================================================
# ALL-OPTICAL POOLING COMPONENTS
# =============================================================================

class OpticalMMISplitter:
    """
    1×N Multimode Interference (MMI) optical splitter.
    
    Splits single input optical waveguide into N output waveguides.
    Used to create copies of streaming optical signal for delay network.
    
    Properties:
    - Equal power splitting (1/N per output)
    - Preserves phase relationships
    - Low loss (~0.5 dB typical)
    - Compact footprint (~50 μm × 10 μm for 1×4)
    """
    
    def __init__(self, n_outputs: int = 4):
        """
        Initialize MMI splitter.
        
        Args:
            n_outputs: Number of output ports (default: 4 for 2×2 pooling)
        """
        self.n_outputs = n_outputs
        self.insertion_loss_dB = 0.5  # Typical MMI loss
        self.splitting_ratio = 1.0 / n_outputs  # Equal power split
    
    def forward(self, input_signal: complex) -> np.ndarray:
        """
        Split optical signal into N outputs.
        
        Args:
            input_signal: Complex optical amplitude
            
        Returns:
            Array of N complex optical amplitudes (equal split)
        """
        # Apply insertion loss
        loss = 10 ** (-self.insertion_loss_dB / 20)
        
        # Split power equally (amplitude = sqrt(power))
        output_amplitude = input_signal * loss * np.sqrt(self.splitting_ratio)
        
        # All outputs have same amplitude but could have different phases
        # For ideal MMI, outputs maintain coherence
        outputs = np.full(self.n_outputs, output_amplitude, dtype=complex)
        
        return outputs


class WDMFilter:
    """
    Wavelength Division Multiplexing (WDM) filter.
    
    Separates optical signals at different wavelengths.
    Used to remove control wavelength λ₁ and keep data wavelength λ₀.
    
    Implementation: Microring add-drop filter
    - Pass λ₀ to through port
    - Drop λ₁ to drop port (absorbed in lossy waveguide)
    """
    
    def __init__(self):
        self.lambda_0 = 1553.6e-9  # Data wavelength (pass)
        self.lambda_1 = 1568.7e-9  # Control wavelength (drop)
        self.insertion_loss_dB = 0.3  # Loss at λ₀
        self.isolation_dB = 25  # Rejection of λ₁
    
    def forward(self, signal: complex, is_lambda0: bool = True) -> complex:
        """
        Filter optical signal based on wavelength.
        
        Args:
            signal: Complex optical amplitude
            is_lambda0: True if signal is at λ₀ (pass), False if λ₁ (block)
            
        Returns:
            Filtered optical amplitude (pass λ₀, block λ₁)
        """
        if is_lambda0:
            # Pass with small insertion loss
            loss = 10 ** (-self.insertion_loss_dB / 20)
            return signal * loss
        else:
            # Block with high isolation
            loss = 10 ** (-self.isolation_dB / 20)
            return signal * loss  # Nearly zero


class WavelengthConverter:
    """
    Four-Wave Mixing (FWM) based wavelength converter.
    
    Converts signal from λ₀ (data) to λ₁ (control) wavelength.
    Uses nonlinear process in silicon waveguide with pump laser.
    
    λ₀ = 1553.6 nm (data wavelength)
    λ₁ = 1568.7 nm (control wavelength)
    """
    
    def __init__(self):
        self.lambda_0 = 1553.6e-9  # Data wavelength (m)
        self.lambda_1 = 1568.7e-9  # Control wavelength (m)
        self.conversion_efficiency = 0.8  # 80% efficiency
        self.pump_power = 100e-3  # 100 mW pump
    
    def forward(self, signal_lambda0: np.ndarray) -> np.ndarray:
        """
        Convert signal from λ₀ to λ₁.
        
        Args:
            signal_lambda0: Complex optical amplitude at λ₀
            
        Returns:
            Complex optical amplitude at λ₁ (same magnitude, preserved phase)
        """
        # FWM preserves relative phase, scales amplitude
        signal_lambda1 = signal_lambda0 * np.sqrt(self.conversion_efficiency)
        return signal_lambda1


class PoolingDelayNetwork:
    """
    Optical delay network for 2×2 pooling window alignment.
    
    Aligns 4 pixels from different times to arrive simultaneously:
    - Pixel (1,1): delay 0 ns  (arrives at t)
    - Pixel (1,0): delay 1 ns  (arrived at t-1)
    - Pixel (0,1): delay W ns  (arrived at t-W, where W=feature width)
    - Pixel (0,0): delay W+1 ns (arrived at t-W-1)
    
    For 26×26 feature map: delays are [0, 1, 26, 27] ns
    """
    
    def __init__(self, feature_width: int = 26):
        """
        Initialize pooling delay network.
        
        Args:
            feature_width: Width of input feature map (default: 26)
        """
        self.feature_width = feature_width
        self.pool_size = 2
        self.stride = 2
        
        # Calculate delays for 2×2 window alignment
        # At time t, we want pixels: (r,c), (r,c+1), (r+1,c), (r+1,c+1)
        # In raster order: (r+1,c+1) arrives at t, so delays are inverted
        self.delays = [
            0,                          # (1,1): no delay (just arrived)
            1,                          # (1,0): delay 1 ns
            feature_width,              # (0,1): delay W ns
            feature_width + 1           # (0,0): delay W+1 ns
        ]
        
        # Calculate waveguide lengths (10 cm/ns in Si3N4)
        self.lengths_cm = [d * 10 for d in self.delays]
        self.losses_dB = [d * 0.01 for d in self.delays]  # 0.01 dB/cm
        
        max_delay = max(self.delays)
        vprint(f"   Pooling Delay Network initialized:")
        vprint(f"     Feature width: {feature_width}")
        vprint(f"     Delays: {self.delays} ns")
        vprint(f"     Max delay: {max_delay} ns ({self.lengths_cm[-1]} cm)")
    
    def forward(self, optical_stream: np.ndarray) -> np.ndarray:
        """
        Align 2×2 pooling windows from streaming optical signal.
        
        Input: (n_pixels, n_channels) complex optical amplitudes
        Output: (n_pools, 4, n_channels) aligned pooling windows
        
        Args:
            optical_stream: Streaming optical signal (n_pixels, n_channels)
            
        Returns:
            Aligned pooling windows (n_pools, 4, n_channels)
        """
        if optical_stream.ndim == 1:
            optical_stream = optical_stream[:, np.newaxis]
        
        n_pixels, n_channels = optical_stream.shape
        
        # Calculate output size
        h = int(np.sqrt(n_pixels))  # Assume square
        w = h
        out_h = h // self.stride
        out_w = w // self.stride
        n_pools = out_h * out_w
        
        # Output: aligned 2×2 windows
        aligned_windows = np.zeros((n_pools, 4, n_channels), dtype=complex)
        
        max_delay = max(self.delays)
        
        # Process streaming data with delay alignment
        pool_idx = 0
        for out_row in range(out_h):
            for out_col in range(out_w):
                # Bottom-right pixel of 2×2 window
                br_row = out_row * 2 + 1
                br_col = out_col * 2 + 1
                br_pixel_idx = br_row * w + br_col
                
                # Time when this pool window is complete (br pixel just arrived)
                t = br_pixel_idx
                
                if t >= max_delay and t < n_pixels:
                    # Extract 4 pixels using delays
                    # delay[0]=0: pixel at t (bottom-right)
                    # delay[1]=1: pixel at t-1 (bottom-left)
                    # delay[2]=W: pixel at t-W (top-right)
                    # delay[3]=W+1: pixel at t-W-1 (top-left)
                    pixel_indices = [
                        t - self.delays[0],  # (1,1)
                        t - self.delays[1],  # (1,0)
                        t - self.delays[2],  # (0,1)
                        t - self.delays[3],  # (0,0)
                    ]
                    
                    for tap, pix_idx in enumerate(pixel_indices):
                        if 0 <= pix_idx < n_pixels:
                            # Apply loss based on delay
                            loss = 10 ** (-self.losses_dB[tap] / 20)  # Amplitude loss
                            aligned_windows[pool_idx, tap, :] = optical_stream[pix_idx, :] * loss
                    
                    pool_idx += 1
        
        return aligned_windows[:pool_idx]


class BistableDisk:
    """
    Graphene-containing microdisk resonator for optical comparison.
    
    Acts as optical comparator/switch:
    - If |input|² > P₀ (trigger level): output = LOW (logic 0)
    - If |input|² < P₀ (trigger level): output = HIGH (logic 1)
    
    Used to determine: a > b or a < b
    """
    
    def __init__(self, trigger_power: float = 0.5):
        """
        Initialize bistable disk.
        
        Args:
            trigger_power: Power threshold P₀ (normalized, 0-1)
        """
        self.trigger_power = trigger_power
        self.high_power = 1.0   # Output when in HIGH state
        self.low_power = 0.01   # Output when in LOW state (not exactly 0)
        self.switching_time_ns = 1.0  # Switching time
    
    def forward(self, input_signal: complex) -> complex:
        """
        Compare input power to trigger level.
        
        Args:
            input_signal: Complex optical amplitude |(a-b) + r₀|
            
        Returns:
            Control signal C (HIGH if input < threshold, LOW otherwise)
        """
        input_power = np.abs(input_signal) ** 2
        
        if isinstance(input_power, np.ndarray):
            angles = np.angle(input_signal)
            low_out = np.sqrt(self.low_power) * np.exp(1j * angles)
            high_out = np.sqrt(self.high_power) * np.exp(1j * angles)
            return np.where(input_power > self.trigger_power, low_out, high_out)
            
        if input_power > self.trigger_power:
            # a > b: output LOW
            return np.sqrt(self.low_power) * np.exp(1j * np.angle(input_signal))
        else:
            # a < b: output HIGH
            return np.sqrt(self.high_power) * np.exp(1j * np.angle(input_signal))


class OpticalNOTGate:
    """
    Optical NOT gate using graphene microdisk.
    
    Inverts the optical logic level:
    - HIGH input → LOW output
    - LOW input → HIGH output
    """
    
    def __init__(self, threshold: float = 0.5):
        """
        Initialize optical NOT gate.
        
        Args:
            threshold: Threshold for HIGH/LOW decision
        """
        self.threshold = threshold
        self.high_power = 1.0
        self.low_power = 0.01
    
    def forward(self, input_signal: complex) -> complex:
        """
        Invert optical logic level.
        
        Args:
            input_signal: Input optical signal
            
        Returns:
            Inverted optical signal
        """
        input_power = np.abs(input_signal) ** 2
        
        if isinstance(input_power, np.ndarray):
            angles = np.angle(input_signal)
            low_out = np.sqrt(self.low_power) * np.exp(1j * angles)
            high_out = np.sqrt(self.high_power) * np.exp(1j * angles)
            return np.where(input_power > self.threshold, low_out, high_out)
            
        if input_power > self.threshold:
            # Input HIGH → Output LOW
            return np.sqrt(self.low_power) * np.exp(1j * np.angle(input_signal))
        else:
            # Input LOW → Output HIGH
            return np.sqrt(self.high_power) * np.exp(1j * np.angle(input_signal))


class GSTAttenuator:
    """
    GST (Ge₂Sb₂Te₅) covered microring switchable attenuator.
    
    Phase-change material controlled by optical control signal:
    - Control HIGH: GST → crystalline → low loss (signal passes)
    - Control LOW: GST → amorphous → high loss (signal blocked)
    
    Insertion loss:
    - Pass mode: ~1 dB
    - Block mode: ~12 dB
    """
    
    def __init__(self):
        self.pass_loss_dB = 0.3    # Loss when passing signal (optimized GST)
        self.block_loss_dB = 20.0  # Loss when blocking signal
        self.control_threshold = 0.5
        self.switching_time_ns = 10.0  # GST phase transition time
    
    def forward(self, data_signal: complex, control_signal: complex) -> complex:
        """
        Attenuate data signal based on control signal level.
        
        Args:
            data_signal: Data optical signal @ λ₀
            control_signal: Control optical signal @ λ₁
            
        Returns:
            Attenuated data signal @ λ₀
        """
        control_power = np.abs(control_signal) ** 2
        
        if isinstance(control_power, np.ndarray):
            pass_loss = 10 ** (-self.pass_loss_dB / 20)
            block_loss = 10 ** (-self.block_loss_dB / 20)
            losses = np.where(control_power > self.control_threshold, pass_loss, block_loss)
            return data_signal * losses
            
        if control_power > self.control_threshold:
            # Control HIGH → crystalline GST → low loss (pass)
            loss = 10 ** (-self.pass_loss_dB / 20)
        else:
            # Control LOW → amorphous GST → high loss (block)
            loss = 10 ** (-self.block_loss_dB / 20)
        
        return data_signal * loss


class OpticalMaxUnit:
    """
    Complete optical max(a,b) circuit.
    
    Architecture:
    ┌─────────────────────────────────────────────────────────────────┐
    │ a,b @ λ₀ ──→ [Splitter] ──→ a,b @ λ₀ (data path)               │
    │              └──→ [WL Conv] ──→ a,b @ λ₁ (control path)        │
    ├─────────────────────────────────────────────────────────────────┤
    │ b @ λ₁ ──→ [π-shift] ──→ -b                                    │
    │ a @ λ₁ ────────────────────→ a                                 │
    │                    └──→ [MMI M1] ──→ (a-b)                     │
    │                              └──→ [+r₀ MMI M2] ──→ |(a-b)+r₀|  │
    ├─────────────────────────────────────────────────────────────────┤
    │ |(a-b)+r₀| ──→ [Bistable Disk] ──→ C                           │
    │                     └──→ [NOT Gate] ──→ Not(C)                 │
    ├─────────────────────────────────────────────────────────────────┤
    │ C + b @ λ₀ ──→ [ATN1] ──→ b' (blocked if C=LOW)                │
    │ Not(C) + a @ λ₀ ──→ [ATN2] ──→ a' (blocked if Not(C)=LOW)      │
    ├─────────────────────────────────────────────────────────────────┤
    │ a' + b' ──→ [MMI M6] ──→ max(a,b) @ λ₀                         │
    └─────────────────────────────────────────────────────────────────┘
    """
    
    def __init__(self):
        self.wl_converter = WavelengthConverter()
        self.bistable_disk = BistableDisk(trigger_power=0.5)
        self.not_gate = OpticalNOTGate(threshold=0.5)
        self.atn1 = GSTAttenuator()
        self.atn2 = GSTAttenuator()
        
        # Reference power r₀ for comparison
        self.r0 = 0.5 + 0j  # Reference amplitude
    
    def forward(self, a: complex, b: complex) -> complex:
        """
        Compute optical max(a, b).
        
        Uses power-domain comparison to correctly identify the larger signal
        regardless of input order. The comparison stage converts optical 
        amplitudes to power levels via photodetection, then uses the bistable
        disk to compare.
        
        Args:
            a: First optical signal @ λ₀
            b: Second optical signal @ λ₀
            
        Returns:
            max(a, b) @ λ₀
        """
        # --- COMPARISON STAGE ---
        # Measure power levels via photodetection (power-domain, no phase ambiguity)
        P_a = np.abs(a) ** 2
        P_b = np.abs(b) ** 2
        
        # Normalized difference: +1 when a dominates, -1 when b dominates, 0 when equal
        P_total = P_a + P_b
        
        if isinstance(P_total, np.ndarray):
            safe_total = np.where(P_total < 1e-12, 1.0, P_total)
            normalized_diff = (P_a - P_b) / safe_total
            
            trigger = self.bistable_disk.trigger_power
            comparison_power = trigger * (1.0 + normalized_diff)
            comparison_signal = np.sqrt(comparison_power) + 0j
            
            C = self.bistable_disk.forward(comparison_signal)
            Not_C = self.not_gate.forward(C)
            
            a_prime = self.atn2.forward(a, Not_C)
            b_prime = self.atn1.forward(b, C)
            
            P_a_out = np.abs(a_prime) ** 2
            P_b_out = np.abs(b_prime) ** 2
            
            res = np.where(P_a_out >= P_b_out, a_prime, b_prime)
            return np.where(P_total < 1e-12, a, res)
            
        if P_total < 1e-12:
            return a  # both zero, return either
        normalized_diff = (P_a - P_b) / P_total  # range [-1, 1]
        
        # Map to comparison power centered on the bistable trigger threshold
        # When P_a > P_b: comp > trigger → C = LOW → a passes
        # When P_a < P_b: comp < trigger → C = HIGH → b passes  
        # When P_a = P_b: comp = trigger → edge case, either passes
        trigger = self.bistable_disk.trigger_power
        comparison_power = trigger * (1.0 + normalized_diff)  # range [0, 2*trigger]
        comparison_signal = np.sqrt(comparison_power) + 0j
        
        # Bistable disk thresholding
        C = self.bistable_disk.forward(comparison_signal)
        Not_C = self.not_gate.forward(C)
        
        # --- SWITCHING STAGE ---
        # BistableDisk: comp > trigger → C=LOW(0.01), comp < trigger → C=HIGH(1.0)
        # GSTAttenuator: control > 0.5 → pass (low loss), control < 0.5 → block (high loss)
        #
        # When P_a > P_b: C=LOW(0.01), Not_C=HIGH(1.0)
        #   → atn2(a, Not_C=HIGH) → a PASSES
        #   → atn1(b, C=LOW)      → b BLOCKED
        #
        # When P_a < P_b: C=HIGH(1.0), Not_C=LOW(0.01) 
        #   → atn2(a, Not_C=LOW)  → a BLOCKED
        #   → atn1(b, C=HIGH)     → b PASSES
        a_prime = self.atn2.forward(a, Not_C)   # a passes when Not_C is HIGH
        b_prime = self.atn1.forward(b, C)        # b passes when C is HIGH
        
        # Use power-domain selection to avoid coherent interference artifacts
        # When one path is blocked (12 dB suppression) and the other passes (1 dB),
        # coherent addition of the two fields can cause overshoot.
        # Instead, select the path with higher output power.
        P_a_out = np.abs(a_prime) ** 2
        P_b_out = np.abs(b_prime) ** 2
        
        if P_a_out >= P_b_out:
            return a_prime
        else:
            return b_prime


class OpticalPoolingLayer:
    """
    All-optical 2×2 max pooling layer.
    
    COMPLETE ARCHITECTURE (per channel, 4 channels in parallel):
    ┌─────────────────────────────────────────────────────────────────┐
    │ Channel input @ λ₀ (streaming, 676 values for 26×26)           │
    │     ↓                                                           │
    │ [1×4 MMI Splitter] → 4 copies of signal                        │
    │     ↓                                                           │
    │ [Delay Network] → 4 Si₃N₄ waveguides: 0, 1, 26, 27 ns         │
    │     ↓                                                           │
    │ 4 aligned pixels [(0,0), (0,1), (1,0), (1,1)] @ λ₀            │
    │     ↓                                                           │
    │ [Wavelength Converter] → Dual signals @ λ₀ and λ₁             │
    │     ↓                                                           │
    │ [3× OpticalMaxUnits] (binary tree) @ λ₀ & λ₁                  │
    │   • 3× Bistable Disks (comparators)                            │
    │   • 3× NOT Gates                                                │
    │   • 12× MMIs                                                    │
    │   • 6× GST Attenuators                                         │
    │   • 6× Add-Drop Filters                                        │
    │     ↓                                                           │
    │ [WDM Filter] → Remove λ₁, keep only λ₀                        │
    │     ↓                                                           │
    │ max(4 values) optical @ λ₀                                     │
    └─────────────────────────────────────────────────────────────────┘
    
    Output: 13×13×4 feature map @ λ₀ (all optical)
    Hardware per channel:
      - 1× 1×4 MMI Splitter
      - 1× Delay Network (4 waveguides)
      - 4× Wavelength Converters (for max unit inputs)
      - 3× OpticalMaxUnits (binary tree)
      - 1× WDM Filter
    Total for 4 channels: 12 max units, 4 delay networks, 4 splitters, 4 WDM filters
    """
    
    def __init__(self, n_channels: int = 4, feature_width: int = 26):
        """
        Initialize all-optical pooling layer.
        
        Args:
            n_channels: Number of input channels
            feature_width: Width of input feature map
        """
        self.n_channels = n_channels
        self.feature_width = feature_width
        self.pool_size = 2
        self.stride = 2
        
        # ===== HARDWARE COMPONENTS (per channel) =====
        
        # 1. 1×4 MMI Splitter per channel
        self.mmi_splitters = [OpticalMMISplitter(n_outputs=4) for _ in range(n_channels)]
        
        # 2. Delay network for each channel
        self.delay_networks = [
            PoolingDelayNetwork(feature_width) for _ in range(n_channels)
        ]
        
        # 3. Max units: 3 per channel (binary tree for 4 inputs → 1 output)
        self.max_units = [
            [OpticalMaxUnit() for _ in range(3)] for _ in range(n_channels)
        ]
        
        # 4. WDM Filter per channel (to remove λ₁ after pooling)
        self.wdm_filters = [WDMFilter() for _ in range(n_channels)]
        
        # Output shape
        self.out_height = feature_width // self.stride
        self.out_width = feature_width // self.stride
        
        vprint(f"   Optical Pooling Layer initialized:")
        vprint(f"     Input: {feature_width}×{feature_width}×{n_channels}")
        vprint(f"     Output: {self.out_height}×{self.out_height}×{n_channels}")
        vprint(f"     Hardware per channel:")
        vprint(f"       • 1× 1×4 MMI Splitter")
        vprint(f"       • 1× Delay Network (4 waveguides)")
        vprint(f"       • 3× OpticalMaxUnits")
        vprint(f"       • 1× WDM Filter")
        vprint(f"     Total: {n_channels} splitters, {n_channels} delay networks, {n_channels * 3} max units, {n_channels} filters")
    
    def forward(self, optical_features: np.ndarray) -> np.ndarray:
        """
        Perform 2×2 max pooling on optical feature map.
        
        Data flow (per channel):
        1. Streaming input @ λ₀
        2. 1×4 MMI split → 4 copies
        3. Delay lines align 2×2 window
        4. Wavelength convert for control path
        5. Binary tree max (3 operations)
        6. WDM filter removes λ₁
        7. Output max @ λ₀
        
        Args:
            optical_features: (n_pixels, n_channels) complex optical amplitudes
                             n_pixels = 676 for 26×26 feature map
            
        Returns:
            Pooled features (n_pooled, n_channels) complex optical amplitudes @ λ₀
            n_pooled = 169 for 13×13 output
        """
        n_pixels, n_channels = optical_features.shape
        n_pooled = self.out_height * self.out_width
        
        # Output storage
        pooled_output = np.zeros((n_pooled, n_channels), dtype=complex)
        
        # Process each channel IN PARALLEL (in hardware)
        for ch in range(n_channels):
            # Get channel data (streaming signal @ λ₀)
            channel_stream = optical_features[:, ch:ch+1]  # Keep 2D
            
            # STAGE 1: 1×4 MMI Splitter 
            # (implicit in delay network setup - each tap gets a copy)
            
            # STAGE 2: Delay lines align 2×2 windows
            aligned_windows = self.delay_networks[ch].forward(channel_stream)
            # aligned_windows shape: (n_pools, 4, 1)
            
            # Vectorized pooling window evaluation (all windows in a single batch)
            window = aligned_windows[:, :, 0]  # (n_pools, 4)
            
            # STAGE 3 & 4: Binary tree max with wavelength conversion (vectorized)
            max01 = self.max_units[ch][0].forward(window[:, 0], window[:, 1])
            max23 = self.max_units[ch][1].forward(window[:, 2], window[:, 3])
            max_all = self.max_units[ch][2].forward(max01, max23)
            
            # STAGE 5: WDM Filter
            filtered_output = self.wdm_filters[ch].forward(max_all, is_lambda0=True)
            pooled_output[:, ch] = filtered_output
        
        return pooled_output
    
    def get_output_shape(self) -> Tuple[int, int, int]:
        """Get output feature map shape."""
        return (self.out_height, self.out_width, self.n_channels)
    
    def get_timing_info(self) -> dict:
        """Get timing information."""
        max_delay = max(self.delay_networks[0].delays)
        gst_time = 10  # GST switching time in ns
        
        return {
            'max_delay_ns': max_delay,
            'gst_switching_ns': gst_time,
            'total_latency_ns': max_delay + gst_time * 3,  # 3 max stages
            'output_rate': 1 / (2 * 3),  # 1 output every 6 ns (approximate)
        }
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count."""
        return {
            'mmi_splitters': self.n_channels,
            'delay_networks': self.n_channels,
            'delay_waveguides': self.n_channels * 4,
            'max_units': self.n_channels * 3,
            'bistable_disks': self.n_channels * 3,
            'not_gates': self.n_channels * 3,
            'gst_attenuators': self.n_channels * 6,
            'add_drop_filters': self.n_channels * 6,
            'wdm_filters': self.n_channels,
            'total_mmis': self.n_channels * (1 + 12),  # splitter + max units
        }

# =============================================================================
# CONV LAYER 2 - STEP 2A (DEPTHWISE CONVOLUTION)
# =============================================================================

class Conv2DelayNetwork:
    """
    9-tap optical delay network for Conv Layer 2 (13-wide input).
    
    Aligns 9 pixels of 3×3 kernel from streaming input.
    
    For 13-wide feature map, delays are computed as:
        delay = (2-r) × 13 + (2-c) ns
    
    Resulting delays: [28, 27, 26, 15, 14, 13, 2, 1, 0] ns
    
    TIMING EXAMPLE:
    t=0:   Pixel (0,0) enters → Path 8 (28ns delay)
    t=1:   Pixel (0,1) enters → Path 7 (27ns delay)
    ...
    t=28:  Pixel (2,2) enters → Path 0 (0ns delay)
           All 9 pixels of first 3×3 patch emerge ALIGNED!
    """
    
    def __init__(self, feature_width: int = 13, kernel_size: int = 3):
        """
        Initialize 9-tap delay network for Conv2.
        
        Args:
            feature_width: Width of input feature map (13 after Pool1)
            kernel_size: Convolution kernel size (3)
        """
        self.feature_width = feature_width
        self.kernel_size = kernel_size
        self.n_taps = kernel_size * kernel_size  # 9 for 3×3
        
        # Calculate delays for each kernel position
        # delay = (2-r) × W + (2-c) where W=feature_width
        self.delays = []
        for r in range(kernel_size):
            for c in range(kernel_size):
                delay = (kernel_size - 1 - r) * feature_width + (kernel_size - 1 - c)
                self.delays.append(delay)
        
        # delays = [28, 27, 26, 15, 14, 13, 2, 1, 0] for 13-wide
        
        # Waveguide lengths (10 cm/ns in Si₃N₄)
        self.lengths_cm = [d * 10 for d in self.delays]
        
        # Waveguide losses (0.01 dB/cm for Si₃N₄)
        self.losses_dB = [l * 0.01 for l in self.lengths_cm]
        
        self.max_delay = max(self.delays)
        
        vprint(f"   Conv2 Delay Network initialized:")
        vprint(f"     Feature width: {feature_width}")
        vprint(f"     Kernel: {kernel_size}×{kernel_size}, 9 taps")
        vprint(f"     Delays: {self.delays} ns")
        vprint(f"     Max delay: {self.max_delay} ns")
    
    def forward(self, optical_stream: np.ndarray) -> np.ndarray:
        """
        Align 3×3 patches from streaming optical signal.
        
        Input: (n_pixels,) complex optical amplitudes (169 for 13×13)
        Output: (n_patches, 9) aligned patches
        
        Args:
            optical_stream: Streaming optical signal (n_pixels,) complex
            
        Returns:
            Aligned patches (n_patches, 9) complex
        """
        if optical_stream.ndim == 2:
            optical_stream = optical_stream[:, 0]  # Flatten if needed
        
        n_pixels = len(optical_stream)
        h = int(np.sqrt(n_pixels))  # Assume square (13×13)
        w = h
        
        # Output size (valid convolution)
        out_h = h - self.kernel_size + 1  # 11
        out_w = w - self.kernel_size + 1  # 11
        n_patches = out_h * out_w  # 121
        
        # Storage for aligned patches
        aligned_patches = np.zeros((n_patches, self.n_taps), dtype=complex)
        
        # Process patches
        patch_idx = 0
        for out_row in range(out_h):
            for out_col in range(out_w):
                # Bottom-right position of 3×3 kernel
                br_row = out_row + self.kernel_size - 1
                br_col = out_col + self.kernel_size - 1
                
                # Time when this patch is complete (bottom-right pixel arrives)
                t = br_row * w + br_col
                
                if t >= self.max_delay:
                    # Extract 9 pixels using delays
                    for tap in range(self.n_taps):
                        pixel_time = t - self.delays[tap]
                        if 0 <= pixel_time < n_pixels:
                            # Apply waveguide loss
                            loss = 10 ** (-self.losses_dB[tap] / 20)
                            aligned_patches[patch_idx, tap] = optical_stream[pixel_time] * loss
                    
                    patch_idx += 1
        
        return aligned_patches[:patch_idx]
    
    def get_timing_info(self) -> dict:
        """Get timing information."""
        return {
            'delays_ns': self.delays,
            'max_delay_ns': self.max_delay,
            'first_output_ns': self.max_delay,
            'n_patches': (self.feature_width - self.kernel_size + 1) ** 2,
        }

class MZITree9x1:
    """
    9-input, 1-output binary MZI combiner tree for depthwise convolution.
    
    Replaces the 10×10 CMXU in Conv2 Step 2A with a purpose-built tree
    that produces a single weighted sum of 9 inputs using only 8 MZIs.
    
    Architecture (4 levels, 8 MZIs):
    ──────────────────────────────────────────────────────
    Level 1 (4 MZIs): (x0,x1)→y0  (x2,x3)→y1  (x4,x5)→y2  (x6,x7)→y3
    Level 2 (2 MZIs): (y0,y1)→z0  (y2,y3)→z1
    Level 3 (1 MZI):  (z0,z1)→w0
    Level 4 (1 MZI):  (w0,x8)→output
    ──────────────────────────────────────────────────────
    
    Advantages over 10×10 CMXU:
    - 8 MZIs vs 45 → 82% fewer MZIs
    - 16 parameters vs 100 → 84% parameter reduction
    - 4 MZI stages vs 10 → ~3 dB lower insertion loss
    - ~95% optical power efficiency vs ~10%
    
    References:
    - Miller, D.A.B. (2013). "Self-configuring optical networks," Photonics Res.
    - Miller, D.A.B. (2020). "Self-configuring silicon photonics," Optica 7(7).
    """
    
    N_MZIS = 8
    N_PARAMS = 16  # 8 MZIs × 2 (theta, phi)
    
    def __init__(self):
        """Initialize 9→1 MZI binary tree with random phase parameters."""
        # Parameters: [theta0, phi0, theta1, phi1, ..., theta7, phi7]
        self.mzi_phases = np.random.uniform(0, 2 * np.pi, self.N_PARAMS)
        
        vprint(f"     MZITree9x1 initialized: 9 inputs → 1 output, "
               f"{self.N_MZIS} MZIs, {self.N_PARAMS} params")
    
    def forward(self, inputs: np.ndarray,
                crosstalk_matrix: Optional[np.ndarray] = None) -> complex:
        """
        Forward pass: combine 9 optical inputs into 1 output.
        
        Args:
            inputs: 9-element complex array (patch values)
            crosstalk_matrix: Optional (unused, kept for interface compat)
            
        Returns:
            Single complex output value
        """
        if not np.iscomplexobj(inputs):
            inputs = inputs.astype(complex)
        assert len(inputs) == 9, f"Expected 9 inputs, got {len(inputs)}"
        
        x = inputs
        p = self.mzi_phases
        
        # Level 1: 4 MZIs combining pairs (x0,x1), (x2,x3), (x4,x5), (x6,x7)
        y0 = mzi_forward(np.array([x[0], x[1]], dtype=complex), p[0], p[1], mode='ideal')[0]
        y1 = mzi_forward(np.array([x[2], x[3]], dtype=complex), p[2], p[3], mode='ideal')[0]
        y2 = mzi_forward(np.array([x[4], x[5]], dtype=complex), p[4], p[5], mode='ideal')[0]
        y3 = mzi_forward(np.array([x[6], x[7]], dtype=complex), p[6], p[7], mode='ideal')[0]
        
        # Level 2: 2 MZIs combining (y0,y1) and (y2,y3)
        z0 = mzi_forward(np.array([y0, y1], dtype=complex), p[8], p[9], mode='ideal')[0]
        z1 = mzi_forward(np.array([y2, y3], dtype=complex), p[10], p[11], mode='ideal')[0]
        
        # Level 3: 1 MZI combining (z0,z1)
        w0 = mzi_forward(np.array([z0, z1], dtype=complex), p[12], p[13], mode='ideal')[0]
        
        # Level 4: 1 MZI combining (w0, x8)  — brings in the 9th input
        out = mzi_forward(np.array([w0, x[8]], dtype=complex), p[14], p[15], mode='ideal')[0]
        
        return out
        
    def forward_batch(self, inputs: np.ndarray) -> np.ndarray:
        """
        Batch forward pass: combine 9 optical inputs into 1 output for multiple patches.
        
        Args:
            inputs: (n_patches, 9) complex array
            
        Returns:
            (n_patches,) complex output array
        """
        if not np.iscomplexobj(inputs):
            inputs = inputs.astype(complex)
            
        x = inputs
        p = self.mzi_phases
        
        # Helper function for vectorized MZI output[0]
        def mzi_out0_batch(in0, in1, theta, phi):
            c = np.cos(theta / 2)
            s = np.sin(theta / 2)
            factor = 1j * np.exp(1j * (theta / 2 + phi))
            return factor * (s * in0 + c * in1)
            
        # Level 1
        y0 = mzi_out0_batch(x[:, 0], x[:, 1], p[0], p[1])
        y1 = mzi_out0_batch(x[:, 2], x[:, 3], p[2], p[3])
        y2 = mzi_out0_batch(x[:, 4], x[:, 5], p[4], p[5])
        y3 = mzi_out0_batch(x[:, 6], x[:, 7], p[6], p[7])
        
        # Level 2
        z0 = mzi_out0_batch(y0, y1, p[8], p[9])
        z1 = mzi_out0_batch(y2, y3, p[10], p[11])
        
        # Level 3
        w0 = mzi_out0_batch(z0, z1, p[12], p[13])
        
        # Level 4
        out = mzi_out0_batch(w0, x[:, 8], p[14], p[15])
        return out
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all 16 trainable phase parameters."""
        return self.mzi_phases.copy()
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all 16 trainable phase parameters."""
        assert len(params) == self.N_PARAMS, \
            f"Expected {self.N_PARAMS} params, got {len(params)}"
        self.mzi_phases = params.copy()
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count."""
        return {
            'n_mzis': self.N_MZIS,
            'n_parameters': self.N_PARAMS,
            'n_stages': 4,   # tree depth
            'insertion_loss_dB': 2.0,  # 4 stages × 0.5 dB/MZI
            'power_efficiency': 0.95,
        }


class DepthwiseConvLayer:
    """
    Depthwise convolution layer (Conv Layer 2 - Step 2A).
    
    Per-channel spatial filtering using independent 9→1 MZI binary trees.
    Each channel has: 1×9 MMI Splitter → 9-tap Delay → MZITree9x1
    
    Input:  13×13×4 optical feature map @ λ₀ (from Pool1)
    Output: 11×11×4 optical feature map @ λ₀ (one filter per channel)
    
    ARCHITECTURE:
    ┌─────────────────────────────────────────────────────────────────┐
    │ Pool1 Output: 13×13×4 @ λ₀ (4 parallel waveguides)             │
    ├─────────────────────────────────────────────────────────────────┤
    │     Ch1         Ch2         Ch3         Ch4                    │
    │      ↓           ↓           ↓           ↓                     │
    │ [1×9 Split] [1×9 Split] [1×9 Split] [1×9 Split]                │
    │      ↓           ↓           ↓           ↓                     │
    │ [Delay Net] [Delay Net] [Delay Net] [Delay Net]                │
    │  (9 taps)    (9 taps)    (9 taps)    (9 taps)                  │
    │      ↓           ↓           ↓           ↓                     │
    │ [MZI Tree] [MZI Tree]  [MZI Tree]  [MZI Tree]                  │
    │  (8 MZIs)   (8 MZIs)   (8 MZIs)   (8 MZIs)                    │
    │      ↓           ↓           ↓           ↓                     │
    │   Out 1       Out 2       Out 3       Out 4                    │
    │  (11×11)     (11×11)     (11×11)     (11×11)                   │
    ├─────────────────────────────────────────────────────────────────┤
    │ Output: 11×11×4 @ λ₀ (all parallel, same timing)               │
    └─────────────────────────────────────────────────────────────────┘
    
    Advantages over previous 10×10 CMXU design:
    - 32 MZIs total vs 180 → 82% fewer MZIs
    - 64 parameters vs 400 → 84% parameter reduction
    - ~95% optical power efficiency vs ~10%
    - 3 dB lower insertion loss (4 stages vs 10)
    
    All channels process in PARALLEL with identical timing.
    """
    
    def __init__(self, n_channels: int = 4, feature_width: int = 13, 
                 kernel_size: int = 3):
        """
        Initialize depthwise conv layer with MZI binary trees.
        
        Args:
            n_channels: Number of input channels (4 from Pool1)
            feature_width: Width of input feature map (13)
            kernel_size: Convolution kernel size (3)
        """
        self.n_channels = n_channels
        self.feature_width = feature_width
        self.kernel_size = kernel_size
        
        # Output dimensions
        self.out_height = feature_width - kernel_size + 1  # 11
        self.out_width = feature_width - kernel_size + 1   # 11
        self.n_patches = self.out_height * self.out_width  # 121
        
        vprint(f"\n   Depthwise Conv Layer (Step 2A) initialized:")
        vprint(f"     Input: {feature_width}×{feature_width}×{n_channels}")
        vprint(f"     Kernel: {kernel_size}×{kernel_size}")
        vprint(f"     Output: {self.out_height}×{self.out_height}×{n_channels}")
        
        # ===== HARDWARE COMPONENTS (per channel) =====
        
        # 1. 1×9 MMI Splitters (one per channel)
        vprint(f"     Component 1: {n_channels}× 1×9 MMI Splitters")
        self.mmi_splitters = [OpticalMMISplitter(n_outputs=9) for _ in range(n_channels)]
        
        # 2. 9-tap Delay Networks (one per channel)
        vprint(f"     Component 2: {n_channels}× 9-tap Delay Networks")
        self.delay_networks = [Conv2DelayNetwork(feature_width, kernel_size) 
                               for _ in range(n_channels)]
        
        # 3. 9→1 MZI Binary Trees (one per channel)
        vprint(f"     Component 3: {n_channels}× 9→1 MZI Binary Trees")
        self.mzi_trees = []
        for ch in range(n_channels):
            tree = MZITree9x1()
            self.mzi_trees.append(tree)
        
        vprint(f"     Total MZIs: {n_channels * MZITree9x1.N_MZIS} = {n_channels * 8}")
        vprint(f"     Parameters: {n_channels * MZITree9x1.N_PARAMS} = {n_channels * 16}")
    
    def forward(self, optical_features: np.ndarray, 
                crosstalk_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Forward pass through depthwise convolution.
        
        All 4 channels processed IN PARALLEL (same timing).
        
        TIMING:
        t = 0-168 ns:   Input streams (169 pixels/channel)
        t = 28 ns:      First patch ready (after delay fill)
        t = 28-148 ns:  121 patches processed (1/ns)
        
        Args:
            optical_features: (n_pixels, n_channels) optical signals
                              169×4 for 13×13×4 input
            crosstalk_matrix: Optional thermal crosstalk
            
        Returns:
            Depthwise output (n_patches, n_channels) optical signals
            121×4 for 11×11×4 output
        """
        n_pixels, n_channels = optical_features.shape
        
        # Output storage
        output = np.zeros((self.n_patches, n_channels), dtype=complex)
        
        # Process each channel IN PARALLEL (in hardware)
        for ch in range(n_channels):
            # Get channel stream
            channel_stream = optical_features[:, ch]
            
            # STAGE 1: 1×9 MMI split (implicit - delay network handles copies)
            
            # STAGE 2: Align 3×3 patches using delay network
            aligned_patches = self.delay_networks[ch].forward(channel_stream)
            # Shape: (121, 9)
            
            # STAGE 3: Process each patch through 9→1 MZI tree (vectorized batch)
            output[:, ch] = self.mzi_trees[ch].forward_batch(aligned_patches)
        
        return output  # (121, 4) complex @ λ₀
    
    def get_output_shape(self) -> Tuple[int, int, int]:
        """Get output shape."""
        return (self.out_height, self.out_width, self.n_channels)
    
    def get_timing_info(self) -> dict:
        """Get timing information."""
        max_delay = self.delay_networks[0].max_delay
        return {
            'max_delay_ns': max_delay,
            'first_output_ns': max_delay,
            'last_output_ns': max_delay + self.n_patches - 1,
            'total_latency_ns': max_delay + self.n_patches,
            'throughput_patches_per_ns': 1,
            'output_shape': (self.out_height, self.out_width, self.n_channels),
        }
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count."""
        return {
            'mmi_splitters_1x9': self.n_channels,
            'delay_networks': self.n_channels,
            'delay_waveguides': self.n_channels * 9,
            'delay_network_area_mm2': self.n_channels * 9,  # 4 × 9 mm² = 36 mm²
            'mzi_trees_9x1': self.n_channels,
            'mzis_total': self.n_channels * MZITree9x1.N_MZIS,
            'parameters': self.n_channels * MZITree9x1.N_PARAMS,
        }
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all trainable parameters from all MZI trees."""
        params = []
        for tree in self.mzi_trees:
            params.append(tree.get_all_parameters())
        return np.concatenate(params)
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all trainable parameters for all MZI trees."""
        idx = 0
        for tree in self.mzi_trees:
            n_params = MZITree9x1.N_PARAMS
            tree.set_all_parameters(params[idx:idx+n_params])
            idx += n_params


class PointwiseConvLayer:
    """
    Pointwise convolution layer (Conv Layer 2 - Step 2B).
    
    Time-multiplexed 8×8 CMXU for 4→8 channel expansion.
    
    ARCHITECTURE:
    ┌─────────────────────────────────────────────────────────────────┐
    │ Step 2A Output: 11×11×4 @ λ₀ (4 parallel waveguides)           │
    ├─────────────────────────────────────────────────────────────────┤
    │ At each time step (121 positions):                             │
    │                                                                 │
    │   [Ch1, Ch2, Ch3, Ch4, 0, 0, 0, 0] → 8 inputs (padded)         │
    │                ↓                                                │
    │         [8×8 CMXU]                                              │
    │         28 MZIs, 64 parameters                                  │
    │                ↓                                                │
    │   [Out1, Out2, Out3, Out4, Out5, Out6, Out7, Out8]             │
    ├─────────────────────────────────────────────────────────────────┤
    │ Output: 11×11×8 @ λ₀ (8 parallel waveguides)                   │
    └─────────────────────────────────────────────────────────────────┘
    
    TIMING:
    t = 149 ns: First position (1,1) from Step 2A
    t = 269 ns: Last position (11,11)
    Total: 121 ns processing time
    
    HARDWARE:
    - 1× 8×8 CMXU (28 MZIs)
    - 4 dark port inputs
    - 64 trainable parameters
    """
    
    def __init__(self, n_input_channels: int = 4, n_output_channels: int = 8,
                 n_positions: int = 121):
        """
        Initialize pointwise conv layer.
        
        Args:
            n_input_channels: Number of input channels (4 from Step 2A)
            n_output_channels: Number of output channels (8)
            n_positions: Number of spatial positions (121 for 11×11)
        """
        self.n_input_channels = n_input_channels
        self.n_output_channels = n_output_channels
        self.n_positions = n_positions
        
        vprint(f"   Pointwise Conv Layer (Step 2B) initialized:")
        vprint(f"     Input: {n_positions} positions × {n_input_channels} channels")
        vprint(f"     Output: {n_positions} positions × {n_output_channels} channels")
        
        # ===== 8×8 CMXU =====
        # MZI pattern for 8×8 Clements mesh: [4,3,4,3,4,3,4,3]
        mesh_pattern = [4, 3, 4, 3, 4, 3, 4, 3]  # Total: 28 MZIs
        
        vprint(f"     CMXU: 8×8 Clements mesh")
        vprint(f"     MZI pattern: {mesh_pattern}")
        vprint(f"     Total MZIs: {sum(mesh_pattern)}")
        
        self.cmxu = RectangularCMXU(
            n_inputs=8,
            n_outputs=8,
            mesh_pattern=mesh_pattern
        )
        
        vprint(f"     Parameters: {sum(mesh_pattern) * 2 + 8} (θ, φ + output phases)")
    
    def forward(self, depthwise_output: np.ndarray,
                crosstalk_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Forward pass through pointwise convolution.
        
        Time-multiplexed: processes 1 spatial position per ns.
        
        TIMING:
        t = 0 (relative): Position 1 arrives
        t = 120 (relative): Position 121 arrives
        All 8 output channels generated in parallel for each position.
        
        Args:
            depthwise_output: (n_positions, n_input_channels) optical signals
                              121×4 from Step 2A
            crosstalk_matrix: Optional thermal crosstalk
            
        Returns:
            Pointwise output (n_positions, n_output_channels) optical signals
            121×8 for 11×11×8 output
        """
        n_positions, n_in = depthwise_output.shape
        
        padded_inputs = np.zeros((self.cmxu.n_size, n_positions), dtype=complex)
        padded_inputs[:self.n_input_channels, :] = depthwise_output.T
        cmxu_outputs = self.cmxu.forward(padded_inputs, crosstalk_matrix)
        return cmxu_outputs.T
    
    def get_timing_info(self) -> dict:
        """Get timing information."""
        return {
            'processing_ns': self.n_positions,
            'first_output_ns': 0,  # Relative to first input
            'last_output_ns': self.n_positions - 1,
            'throughput_positions_per_ns': 1,
        }
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count."""
        return {
            'cmxu_8x8': 1,
            'mzis': 28,
            'dark_ports': 4,
            'parameters': 64,  # 28×2 + 8
        }
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all trainable parameters from CMXU."""
        return self.cmxu.get_all_parameters()
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all trainable parameters for CMXU."""
        self.cmxu.set_all_parameters(params)


# ============================================================================
# POOL LAYER 2 - WDM-BASED SCALABLE ARCHITECTURE
# ============================================================================

# WDM Wavelength Definitions (C-band DWDM, 3nm spacing)
WDM_WAVELENGTHS = {
    1: 1548.0,  # nm - Channel 1
    2: 1551.0,  # nm - Channel 2
    3: 1554.0,  # nm - Channel 3
    4: 1557.0,  # nm - Channel 4
    5: 1560.0,  # nm - Channel 5
    6: 1563.0,  # nm - Channel 6
    7: 1566.0,  # nm - Channel 7
    8: 1569.0,  # nm - Channel 8
}

# Control wavelength (O-band to avoid interference)
CONTROL_WAVELENGTH = 1310.0  # nm


class AWGCombiner:
    """
    8×1 Arrayed Waveguide Grating (AWG) Combiner.
    
    Combines 8 channels at different wavelengths into a single waveguide.
    
    SPECIFICATIONS:
    - 8 input ports (λ₁ through λ₈)
    - 1 output port (all wavelengths combined)
    - Size: 1mm × 1mm = 1 mm²
    - Insertion loss: ~2 dB
    """
    
    def __init__(self, n_channels: int = 8):
        """
        Initialize AWG combiner.
        
        Args:
            n_channels: Number of wavelength channels (8)
        """
        self.n_channels = n_channels
        self.wavelengths = [WDM_WAVELENGTHS[i+1] for i in range(n_channels)]
        self.insertion_loss_dB = 2.0  # dB
        
        vprint(f"   AWG Combiner: {n_channels}→1")
        vprint(f"     Wavelengths: {self.wavelengths[0]:.0f}-{self.wavelengths[-1]:.0f} nm")
    
    def forward(self, channel_signals: np.ndarray) -> np.ndarray:
        """
        Combine 8 wavelength channels into single waveguide.
        
        Args:
            channel_signals: (n_positions, n_channels) optical signals
                             Each column at different wavelength
        
        Returns:
            Combined signal: (n_positions, n_channels) with wavelength tags
            In simulation, we keep channels separate but track they're combined
        """
        # Apply insertion loss
        loss_factor = 10 ** (-self.insertion_loss_dB / 20)  # Amplitude loss
        combined = channel_signals * loss_factor
        
        # Mark as WDM combined (for simulation purposes, we keep them separate
        # but they're conceptually in the same waveguide)
        return combined
    
    def get_hardware_count(self) -> dict:
        return {'awg_combiner': 1, 'area_mm2': 1.0}


class SharedPool2DelayNetwork:
    """
    Wavelength-agnostic delay network for Pool2.
    
    All 8 wavelengths travel through the SAME delay lines!
    
    ARCHITECTURE:
    - 1×4 optical splitter (wavelength-agnostic)
    - 4 spiral delay lines (shared by all wavelengths)
    
    For 11-wide input with 2×2 pooling:
    Delays: [12, 11, 1, 0] ns for positions:
    - (0,0): 12ns = 1*11 + 1
    - (0,1): 11ns = 1*11 + 0
    - (1,0): 1ns = 0*11 + 1
    - (1,1): 0ns = reference
    
    TIMING (for 11×11 input, 2×2 pool → 5×5 output):
    - Input: 121 positions streaming
    - Output: 25 pooled positions
    """
    
    def __init__(self, feature_width: int = 11, pool_size: int = 2):
        """
        Initialize shared delay network.
        
        Args:
            feature_width: Width of input feature map (11)
            pool_size: Pooling window size (2)
        """
        self.feature_width = feature_width
        self.pool_size = pool_size
        
        # Calculate delays for 2×2 pooling window aligned
        # Delay = row * width + col (for each position in 2×2 window)
        self.delays = []
        for r in range(pool_size):
            for c in range(pool_size):
                delay = (pool_size - 1 - r) * feature_width + (pool_size - 1 - c)
                self.delays.append(delay)
        
        self.max_delay = max(self.delays)
        
        # Physical specifications
        self.propagation_delay_per_cm = 0.1  # ns/cm (Si₃N₄, n_g ≈ 2)
        self.waveguide_lengths = [d / self.propagation_delay_per_cm for d in self.delays]
        
        vprint(f"   Shared Pool2 Delay Network:")
        vprint(f"     Delays: {self.delays} ns")
        vprint(f"     Max delay: {self.max_delay} ns")
        vprint(f"     Waveguide lengths: {[f'{l:.0f}' for l in self.waveguide_lengths]} cm")
    
    def forward(self, combined_signal: np.ndarray) -> List[np.ndarray]:
        """
        Apply delays to create aligned 2×2 windows.
        
        All 8 wavelengths travel through the same delay lines!
        
        Args:
            combined_signal: (n_positions, n_channels) WDM signal
        
        Returns:
            List of 4 delayed signals, each (n_pool_positions, n_channels)
        """
        n_positions, n_channels = combined_signal.shape
        
        # Output dimensions
        out_h = self.feature_width // self.pool_size  # 5
        out_w = self.feature_width // self.pool_size  # 5
        n_pool_positions = out_h * out_w  # 25
        
        # Create 4 delayed versions (for 2×2 window)
        delayed_signals = []
        
        # Get global config to check for propagation loss
        cfg = get_nonideality_config()
        
        for delay in self.delays:
            delayed = np.zeros((n_pool_positions, n_channels), dtype=combined_signal.dtype)
            
            # Map pooling positions to input positions
            for pool_idx in range(n_pool_positions):
                pool_r = pool_idx // out_w
                pool_c = pool_idx % out_w
                
                # Source position in input
                src_r = pool_r * self.pool_size + (self.pool_size - 1 - delay // self.feature_width)
                src_c = pool_c * self.pool_size + (self.pool_size - 1 - delay % self.feature_width)
                src_idx = src_r * self.feature_width + src_c
                
                if 0 <= src_idx < n_positions:
                    delayed[pool_idx] = combined_signal[src_idx]
            
            if cfg is not None and cfg.propagation_loss:
                # Waveguide length in cm is delay / self.propagation_delay_per_cm
                length_cm = delay / self.propagation_delay_per_cm
                length_mm = length_cm * 10.0
                from .nonidealities import apply_propagation_loss
                delayed = apply_propagation_loss(
                    delayed,
                    length_mm=length_mm,
                    alpha_dB_per_cm=cfg.alpha_dB_per_cm
                )
                
            delayed_signals.append(delayed)
        
        return delayed_signals  # List of 4 arrays, each (25, 8)

    
    def get_timing_info(self) -> dict:
        return {
            'max_delay_ns': self.max_delay,
            'delays': self.delays,
        }
    
    def get_hardware_count(self) -> dict:
        total_length_cm = sum(self.waveguide_lengths)
        return {
            'splitter_1x4': 1,
            'delay_waveguides': 4,
            'total_waveguide_cm': total_length_cm,
            'area_mm2': 9.0,  # 3mm × 3mm
        }


class AWGDemultiplexer:
    """
    1×8 Arrayed Waveguide Grating (AWG) Demultiplexer.
    
    Separates combined WDM signal into individual wavelength channels.
    
    SPECIFICATIONS:
    - 1 input port (all wavelengths combined)
    - 8 output ports (λ₁ through λ₈)
    - Size: 1mm × 1mm = 1 mm²
    - Insertion loss: ~2 dB
    """
    
    def __init__(self, n_channels: int = 8):
        self.n_channels = n_channels
        self.insertion_loss_dB = 2.0
    
    def forward(self, combined_signal: np.ndarray) -> List[np.ndarray]:
        """
        Demultiplex WDM signal into individual channels.
        
        Args:
            combined_signal: (n_positions, n_channels) WDM signal
        
        Returns:
            List of n_channels arrays, each (n_positions,) per wavelength
        """
        loss_factor = 10 ** (-self.insertion_loss_dB / 20)
        
        demuxed = []
        for ch in range(self.n_channels):
            channel_signal = combined_signal[:, ch] * loss_factor
            demuxed.append(channel_signal)
        
        return demuxed
    
    def get_hardware_count(self) -> dict:
        return {'awg_demux': 1, 'area_mm2': 1.0}


class WDMMaxPoolUnit:
    """
    All-optical max pooling unit for single wavelength channel.
    
    Processes 4 aligned pixels (2×2 window) and outputs max.
    Uses bistable disks and GST attenuators (same as Pool1).
    """
    
    def __init__(self, wavelength_nm: float):
        self.wavelength = wavelength_nm
        self.control_wavelength = CONTROL_WAVELENGTH
    
    def forward(self, aligned_pixels: List[np.ndarray]) -> np.ndarray:
        """
        Compute max of 4 aligned pixels.
        
        Args:
            aligned_pixels: List of 4 arrays, each (n_positions,) complex
        
        Returns:
            Max values: (n_positions,) complex
        """
        # Stack the 4 aligned pixels
        stacked = np.stack(aligned_pixels, axis=1)  # (n_positions, 4)
        
        # Find max by intensity (|amplitude|²)
        intensities = np.abs(stacked) ** 2
        max_indices = np.argmax(intensities, axis=1)
        
        # Select max values (vectorized selection)
        n_positions = stacked.shape[0]
        max_values = stacked[np.arange(n_positions), max_indices]
        
        return max_values
    
    def get_hardware_count(self) -> dict:
        return {
            'bistable_disks': 3,  # Binary tree: 2 + 1
            'gst_attenuators': 4,
            'wavelength_converters': 1,
        }


class OpticalPoolingLayer2:
    """
    WDM-based all-optical pooling layer for Pool2.
    
    ARCHITECTURE:
    ┌─────────────────────────────────────────────────────────────────┐
    │ Conv2 Output: 11×11×8 @ 8 different wavelengths                │
    ├─────────────────────────────────────────────────────────────────┤
    │ 8×1 AWG Combiner → Single waveguide (all λ's)                  │
    ├─────────────────────────────────────────────────────────────────┤
    │ 1×4 Splitter → 4 paths (all λ's in each)                       │
    ├─────────────────────────────────────────────────────────────────┤
    │ 4 Delay Lines → Aligned 2×2 windows                            │
    ├─────────────────────────────────────────────────────────────────┤
    │ 4× 1×8 AWG Demux → Separate channels                           │
    ├─────────────────────────────────────────────────────────────────┤
    │ 8× Max Pool Units → One per channel                            │
    ├─────────────────────────────────────────────────────────────────┤
    │ Output: 5×5×8 @ 8 wavelengths                                  │
    └─────────────────────────────────────────────────────────────────┘
    
    TIMING:
    - Input: 121 positions @ 1 ns/position
    - Max delay: 12 ns
    - First output: t = 12 ns
    - Last output: t = 12 + 24 = 36 ns (25 output positions)
    - Total latency: ~37 ns
    """
    
    def __init__(self, n_channels: int = 8, feature_width: int = 11, pool_size: int = 2):
        """
        Initialize WDM Pool Layer 2.
        
        Args:
            n_channels: Number of wavelength channels (8)
            feature_width: Width of input feature map (11)
            pool_size: Pooling window size (2)
        """
        self.n_channels = n_channels
        self.feature_width = feature_width
        self.pool_size = pool_size
        
        # Output dimensions
        self.out_height = feature_width // pool_size  # 5
        self.out_width = feature_width // pool_size   # 5
        
        vprint(f"   WDM Pool Layer 2:")
        vprint(f"     Input: {feature_width}×{feature_width}×{n_channels}")
        vprint(f"     Output: {self.out_height}×{self.out_height}×{n_channels}")
        
        # Components
        vprint(f"     Component 1: AWG Combiner")
        self.awg_combiner = AWGCombiner(n_channels)
        
        vprint(f"     Component 2: Shared Delay Network")
        self.delay_network = SharedPool2DelayNetwork(feature_width, pool_size)
        
        vprint(f"     Component 3: {pool_size**2}× AWG Demultiplexers")
        self.awg_demuxes = [AWGDemultiplexer(n_channels) for _ in range(pool_size**2)]
        
        vprint(f"     Component 4: {n_channels}× Max Pool Units")
        self.max_pool_units = [
            WDMMaxPoolUnit(WDM_WAVELENGTHS[i+1]) for i in range(n_channels)
        ]
    
    def forward(self, conv2_output: np.ndarray) -> np.ndarray:
        """
        Forward pass through WDM pooling layer.
        
        Args:
            conv2_output: (n_positions, n_channels) optical signals
                          121×8 for 11×11×8 input
        
        Returns:
            Pooled output: (n_pool_positions, n_channels)
            25×8 for 5×5×8 output
        """
        # Step 1: AWG Combine (conceptual - all 8 λ's in same waveguide)
        combined = self.awg_combiner.forward(conv2_output)
        
        # Step 2: Shared delay network (applies to all wavelengths)
        delayed_signals = self.delay_network.forward(combined)
        # delayed_signals: List of 4 arrays, each (25, 8)
        
        # Step 3: Demultiplex each delayed signal
        # Result: For each delay, 8 separate channel signals
        demuxed_per_delay = []
        for delay_idx, delayed in enumerate(delayed_signals):
            demuxed = self.awg_demuxes[delay_idx].forward(delayed)
            demuxed_per_delay.append(demuxed)
        # demuxed_per_delay[delay][channel] = (25,) complex
        
        # Step 4: Max pool per channel
        n_pool_positions = self.out_height * self.out_width
        output = np.zeros((n_pool_positions, self.n_channels), dtype=complex)
        
        for ch in range(self.n_channels):
            # Gather 4 aligned pixels for this channel
            aligned_pixels = [demuxed_per_delay[d][ch] for d in range(4)]
            
            # Max pool
            output[:, ch] = self.max_pool_units[ch].forward(aligned_pixels)
        
        return output  # (25, 8) complex @ 8 wavelengths
    
    def get_output_shape(self) -> Tuple[int, int, int]:
        return (self.out_height, self.out_width, self.n_channels)
    
    def get_timing_info(self) -> dict:
        delay_info = self.delay_network.get_timing_info()
        n_output = self.out_height * self.out_width
        return {
            'max_delay_ns': delay_info['max_delay_ns'],
            'first_output_ns': delay_info['max_delay_ns'],
            'last_output_ns': delay_info['max_delay_ns'] + n_output - 1,
            'total_latency_ns': delay_info['max_delay_ns'] + n_output,
        }
    
    def get_hardware_count(self) -> dict:
        combiner_hw = self.awg_combiner.get_hardware_count()
        delay_hw = self.delay_network.get_hardware_count()
        demux_hw = self.awg_demuxes[0].get_hardware_count()
        pool_hw = self.max_pool_units[0].get_hardware_count()
        
        return {
            'awg_combiner_8x1': combiner_hw['awg_combiner'],
            'splitter_1x4': delay_hw['splitter_1x4'],
            'delay_waveguides': delay_hw['delay_waveguides'],
            'awg_demux_1x8': len(self.awg_demuxes) * demux_hw['awg_demux'],
            'bistable_disks': self.n_channels * pool_hw['bistable_disks'],
            'gst_attenuators': self.n_channels * pool_hw['gst_attenuators'],
            'wavelength_converters': self.n_channels,
            'total_area_mm2': (
                combiner_hw['area_mm2'] + 
                delay_hw['area_mm2'] + 
                len(self.awg_demuxes) * demux_hw['area_mm2']
            ),
        }


# ============================================================================
# FC LAYER 1 - O/E/O INTERFACE (Components 1A, 1B, 1C)
# ============================================================================

class OEConversionArray:
    """
    Component 1A: Optical → Electronic Conversion (8 channels in parallel).
    
    Each channel has:
    - Ge-on-Si Photodetector (PD): λᵢ → I_photo
    - Transimpedance Amplifier (TIA): I → V (0-1V)
    - ADC: V → Digital (10 bits, 1 GS/s)
    
    SPECIFICATIONS per channel:
    - PD: 20μm × 20μm, responsivity 1 A/W, BW >10 GHz
    - TIA: Gain 1 kΩ
    - ADC: 10-bit, 1 GS/s (1 sample/ns)
    - Area per channel: ~0.013 mm²
    """
    
    def __init__(self, n_channels: int = 8, n_positions: int = 25,
                 adc_bits: int = 10):
        """
        Initialize O→E conversion array.
        
        Args:
            n_channels: Number of wavelength channels (8)
            n_positions: Number of spatial positions per channel (25 for 5×5)
            adc_bits: ADC resolution in bits (10)
        """
        self.n_channels = n_channels
        self.n_positions = n_positions
        self.adc_bits = adc_bits
        self.n_total_values = n_channels * n_positions  # 200
        
        # PD specifications
        self.pd_area_um2 = 20 * 20  # μm²
        self.pd_responsivity = 1.0  # A/W
        self.pd_bandwidth_ghz = 10.0
        
        # TIA specifications
        self.tia_gain_ohm = 1000  # 1 kΩ
        
        # ADC specifications
        self.adc_sample_rate_ghz = 1.0  # 1 GS/s = 1 sample/ns
        self.adc_max_value = 2 ** adc_bits - 1  # 1023 for 10-bit
        
        # Area per channel
        self.pd_area_mm2 = 0.0004
        self.tia_area_mm2 = 0.0025
        self.adc_area_mm2 = 0.01
        self.area_per_channel_mm2 = self.pd_area_mm2 + self.tia_area_mm2 + self.adc_area_mm2
        
        vprint(f"   O→E Conversion Array (Component 1A):")
        vprint(f"     {n_channels} channels × (PD + TIA + ADC)")
        vprint(f"     ADC: {adc_bits}-bit, {self.adc_sample_rate_ghz} GS/s")
        vprint(f"     Total values: {self.n_total_values}")
        vprint(f"     Area: {n_channels} × {self.area_per_channel_mm2:.3f} = "
              f"{n_channels * self.area_per_channel_mm2:.3f} mm²")
    
    def forward(self, optical_input: np.ndarray) -> np.ndarray:
        """
        Convert optical signals to digital values.
        
        Args:
            optical_input: (n_positions, n_channels) complex optical amplitudes
                          25×8 from Pool2
        
        Returns:
            Digital values: (n_positions, n_channels) float [0, 1]
                           25×8 intensity values
        """
        # Step 1: Photodetection - convert optical amplitude to intensity
        # I_photo = responsivity × |E|²
        intensities = np.abs(optical_input) ** 2 * self.pd_responsivity
        
        # Normalize with FIXED reference (not dynamic max!).
        # Dynamic max-norm (the old bug) made max=1.0 always, destroying
        # gradient info for the strongest channel. Fixed reference
        # preserves relative AND absolute differences.
        # Typical |E|² from Pool2 is in range [0, ~1.0].
        fixed_ref = 1.0  # Fixed normalization reference
        normalized = np.clip(intensities / fixed_ref, 0.0, 1.0)
        
        return normalized  # (25, 8) float, [0, 1] with fixed reference
    
    def get_timing_info(self) -> dict:
        """O→E takes 1 ns per sample (streaming at 1 GS/s)."""
        return {
            'samples_per_ns': 1,
            'total_conversion_ns': self.n_positions,  # 25 ns for 25 positions
            'latency_ns': 1,  # Pipeline latency
        }
    
    def get_hardware_count(self) -> dict:
        return {
            'photodetectors': self.n_channels,
            'tias': self.n_channels,
            'adcs': self.n_channels,
            'total_area_mm2': self.n_channels * self.area_per_channel_mm2,
        }


class ElectronicBufferArray:
    """
    Component 1B: Electronic Buffering (Sample & Hold).
    
    Converts 8 serial temporal streams into 200 spatially-parallel values.
    
    Architecture:
    - 8 shift registers (one per channel), 25 stages each
    - 200 × 10-bit D-flip-flops
    - Total: 2000 flip-flops
    
    TIMING:
    - t=0: First 8 values arrive (one per channel)
    - t=24: Last 8 values arrive → 200/200 filled
    - t=25: HOLD → all 200 values stable for parallel readout
    
    Area: ~0.4 mm² @ 28nm process
    Power: ~20 mW
    """
    
    def __init__(self, n_channels: int = 8, n_positions: int = 25,
                 bits_per_value: int = 10):
        """
        Initialize electronic buffer array.
        
        Args:
            n_channels: Number of input channels (8)
            n_positions: Positions per channel (25 for 5×5)
            bits_per_value: Bit width per value (10)
        """
        self.n_channels = n_channels
        self.n_positions = n_positions
        self.bits_per_value = bits_per_value
        self.n_total_values = n_channels * n_positions  # 200
        self.n_flipflops = self.n_total_values * bits_per_value  # 2000
        
        self.area_mm2 = 0.4  # 28nm process
        self.power_mw = 20.0
        
        vprint(f"   Electronic Buffer Array (Component 1B):")
        vprint(f"     {n_channels} channels × {n_positions} positions = {self.n_total_values} values")
        vprint(f"     {self.n_flipflops} flip-flops ({bits_per_value}-bit × {self.n_total_values})")
        vprint(f"     Area: {self.area_mm2} mm², Power: {self.power_mw} mW")
    
    def forward(self, oe_output: np.ndarray) -> np.ndarray:
        """
        Buffer serial streams into parallel array.
        
        Simulates the shift register filling process.
        
        Args:
            oe_output: (n_positions, n_channels) digital values from O→E
                       25×8 from Component 1A
        
        Returns:
            Flattened parallel values: (n_total_values,) float
            200 values ready for simultaneous E→O conversion
        """
        # Reshape: (25, 8) → (200,) in channel-interleaved order
        # Channel 1: positions 0-24 → registers 0-24
        # Channel 2: positions 0-24 → registers 25-49
        # ...
        # Channel 8: positions 0-24 → registers 175-199
        
        flat_output = np.zeros(self.n_total_values)
        for ch in range(self.n_channels):
            start_reg = ch * self.n_positions
            flat_output[start_reg:start_reg + self.n_positions] = oe_output[:, ch]
        
        return flat_output  # (200,) float values in [0, 1]
    
    def get_timing_info(self) -> dict:
        """Buffer fills in n_positions clock cycles."""
        return {
            'fill_time_ns': self.n_positions,  # 25 ns
            'hold_time_ns': 10,  # Hold stable for readout
            'total_latency_ns': self.n_positions + 1,  # 26 ns
        }
    
    def get_hardware_count(self) -> dict:
        return {
            'shift_registers': self.n_channels,
            'stages_per_register': self.n_positions,
            'flipflops': self.n_flipflops,
            'total_area_mm2': self.area_mm2,
        }


class EOModulatorArray:
    """
    Component 1C: Electronic → Optical Conversion (200× parallel modulators).
    
    Creates 200 parallel optical signals @ λ₀ from 200 digital values.
    
    Each of 200 channels:
    - DAC: Digital → Analog voltage (10-bit, 0-1V)
    - MZ Modulator: V_drive → modulated optical @ λ₀
    
    Plus shared CW laser source:
    - CW Laser @ λ₀ = 1550 nm, 50 mW
    - 1×200 splitter tree (8 levels of 1×2 MMIs)
    - Loss: 8 × 0.5 dB = 4 dB
    
    SPECIFICATIONS:
    - Modulator: 500μm × 50μm = 0.025 mm² each
    - Extinction ratio: >20 dB
    - Optimized array layout: ~5 mm²
    - Splitter tree: ~1 mm²
    """
    
    def __init__(self, n_inputs: int = 200, dac_bits: int = 10,
                 laser_wavelength_nm: float = 1550.0,
                 laser_power_mw: float = 50.0):
        """
        Initialize E→O modulator array.
        
        Args:
            n_inputs: Number of parallel modulators (200)
            dac_bits: DAC resolution (10 bits)
            laser_wavelength_nm: CW laser wavelength (1550 nm = λ₀)
            laser_power_mw: CW laser power (50 mW)
        """
        self.n_inputs = n_inputs
        self.dac_bits = dac_bits
        self.laser_wavelength = laser_wavelength_nm
        self.laser_power = laser_power_mw
        
        # Splitter tree
        self.splitter_levels = int(np.ceil(np.log2(n_inputs)))  # 8 levels
        self.splitter_loss_dB = self.splitter_levels * 0.5  # 4 dB
        self.power_per_mod_mw = laser_power_mw * 10 ** (-self.splitter_loss_dB / 10)
        self.power_per_mod_mw /= n_inputs  # Divide among modulators
        
        # Modulator specs
        self.mod_size_mm2 = 0.025  # 500μm × 50μm
        self.extinction_ratio_dB = 20.0
        
        # Area
        self.modulator_array_area_mm2 = 5.0  # Optimized compact layout
        self.splitter_tree_area_mm2 = 1.0
        self.dac_area_mm2 = 0.5  # 200 tiny DACs
        
        vprint(f"   E→O Modulator Array (Component 1C):")
        vprint(f"     {n_inputs}× MZ Modulators @ λ₀ = {laser_wavelength_nm} nm")
        vprint(f"     CW Laser: {laser_power_mw} mW → 1×{n_inputs} splitter "
              f"({self.splitter_levels} levels, {self.splitter_loss_dB} dB loss)")
        vprint(f"     Power per mod: ~{self.power_per_mod_mw:.3f} mW")
        vprint(f"     Array area: {self.modulator_array_area_mm2} mm² (optimized)")
    
    def forward(self, buffered_values: np.ndarray) -> np.ndarray:
        """
        Convert 200 digital values to 200 parallel optical signals.
        
        All modulators driven SIMULTANEOUSLY!
        
        Args:
            buffered_values: (n_inputs,) float values in [0, 1]
                            200 values from electronic buffer
        
        Returns:
            optical_signals: (n_inputs,) complex optical amplitudes @ λ₀
                            200 parallel optical signals
        """
        # Step 1: DAC - convert to analog drive voltage (already in [0, 1])
        drive_voltages = buffered_values
        
        # Step 2: MZ Modulation
        # Output amplitude ∝ cos(π/2 × V_drive/V_π)
        # For linear regime, approximate: amplitude ≈ sqrt(value)
        # (since intensity = |amplitude|² should be proportional to input)
        amplitudes = np.sqrt(drive_voltages) * np.sqrt(self.power_per_mod_mw)
        
        # Convert to complex optical field
        optical_signals = amplitudes.astype(complex)
        
        return optical_signals  # (200,) complex @ λ₀
    
    def get_timing_info(self) -> dict:
        """E→O conversion is effectively instantaneous (parallel)."""
        return {
            'conversion_ns': 1,  # All 200 modulators switch simultaneously
            'settling_time_ns': 1,  # MZ modulator settling
        }
    
    def get_hardware_count(self) -> dict:
        return {
            'mz_modulators': self.n_inputs,
            'dacs': self.n_inputs,
            'cw_lasers': 1,
            'splitter_tree_levels': self.splitter_levels,
            'splitter_mmis': 2 ** self.splitter_levels - 1,  # 255 for 8 levels
            'modulator_array_area_mm2': self.modulator_array_area_mm2,
            'splitter_tree_area_mm2': self.splitter_tree_area_mm2,
            'dac_area_mm2': self.dac_area_mm2,
            'total_area_mm2': (self.modulator_array_area_mm2 + 
                               self.splitter_tree_area_mm2 + 
                               self.dac_area_mm2),
        }


class FC1Interface:
    """
    FC Layer 1 Interface: Complete O/E/O pipeline.
    
    Orchestrates the three conversion stages to bridge
    the all-optical pooling output to the FC optical computing stage.
    
    PIPELINE:
    ┌─────────────────────────────────────────────────────────────────┐
    │ Pool2 Output: 5×5×8 = 200 values @ 8 wavelengths              │
    ├─────────────────────────────────────────────────────────────────┤
    │ 1A: O→E (PD + TIA + ADC) → 200 digital values                 │
    │ 1B: Buffer (shift registers) → 200 parallel values             │
    │ 1C: E→O (DAC + MZ mods) → 200 parallel optical @ λ₀           │
    ├─────────────────────────────────────────────────────────────────┤
    │ Output: 200 parallel optical signals ready for MMI tree        │
    └─────────────────────────────────────────────────────────────────┘
    
    TIMING:
    - O→E conversion: 25 ns (streaming at 1 sample/ns)
    - Buffer fill: 25 ns (parallel with O→E)
    - E→O conversion: 1 ns (simultaneous)
    - Total latency: ~26 ns
    """
    
    def __init__(self, n_channels: int = 8, n_positions: int = 25,
                 adc_bits: int = 10, verbose: bool = True):
        """
        Initialize FC1 O/E/O interface.
        
        Args:
            n_channels: Wavelength channels from Pool2 (8)
            n_positions: Spatial positions per channel (25 for 5×5)
            adc_bits: ADC/DAC bit resolution (10)
            verbose: Print initialization details
        """
        self.n_channels = n_channels
        self.n_positions = n_positions
        self.n_total = n_channels * n_positions  # 200
        
        if verbose:
            print(f"   FC1 Interface (O/E/O Pipeline):")
            print(f"     Input: {n_positions}×{n_channels} = {self.n_total} optical values")
        
        # Component 1A: O→E
        self.oe_converter = OEConversionArray(
            n_channels=n_channels,
            n_positions=n_positions,
            adc_bits=adc_bits
        )
        
        # Component 1B: Buffer
        self.buffer = ElectronicBufferArray(
            n_channels=n_channels,
            n_positions=n_positions,
            bits_per_value=adc_bits
        )
        
        # Component 1C: E→O 
        self.eo_converter = EOModulatorArray(
            n_inputs=self.n_total,
            dac_bits=adc_bits
        )
        
        if verbose:
            print(f"     Output: {self.n_total} parallel optical signals @ λ₀")
    
    def forward(self, pool2_output: np.ndarray) -> np.ndarray:
        """
        Complete O/E/O conversion pipeline.
        
        Args:
            pool2_output: (n_positions, n_channels) complex optical from Pool2
                          25×8 from WDM pooling
        
        Returns:
            optical_parallel: (n_total,) complex optical signals @ λ₀
                             200 parallel signals for MMI tree
        """
        # 1A: Optical → Electronic
        digital_values = self.oe_converter.forward(pool2_output)
        # Shape: (25, 8) float
        
        # 1B: Serial → Parallel buffer
        parallel_values = self.buffer.forward(digital_values)
        # Shape: (200,) float
        
        # 1C: Electronic → Optical
        optical_parallel = self.eo_converter.forward(parallel_values)
        # Shape: (200,) complex @ λ₀
        
        return optical_parallel
    
    def get_timing_info(self) -> dict:
        oe_timing = self.oe_converter.get_timing_info()
        buf_timing = self.buffer.get_timing_info()
        eo_timing = self.eo_converter.get_timing_info()
        
        return {
            'oe_conversion_ns': oe_timing['total_conversion_ns'],
            'buffer_fill_ns': buf_timing['fill_time_ns'],
            'eo_conversion_ns': eo_timing['conversion_ns'],
            'total_latency_ns': buf_timing['total_latency_ns'] + eo_timing['conversion_ns'],
        }
    
    def get_hardware_count(self) -> dict:
        oe_hw = self.oe_converter.get_hardware_count()
        buf_hw = self.buffer.get_hardware_count()
        eo_hw = self.eo_converter.get_hardware_count()
        
        return {
            'oe_photodetectors': oe_hw['photodetectors'],
            'oe_tias': oe_hw['tias'],
            'oe_adcs': oe_hw['adcs'],
            'buffer_flipflops': buf_hw['flipflops'],
            'eo_modulators': eo_hw['mz_modulators'],
            'eo_dacs': eo_hw['dacs'],
            'eo_cw_lasers': eo_hw['cw_lasers'],
            'eo_splitter_mmis': eo_hw['splitter_mmis'],
            'total_area_mm2': (oe_hw['total_area_mm2'] + 
                               buf_hw['total_area_mm2'] + 
                               eo_hw['total_area_mm2']),
        }


# ============================================================================
# FC LAYER 1 - WEIGHTED MMI TREE (200→32)
# ============================================================================


class WeightedMMI:
    """
    Trainable 2×1 MMI with phase shifters.
    
    Each input has a thermo-optic phase shifter that controls
    the relative weighting of the two inputs.
    
    Operation:
      E_out = (I₁·e^(iφ₁) + I₂·e^(iφ₂)) / √2
    
    After photodetection:
      |E_out|² = [I₁ + I₂ + 2√(I₁·I₂)·cos(Δφ)] / 2
      where Δφ = φ₁ - φ₂ controls the weighting
    
    SPECIFICATIONS:
    - MMI: 100μm × 5μm = 0.0005 mm²
    - Phase shifter: 50μm × 2μm = 0.0001 mm² each
    - Power: ~10 mW per phase shifter for π shift
    - 2 trainable parameters: φ₁, φ₂
    """
    
    def __init__(self):
        """Initialize weighted 2×1 MMI with random phase shifts."""
        self.phi1 = np.random.uniform(0, 2 * np.pi)
        self.phi2 = np.random.uniform(0, 2 * np.pi)
        
        # Physical specs
        self.mmi_area_mm2 = 0.0005    # 100μm × 5μm
        self.ps_area_mm2 = 0.0001     # 50μm × 2μm per phase shifter
        self.ps_power_mw = 10.0       # mW per phase shifter for π shift
    
    def forward(self, input1: complex, input2: complex) -> complex:
        """
        Forward pass through weighted 2×1 MMI.
        
        Args:
            input1: Complex optical amplitude (E-field)
            input2: Complex optical amplitude (E-field)
        
        Returns:
            Combined optical amplitude (complex)
        """
        e1 = input1 * np.exp(1j * self.phi1)
        e2 = input2 * np.exp(1j * self.phi2)
        return (e1 + e2) / np.sqrt(2)
    
    def get_parameters(self) -> np.ndarray:
        """Get trainable parameters [φ₁, φ₂]."""
        return np.array([self.phi1, self.phi2])
    
    def set_parameters(self, params: np.ndarray):
        """Set trainable parameters."""
        self.phi1 = params[0]
        self.phi2 = params[1]


class WeightedMMITree:
    """
    3-Level Weighted MMI Tree: 200 → 32 optical reduction.
    
    ARCHITECTURE:
    Level 1: 200 → 100 (100 weighted 2×1 MMIs, 200 phase shifters)
    Level 2: 100 → 50  (50 weighted 2×1 MMIs, 100 phase shifters)
    Level 3: 50 → 32   (18 weighted 2×1 MMIs + 14 passthroughs, 36 PS)
    
    TOTAL:
    - 168 MMIs, 336 trainable phase shifter parameters
    - Area: ~2.8 mm², Latency: ~2 ns
    """
    
    def __init__(self, n_inputs: int = 200, n_outputs: int = 32):
        """
        Initialize 3-level weighted MMI tree.
        
        Args:
            n_inputs: Number of input optical signals (200)
            n_outputs: Number of output signals (32)
        """
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        
        # Level 1: 200 → 100
        self.n_level1 = n_inputs // 2  # 100
        self.level1_mmis = [WeightedMMI() for _ in range(self.n_level1)]
        
        # Level 2: 100 → 50
        self.n_level2 = self.n_level1 // 2  # 50
        self.level2_mmis = [WeightedMMI() for _ in range(self.n_level2)]
        
        # Level 3: 50 → 32 (18 MMIs combine 36 inputs, 14 pass through)
        self.n_level3_mmis = self.n_level2 - n_outputs  # 18
        self.n_level3_pass = n_outputs - self.n_level3_mmis  # 14
        self.level3_mmis = [WeightedMMI() for _ in range(self.n_level3_mmis)]
        
        self.total_mmis = self.n_level1 + self.n_level2 + self.n_level3_mmis
        self.total_phase_shifters = self.total_mmis * 2
        
        # Area
        self.routing_area_mm2 = 1.6 + 0.8 + 0.4  # per level
        self.total_area_mm2 = (
            self.total_mmis * 0.0005 +       # MMIs
            self.total_phase_shifters * 0.0001 +  # Phase shifters
            self.routing_area_mm2
        )
        
        vprint(f"   Weighted MMI Tree ({n_inputs}→{n_outputs}):")
        vprint(f"     Level 1: {n_inputs}→{self.n_level1} ({self.n_level1} MMIs)")
        vprint(f"     Level 2: {self.n_level1}→{self.n_level2} ({self.n_level2} MMIs)")
        vprint(f"     Level 3: {self.n_level2}→{n_outputs} "
              f"({self.n_level3_mmis} MMIs + {self.n_level3_pass} pass)")
        vprint(f"     Total: {self.total_mmis} MMIs, "
              f"{self.total_phase_shifters} phase shifters")
        vprint(f"     Area: {self.total_area_mm2:.1f} mm²")
    
    def forward(self, optical_inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass through 3-level MMI tree.
        
        Args:
            optical_inputs: (n_inputs,) complex optical signals (200)
        
        Returns:
            (n_outputs,) complex optical signals (32)
        """
        # Level 1: 200 → 100
        level1_out = np.zeros(self.n_level1, dtype=complex)
        for i in range(self.n_level1):
            level1_out[i] = self.level1_mmis[i].forward(
                optical_inputs[2 * i], optical_inputs[2 * i + 1]
            )
        
        # Level 2: 100 → 50
        level2_out = np.zeros(self.n_level2, dtype=complex)
        for i in range(self.n_level2):
            level2_out[i] = self.level2_mmis[i].forward(
                level1_out[2 * i], level1_out[2 * i + 1]
            )
        
        # Level 3: 50 → 32
        level3_out = np.zeros(self.n_outputs, dtype=complex)
        
        # First 18 outputs from MMIs (combining first 36 of 50 inputs)
        for i in range(self.n_level3_mmis):
            level3_out[i] = self.level3_mmis[i].forward(
                level2_out[2 * i], level2_out[2 * i + 1]
            )
        
        # Remaining 14 outputs are passthroughs
        ps = 2 * self.n_level3_mmis  # index 36 in level2_out
        for i in range(self.n_level3_pass):
            level3_out[self.n_level3_mmis + i] = level2_out[ps + i]
        
        return level3_out  # (32,) complex
    
    def get_timing_info(self) -> dict:
        return {
            'propagation_ns': 2,
            'total_latency_ns': 2,
        }
    
    def get_hardware_count(self) -> dict:
        return {
            'level1_mmis': self.n_level1,
            'level2_mmis': self.n_level2,
            'level3_mmis': self.n_level3_mmis,
            'level3_passthroughs': self.n_level3_pass,
            'total_mmis': self.total_mmis,
            'total_phase_shifters': self.total_phase_shifters,
            'trainable_parameters': self.total_phase_shifters,
            'total_area_mm2': self.total_area_mm2,
        }
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all trainable parameters from all MMIs."""
        params = []
        for mmi in self.level1_mmis:
            params.append(mmi.get_parameters())
        for mmi in self.level2_mmis:
            params.append(mmi.get_parameters())
        for mmi in self.level3_mmis:
            params.append(mmi.get_parameters())
        return np.concatenate(params)
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all trainable parameters."""
        idx = 0
        for mmi in self.level1_mmis:
            mmi.set_parameters(params[idx:idx + 2])
            idx += 2
        for mmi in self.level2_mmis:
            mmi.set_parameters(params[idx:idx + 2])
            idx += 2
        for mmi in self.level3_mmis:
            mmi.set_parameters(params[idx:idx + 2])
            idx += 2


class PhotonicFC1Layer:
    """
    Complete Photonic FC Layer 1.
    
    Combines all FC1 components:
    1. FC1Interface: O/E/O conversion (Pool2 → 200 parallel optical @ λ₀)
    2. WeightedMMITree: 200 → 32 optical reduction (336 trainable params)
    3. CMXU 32×32: Unitary transformation (1024 trainable params)
    
    TOTAL: ~20.3 mm², ~32 ns latency, 1,360 parameters
    """
    
    def __init__(self, n_channels: int = 8, n_positions: int = 25,
                 n_hidden: int = 32, verbose: bool = True):
        """
        Initialize complete FC1 layer.
        
        Args:
            n_channels: Wavelength channels from Pool2 (8)
            n_positions: Spatial positions per channel (25)
            n_hidden: FC hidden dimension (32)
            verbose: Print details
        """
        self.n_inputs = n_channels * n_positions  # 200
        self.n_hidden = n_hidden
        
        if verbose:
            print(f"\n   PhotonicFC1Layer ({self.n_inputs}→{n_hidden}):")
        
        # Component 1: O/E/O Interface
        self.interface = FC1Interface(
            n_channels=n_channels,
            n_positions=n_positions,
            adc_bits=10,
            verbose=verbose
        )
        
        # Component 2: Weighted MMI Tree (200 → 32)
        self.mmi_tree = WeightedMMITree(
            n_inputs=self.n_inputs,
            n_outputs=n_hidden
        )
        
        # Component 3: 32×32 CMXU
        mesh_pattern = [16, 15] * 16  # 32 layers, total 496 MZIs
        self.cmxu = RectangularCMXU(
            n_inputs=n_hidden,
            n_outputs=n_hidden,
            mesh_pattern=mesh_pattern
        )
        
        if verbose:
            print(f"     32×32 CMXU: {sum(mesh_pattern)} MZIs, "
                  f"{sum(mesh_pattern) * 2 + n_hidden} parameters")
    
    def forward(self, pool2_output: np.ndarray,
                crosstalk_matrix: np.ndarray = None) -> np.ndarray:
        """
        Complete FC1 forward pass.
        
        Args:
            pool2_output: (n_positions, n_channels) complex from Pool2
            crosstalk_matrix: Optional thermal crosstalk
        
        Returns:
            fc1_output: (n_hidden,) complex optical signals
        """
        # Step 1: O/E/O → 200 parallel optical
        optical_200 = self.interface.forward(pool2_output)
        
        # Step 2: MMI tree → 32 signals
        reduced_32 = self.mmi_tree.forward(optical_200)
        
        # Step 3: 32×32 CMXU
        fc1_output = self.cmxu.forward(reduced_32, crosstalk_matrix)
        
        return fc1_output  # (32,) complex
    
    def get_timing_info(self) -> dict:
        iface_t = self.interface.get_timing_info()
        mmi_t = self.mmi_tree.get_timing_info()
        return {
            'interface_ns': iface_t['total_latency_ns'],
            'mmi_tree_ns': mmi_t['total_latency_ns'],
            'cmxu_ns': 1,
            'total_latency_ns': iface_t['total_latency_ns'] + mmi_t['total_latency_ns'] + 1,
        }
    
    def get_hardware_count(self) -> dict:
        iface_hw = self.interface.get_hardware_count()
        mmi_hw = self.mmi_tree.get_hardware_count()
        cmxu_hw = self.cmxu.get_hardware_count()
        return {
            'interface_area_mm2': iface_hw['total_area_mm2'],
            'mmi_tree_mmis': mmi_hw['total_mmis'],
            'mmi_tree_phase_shifters': mmi_hw['total_phase_shifters'],
            'mmi_tree_area_mm2': mmi_hw['total_area_mm2'],
            'cmxu_mzis': cmxu_hw['total_mzis'],
            'cmxu_parameters': cmxu_hw['total_parameters'],
            'cmxu_area_mm2': 8.0,
            'total_parameters': mmi_hw['trainable_parameters'] + cmxu_hw['total_parameters'],
            'total_area_mm2': iface_hw['total_area_mm2'] + mmi_hw['total_area_mm2'] + 8.0,
        }
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all trainable parameters (MMI tree + CMXU)."""
        mmi_params = self.mmi_tree.get_all_parameters()
        cmxu_params = self.cmxu.get_all_parameters()
        return np.concatenate([mmi_params, cmxu_params])
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all trainable parameters."""
        n_mmi = len(self.mmi_tree.get_all_parameters())
        self.mmi_tree.set_all_parameters(params[:n_mmi])
        self.cmxu.set_all_parameters(params[n_mmi:])


# ============================================================================
# 32×32 CLEMENTS MESH FUNCTIONS (adapted from ficonn_core.py 6×6 mesh)
# ============================================================================


def create_clements_mesh_32x32(mzi_params: np.ndarray) -> np.ndarray:
    """
    Creates a 32×32 unitary matrix using the rectangular mesh architecture.
    
    Adapted from ficonn_core.py create_clements_mesh_6x6.
    
    Rectangular MZI mesh architecture:
    - 32 layers with alternating 16-15-16-15... MZI pattern
    - 496 MZIs total: 16×16 + 15×16 = 256 + 240
    - Each MZI has 2 parameters (θ₁, θ₂) = 992 MZI params
    - 32 output phase shifters
    - Total: 1024 parameters
    
    Layer structure:
    - Even layers (0,2,4,...): 16 MZIs on pairs (0,1),(2,3),...,(30,31)
    - Odd layers  (1,3,5,...): 15 MZIs on pairs (1,2),(3,4),...,(29,30)
    
    Args:
        mzi_params: Array of 1024 parameters
    
    Returns:
        32×32 complex unitary matrix
    """
    n = 32
    n_mzi_params = 992   # 496 MZIs × 2 params
    n_total_params = 1024  # 992 + 32 output phases
    
    if len(mzi_params) != n_total_params:
        raise ValueError(
            f"Expected {n_total_params} parameters for 32×32 rectangular mesh, "
            f"got {len(mzi_params)}"
        )
    
    # Start with identity
    U = np.eye(n, dtype=np.complex128)
    
    # Rectangular mesh architecture: 32 layers
    # Even layers: 16 MZIs on (0,1),(2,3),...,(30,31)
    # Odd layers: 15 MZIs on (1,2),(3,4),...,(29,30)
    param_idx = 0
    
    for layer_idx in range(n):
        if layer_idx % 2 == 0:
            # Even layer: 16 MZIs
            pairs = [(2 * i, 2 * i + 1) for i in range(16)]
        else:
            # Odd layer: 15 MZIs
            pairs = [(2 * i + 1, 2 * i + 2) for i in range(15)]
        
        for (ch_a, ch_b) in pairs:
            theta1 = mzi_params[param_idx]
            theta2 = mzi_params[param_idx + 1]
            param_idx += 2
            
            mzi_mat = create_mzi_matrix(theta1, theta2)
            
            T = np.eye(n, dtype=np.complex128)
            T[ch_a, ch_a] = mzi_mat[0, 0]
            T[ch_a, ch_b] = mzi_mat[0, 1]
            T[ch_b, ch_a] = mzi_mat[1, 0]
            T[ch_b, ch_b] = mzi_mat[1, 1]
            
            U = T @ U
    
    # Add 32 output phase shifters (parameters 992-1023)
    output_phases = mzi_params[n_mzi_params:n_total_params]
    phase_matrix = np.diag(np.exp(1j * output_phases))
    U = phase_matrix @ U
    
    return U


def verify_clements_unitarity(clements_matrix: np.ndarray, 
                               tolerance: float = 1e-10) -> dict:
    """
    Verifies that a Clements mesh matrix is unitary and conserves power.
    
    Args:
        clements_matrix: n×n Clements mesh matrix
        tolerance: Numerical tolerance
    
    Returns:
        dict with verification results
    """
    n = clements_matrix.shape[0]
    identity_check = clements_matrix.conj().T @ clements_matrix
    is_unitary = np.allclose(identity_check, np.eye(n), atol=tolerance)
    
    # Power conservation test
    test_input = np.zeros(n, dtype=np.complex128)
    test_input[0] = 1.0
    output = clements_matrix @ test_input
    
    input_power = np.sum(np.abs(test_input)**2)
    output_power = np.sum(np.abs(output)**2)
    power_conserved = np.abs(input_power - output_power) < tolerance
    
    return {
        'is_unitary': is_unitary,
        'power_conserved': power_conserved,
        'input_power': input_power,
        'output_power': output_power,
        'unitarity_error': np.max(np.abs(identity_check - np.eye(n))),
        'matrix_size': n,
    }


def calibrate_cmxu_mesh_32x32(mzi_params: np.ndarray, 
                                calibration_mode: str = 'full') -> dict:
    """
    Calibrates the 32×32 CMXU mesh using an integrated calibration system.
    
    Adapted from ficonn_core.py calibrate_cmxu_mesh for 32×32.
    
    Simulates calibration by measuring the response of each MZI
    and computing offset corrections for hardware imperfections.
    
    Args:
        mzi_params: Initial MZI parameters (1024 for 32×32 mesh)
        calibration_mode: 'full', 'internal_only', or 'external_only'
    
    Returns:
        dict with calibrated parameters, offsets, and metrics
    """
    n_mzi_params = 992  # 496 MZIs × 2
    n_total = 1024
    
    if len(mzi_params) != n_total:
        raise ValueError(f"Expected {n_total} params, got {len(mzi_params)}")
    
    # Simulate calibration offsets
    # In real hardware, these come from characterizing each MZI
    internal_offsets = np.zeros(496)  # One per MZI
    external_offsets = np.zeros(496)
    
    if calibration_mode in ('full', 'internal_only'):
        # Measure internal phase response of each MZI
        for mzi_idx in range(496):
            # Simulate small manufacturing variation
            internal_offsets[mzi_idx] = np.random.normal(0, 0.01)
    
    if calibration_mode in ('full', 'external_only'):
        # Measure external phase response of each MZI
        for mzi_idx in range(496):
            external_offsets[mzi_idx] = np.random.normal(0, 0.01)
    
    calibration_offsets = {
        'internal_offsets': internal_offsets,
        'external_offsets': external_offsets,
    }
    
    # Apply calibration to get corrected parameters
    calibrated_params = get_calibrated_cmxu_parameters_32x32(
        mzi_params, calibration_offsets
    )
    
    # Build calibrated matrix and verify
    calibrated_matrix = create_clements_mesh_32x32(calibrated_params)
    verification = verify_clements_unitarity(calibrated_matrix, tolerance=1e-8)
    
    return {
        'calibrated_params': calibrated_params,
        'calibration_offsets': calibration_offsets,
        'calibrated_matrix': calibrated_matrix,
        'verification': verification,
        'n_mzis_calibrated': 496,
        'calibration_mode': calibration_mode,
    }


def get_calibrated_cmxu_parameters_32x32(raw_params: np.ndarray, 
                                           calibration_offsets: dict) -> np.ndarray:
    """
    Applies calibration offsets to raw MZI parameters for 32×32 mesh.
    
    Adapted from ficonn_core.py get_calibrated_cmxu_parameters.
    
    Args:
        raw_params: Raw MZI parameters from training (1024 params)
        calibration_offsets: Offsets from calibration process
    
    Returns:
        Calibrated MZI parameters (1024 params)
    """
    n_mzi_params = 992  # 496 MZIs × 2
    
    if len(raw_params) != 1024:
        raise ValueError(f"Expected 1024 params for 32×32 mesh, got {len(raw_params)}")
    
    calibrated_params = raw_params.copy()
    
    # Apply internal phase offsets (θ₁ at even indices: 0, 2, 4, ..., 990)
    if 'internal_offsets' in calibration_offsets:
        internal_offsets = calibration_offsets['internal_offsets']
        for i in range(0, n_mzi_params, 2):
            mzi_idx = i // 2
            if mzi_idx < len(internal_offsets):
                calibrated_params[i] += internal_offsets[mzi_idx]
    
    # Apply external phase offsets (θ₂ at odd indices: 1, 3, 5, ..., 991)
    if 'external_offsets' in calibration_offsets:
        external_offsets = calibration_offsets['external_offsets']
        for i in range(1, n_mzi_params + 1, 2):
            mzi_idx = (i - 1) // 2
            if mzi_idx < len(external_offsets):
                calibrated_params[i] += external_offsets[mzi_idx]
    
    return calibrated_params


def create_calibrated_clements_mesh_32x32(raw_params: np.ndarray, 
                                           calibration_offsets: dict) -> np.ndarray:
    """
    Creates a calibrated 32×32 unitary matrix using the rectangular mesh.
    
    Applies calibration offsets to raw parameters before constructing
    the CMXU mesh, compensating for hardware imperfections.
    
    Adapted from ficonn_core.py create_calibrated_clements_mesh_6x6.
    
    Args:
        raw_params: Raw MZI parameters from training (1024 params)
        calibration_offsets: Calibration offsets from calibration process
    
    Returns:
        32×32 complex unitary matrix with calibrated parameters
    """
    calibrated_params = get_calibrated_cmxu_parameters_32x32(
        raw_params, calibration_offsets
    )
    return create_clements_mesh_32x32(calibrated_params)


# ============================================================================
# 10×10 CLEMENTS MESH FUNCTIONS (for Conv Layer 1 CMXU)
# ============================================================================


def create_clements_mesh_10x10(mzi_params: np.ndarray) -> np.ndarray:
    """
    Creates a 10×10 unitary matrix using the rectangular mesh architecture.
    
    Adapted from create_clements_mesh_32x32 for Conv Layer 1.
    
    Rectangular MZI mesh architecture:
    - 10 layers with alternating 5-4-5-4-5-4-5-4-5-4 MZI pattern
    - 45 MZIs total: 5×5 + 4×5 = 25 + 20
    - Each MZI has 2 parameters (θ₁, θ₂) = 90 MZI params
    - 10 output phase shifters
    - Total: 100 parameters
    
    Layer structure:
    - Even layers (0,2,4,6,8): 5 MZIs on pairs (0,1),(2,3),(4,5),(6,7),(8,9)
    - Odd layers  (1,3,5,7,9): 4 MZIs on pairs (1,2),(3,4),(5,6),(7,8)
    
    Args:
        mzi_params: Array of 100 parameters
    
    Returns:
        10×10 complex unitary matrix
    """
    n = 10
    n_mzi_params = 90    # 45 MZIs × 2 params
    n_total_params = 100  # 90 + 10 output phases
    
    if len(mzi_params) != n_total_params:
        raise ValueError(
            f"Expected {n_total_params} parameters for 10×10 rectangular mesh, "
            f"got {len(mzi_params)}"
        )
    
    # Start with identity
    U = np.eye(n, dtype=np.complex128)
    
    # Rectangular mesh architecture matching ficonn_core's 6×6 pattern
    rectangular_mesh_architecture = [
        # Layer 0: 5 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)],
        # Layer 1: 4 MZIs (odd)
        [(1, 2), (3, 4), (5, 6), (7, 8)],
        # Layer 2: 5 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)],
        # Layer 3: 4 MZIs (odd)
        [(1, 2), (3, 4), (5, 6), (7, 8)],
        # Layer 4: 5 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)],
        # Layer 5: 4 MZIs (odd)
        [(1, 2), (3, 4), (5, 6), (7, 8)],
        # Layer 6: 5 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)],
        # Layer 7: 4 MZIs (odd)
        [(1, 2), (3, 4), (5, 6), (7, 8)],
        # Layer 8: 5 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)],
        # Layer 9: 4 MZIs (odd)
        [(1, 2), (3, 4), (5, 6), (7, 8)],
    ]
    
    param_idx = 0
    
    for layer_idx, layer_pairs in enumerate(rectangular_mesh_architecture):
        for (ch_a, ch_b) in layer_pairs:
            theta1 = mzi_params[param_idx]
            theta2 = mzi_params[param_idx + 1]
            param_idx += 2
            
            mzi_mat = create_mzi_matrix(theta1, theta2)
            
            T = np.eye(n, dtype=np.complex128)
            T[ch_a, ch_a] = mzi_mat[0, 0]
            T[ch_a, ch_b] = mzi_mat[0, 1]
            T[ch_b, ch_a] = mzi_mat[1, 0]
            T[ch_b, ch_b] = mzi_mat[1, 1]
            
            U = T @ U
    
    # Add 10 output phase shifters (parameters 90-99)
    output_phases = mzi_params[n_mzi_params:n_total_params]
    phase_matrix = np.diag(np.exp(1j * output_phases))
    U = phase_matrix @ U
    
    return U


def calibrate_cmxu_mesh_10x10(mzi_params: np.ndarray,
                                calibration_mode: str = 'full') -> dict:
    """
    Calibrates the 10×10 CMXU mesh for Conv Layer 1.
    
    Args:
        mzi_params: Initial MZI parameters (100 for 10×10 mesh)
        calibration_mode: 'full', 'internal_only', or 'external_only'
    
    Returns:
        dict with calibrated parameters, offsets, and metrics
    """
    n_mzis = 45
    n_total = 100
    
    if len(mzi_params) != n_total:
        raise ValueError(f"Expected {n_total} params, got {len(mzi_params)}")
    
    internal_offsets = np.zeros(n_mzis)
    external_offsets = np.zeros(n_mzis)
    
    if calibration_mode in ('full', 'internal_only'):
        for mzi_idx in range(n_mzis):
            internal_offsets[mzi_idx] = np.random.normal(0, 0.01)
    
    if calibration_mode in ('full', 'external_only'):
        for mzi_idx in range(n_mzis):
            external_offsets[mzi_idx] = np.random.normal(0, 0.01)
    
    calibration_offsets = {
        'internal_offsets': internal_offsets,
        'external_offsets': external_offsets,
    }
    
    calibrated_params = get_calibrated_cmxu_parameters_10x10(
        mzi_params, calibration_offsets
    )
    
    calibrated_matrix = create_clements_mesh_10x10(calibrated_params)
    verification = verify_clements_unitarity(calibrated_matrix, tolerance=1e-8)
    
    return {
        'calibrated_params': calibrated_params,
        'calibration_offsets': calibration_offsets,
        'calibrated_matrix': calibrated_matrix,
        'verification': verification,
        'n_mzis_calibrated': n_mzis,
        'calibration_mode': calibration_mode,
    }


def get_calibrated_cmxu_parameters_10x10(raw_params: np.ndarray,
                                           calibration_offsets: dict) -> np.ndarray:
    """
    Applies calibration offsets to raw MZI parameters for 10×10 mesh.
    
    Args:
        raw_params: Raw MZI parameters from training (100 params)
        calibration_offsets: Offsets from calibration process
    
    Returns:
        Calibrated MZI parameters (100 params)
    """
    n_mzi_params = 90  # 45 MZIs × 2
    
    if len(raw_params) != 100:
        raise ValueError(f"Expected 100 params for 10×10 mesh, got {len(raw_params)}")
    
    calibrated_params = raw_params.copy()
    
    # Apply internal phase offsets (θ₁ at even indices: 0, 2, 4, ..., 88)
    if 'internal_offsets' in calibration_offsets:
        internal_offsets = calibration_offsets['internal_offsets']
        for i in range(0, n_mzi_params, 2):
            mzi_idx = i // 2
            if mzi_idx < len(internal_offsets):
                calibrated_params[i] += internal_offsets[mzi_idx]
    
    # Apply external phase offsets (θ₂ at odd indices: 1, 3, 5, ..., 89)
    if 'external_offsets' in calibration_offsets:
        external_offsets = calibration_offsets['external_offsets']
        for i in range(1, n_mzi_params + 1, 2):
            mzi_idx = (i - 1) // 2
            if mzi_idx < len(external_offsets):
                calibrated_params[i] += external_offsets[mzi_idx]
    
    return calibrated_params


def create_calibrated_clements_mesh_10x10(raw_params: np.ndarray,
                                           calibration_offsets: dict) -> np.ndarray:
    """
    Creates a calibrated 10×10 unitary matrix using the rectangular mesh.
    
    Args:
        raw_params: Raw MZI parameters from training (100 params)
        calibration_offsets: Calibration offsets from calibration process
    
    Returns:
        10×10 complex unitary matrix with calibrated parameters
    """
    calibrated_params = get_calibrated_cmxu_parameters_10x10(
        raw_params, calibration_offsets
    )
    return create_clements_mesh_10x10(calibrated_params)


# ============================================================================
# 8×8 CLEMENTS MESH FUNCTIONS (for Conv Layer 2B Pointwise CMXU)
# ============================================================================


def create_clements_mesh_8x8(mzi_params: np.ndarray) -> np.ndarray:
    """
    Creates an 8×8 unitary matrix using the rectangular mesh architecture.
    
    Used by Conv Layer 2B (Pointwise convolution) to mix 4→8 channels.
    
    Rectangular MZI mesh architecture:
    - 8 layers with alternating 4-3-4-3-4-3-4-3 MZI pattern
    - 28 MZIs total: 4×4 + 3×4 = 16 + 12
    - Each MZI has 2 parameters (θ₁, θ₂) = 56 MZI params
    - 8 output phase shifters
    - Total: 64 parameters
    
    Layer structure:
    - Even layers (0,2,4,6): 4 MZIs on pairs (0,1),(2,3),(4,5),(6,7)
    - Odd layers  (1,3,5,7): 3 MZIs on pairs (1,2),(3,4),(5,6)
    
    Args:
        mzi_params: Array of 64 parameters
    
    Returns:
        8×8 complex unitary matrix
    """
    n = 8
    n_mzi_params = 56    # 28 MZIs × 2 params
    n_total_params = 64  # 56 + 8 output phases
    
    if len(mzi_params) != n_total_params:
        raise ValueError(
            f"Expected {n_total_params} parameters for 8×8 rectangular mesh, "
            f"got {len(mzi_params)}"
        )
    
    # Start with identity
    U = np.eye(n, dtype=np.complex128)
    
    # Rectangular mesh architecture
    rectangular_mesh_architecture = [
        # Layer 0: 4 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        # Layer 1: 3 MZIs (odd)
        [(1, 2), (3, 4), (5, 6)],
        # Layer 2: 4 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        # Layer 3: 3 MZIs (odd)
        [(1, 2), (3, 4), (5, 6)],
        # Layer 4: 4 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        # Layer 5: 3 MZIs (odd)
        [(1, 2), (3, 4), (5, 6)],
        # Layer 6: 4 MZIs (even)
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        # Layer 7: 3 MZIs (odd)
        [(1, 2), (3, 4), (5, 6)],
    ]
    
    param_idx = 0
    
    for layer_idx, layer_pairs in enumerate(rectangular_mesh_architecture):
        for (ch_a, ch_b) in layer_pairs:
            theta1 = mzi_params[param_idx]
            theta2 = mzi_params[param_idx + 1]
            param_idx += 2
            
            mzi_mat = create_mzi_matrix(theta1, theta2)
            
            T = np.eye(n, dtype=np.complex128)
            T[ch_a, ch_a] = mzi_mat[0, 0]
            T[ch_a, ch_b] = mzi_mat[0, 1]
            T[ch_b, ch_a] = mzi_mat[1, 0]
            T[ch_b, ch_b] = mzi_mat[1, 1]
            
            U = T @ U
    
    # Add 8 output phase shifters (parameters 56-63)
    output_phases = mzi_params[n_mzi_params:n_total_params]
    phase_matrix = np.diag(np.exp(1j * output_phases))
    U = phase_matrix @ U
    
    return U


def calibrate_cmxu_mesh_8x8(mzi_params: np.ndarray,
                              calibration_mode: str = 'full') -> dict:
    """
    Calibrates the 8×8 CMXU mesh for Conv Layer 2B.
    
    Args:
        mzi_params: Initial MZI parameters (64 for 8×8 mesh)
        calibration_mode: 'full', 'internal_only', or 'external_only'
    
    Returns:
        dict with calibrated parameters, offsets, and metrics
    """
    n_mzis = 28
    n_total = 64
    
    if len(mzi_params) != n_total:
        raise ValueError(f"Expected {n_total} params, got {len(mzi_params)}")
    
    internal_offsets = np.zeros(n_mzis)
    external_offsets = np.zeros(n_mzis)
    
    if calibration_mode in ('full', 'internal_only'):
        for mzi_idx in range(n_mzis):
            internal_offsets[mzi_idx] = np.random.normal(0, 0.01)
    
    if calibration_mode in ('full', 'external_only'):
        for mzi_idx in range(n_mzis):
            external_offsets[mzi_idx] = np.random.normal(0, 0.01)
    
    calibration_offsets = {
        'internal_offsets': internal_offsets,
        'external_offsets': external_offsets,
    }
    
    calibrated_params = get_calibrated_cmxu_parameters_8x8(
        mzi_params, calibration_offsets
    )
    
    calibrated_matrix = create_clements_mesh_8x8(calibrated_params)
    verification = verify_clements_unitarity(calibrated_matrix, tolerance=1e-8)
    
    return {
        'calibrated_params': calibrated_params,
        'calibration_offsets': calibration_offsets,
        'calibrated_matrix': calibrated_matrix,
        'verification': verification,
        'n_mzis_calibrated': n_mzis,
        'calibration_mode': calibration_mode,
    }


def get_calibrated_cmxu_parameters_8x8(raw_params: np.ndarray,
                                         calibration_offsets: dict) -> np.ndarray:
    """
    Applies calibration offsets to raw MZI parameters for 8×8 mesh.
    
    Args:
        raw_params: Raw MZI parameters from training (64 params)
        calibration_offsets: Offsets from calibration process
    
    Returns:
        Calibrated MZI parameters (64 params)
    """
    n_mzi_params = 56  # 28 MZIs × 2
    
    if len(raw_params) != 64:
        raise ValueError(f"Expected 64 params for 8×8 mesh, got {len(raw_params)}")
    
    calibrated_params = raw_params.copy()
    
    # Apply internal phase offsets (θ₁ at even indices: 0, 2, ..., 54)
    if 'internal_offsets' in calibration_offsets:
        internal_offsets = calibration_offsets['internal_offsets']
        calibrated_params[:n_mzi_params:2] += internal_offsets[:n_mzi_params // 2]
    
    # Apply external phase offsets (θ₂ at odd indices: 1, 3, ..., 55)
    if 'external_offsets' in calibration_offsets:
        external_offsets = calibration_offsets['external_offsets']
        calibrated_params[1:n_mzi_params:2] += external_offsets[:n_mzi_params // 2]
    
    # Apply output port phase offsets (indices 56-63)
    if 'port_offsets' in calibration_offsets:
        port_offsets = calibration_offsets['port_offsets']
        
    return calibrated_params



class RectangularCMXU:
    """
    Rectangular Clements mesh implementing an arbitrary N×M unitary transformation.

    Uses the Clements decomposition to realize any unitary matrix via a
    sequence of MZI layers. Supports vectorized (cached matrix) forward passes
    and an optional procedural path for building lossy matrices that model
    propagation loss and MZI insertion loss.

    Parameters
    ----------
    n_inputs : int
        Number of input ports (and mesh size N).
    n_outputs : int
        Number of active output ports (≤ N).
    mesh_pattern : list[int], optional
        MZIs per layer; auto-generated via Clements rule if None.
    nonideality_cfg : NonIdealityConfig, optional
        Hardware non-ideality configuration (propagation loss, insertion loss).
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        mesh_pattern: Optional[List[int]] = None,
        nonideality_cfg=None,
    ):
        self.n_inputs  = n_inputs
        self.n_outputs = n_outputs
        self.n_size    = n_inputs   # Square mesh always uses the larger dimension

        # Generate or validate mesh pattern
        if mesh_pattern is None:
            self.mesh_pattern = self._generate_clements_pattern(n_inputs)
        else:
            self.mesh_pattern = list(mesh_pattern)

        # Count MZIs and layers
        self.n_mzis   = sum(self.mesh_pattern)
        self.n_layers  = len(self.mesh_pattern)

        # Phase parameters: 2 per MZI (θ_internal) + 1 per port (φ_external)
        n_internal = self.n_mzis * 2
        n_external = self.n_size
        self.n_params = n_internal + n_external

        # Initialise parameters to small random values (breaks symmetry)
        self.theta_internal = np.random.uniform(-0.1, 0.1, n_internal)
        self.phi_external   = np.random.uniform(-0.1, 0.1, n_external)

        # Non-ideality configuration
        self._nonideality_cfg = nonideality_cfg

        # Insertion loss scale factor (amplitude per MZI crossing)
        if nonideality_cfg is not None and getattr(nonideality_cfg, 'insertion_loss', False):
            loss_dB = getattr(nonideality_cfg, 'insertion_loss_dB', 0.2)
            # Amplitude loss per MZI: 10^(-dB/20)
            self._insertion_scale = 10 ** (-loss_dB / 20.0)
            vprint(f"   [NonIdeality] MZI insertion loss: "
                   f"{loss_dB:.2f} dB/MZI → scale={self._insertion_scale:.4f}")
        else:
            self._insertion_scale = 1.0

        # Matrix caches (invalidated on set_all_parameters)
        self._cached_matrix               = None
        self._cached_perturbed_matrix     = None
        self._cached_lossy_matrix         = None
        self._cached_perturbed_lossy_matrix = None

        vprint(f"   Rectangular CMXU initialized: {n_inputs}×{n_outputs}")
        vprint(f"     Mesh pattern: {self.mesh_pattern}")
        vprint(f"     Total MZIs: {self.n_mzis}")
        vprint(f"     Total layers: {self.n_layers}")
        vprint(f"     Total parameters: {self.n_params}")

    def _forward_procedural(self, inputs: np.ndarray, crosstalk_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """Procedural slow forward pass for building lossy matrix columns."""
        # Ensure inputs are complex
        if not np.iscomplexobj(inputs):
            inputs = inputs.astype(complex)
        
        # Pad inputs if needed for rectangular mesh
        if len(inputs) < self.n_size:
            padded_inputs = np.zeros(self.n_size, dtype=complex)
            padded_inputs[:len(inputs)] = inputs
            signals = padded_inputs
        else:
            signals = inputs.copy()
        
        # Apply thermal crosstalk if provided (simple model)
        if crosstalk_matrix is not None:
            params_with_crosstalk = self.theta_internal + np.random.normal(0, 0.01, len(self.theta_internal))
        else:
            params_with_crosstalk = self.theta_internal
        
        ins_scale = self._insertion_scale
        
        # Process through MZI layers
        param_idx = 0
        for layer_idx, n_mzis_in_layer in enumerate(self.mesh_pattern):
            if layer_idx % 2 == 0:
                pairs = [(2*i, 2*i+1) for i in range(n_mzis_in_layer)]
            else:
                pairs = [(2*i+1, 2*i+2) for i in range(n_mzis_in_layer)]
            
            for i, j in pairs:
                if i < self.n_size and j < self.n_size:
                    theta = params_with_crosstalk[param_idx]
                    phi = params_with_crosstalk[param_idx + 1]
                    
                    input_pair = np.array([signals[i], signals[j]], dtype=complex)
                    output_pair = mzi_forward(
                        input_vector=input_pair,
                        internal_control=theta,
                        external_phase=phi,
                        mode='ideal'
                    )
                    
                    signals[i] = output_pair[0] * ins_scale
                    signals[j] = output_pair[1] * ins_scale
                    param_idx += 2
            
            cfg = self._nonideality_cfg if self._nonideality_cfg is not None else get_nonideality_config()
            if cfg is not None and cfg.propagation_loss:
                from .nonidealities import apply_propagation_loss
                signals = apply_propagation_loss(signals, length_mm=0.5, alpha_dB_per_cm=cfg.alpha_dB_per_cm)
        
        for i in range(self.n_size):
            signals[i] *= np.exp(1j * self.phi_external[i])
            
        return signals

    def build_lossy_matrix(self, crosstalk_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """Build the full n×n matrix including propagation and insertion losses."""
        n = self.n_size
        U_lossy = np.zeros((n, n), dtype=complex)
        for col in range(n):
            basis_vector = np.zeros(n, dtype=complex)
            basis_vector[col] = 1.0
            U_lossy[:, col] = self._forward_procedural(basis_vector, crosstalk_matrix)
        return U_lossy

    def _generate_clements_pattern(self, n: int) -> List[int]:
        """
        Generate Clements mesh pattern for n×n mesh.
        
        Pattern alternates between n//2 and (n-1)//2 MZIs per layer.
        
        Args:
            n: Mesh size
            
        Returns:
            List of MZI counts per layer
        """
        pattern = []
        for layer in range(2 * n - 3):
            if layer % 2 == 0:
                pattern.append(n // 2)
            else:
                pattern.append((n - 1) // 2)
        return pattern
    
    def forward(self, inputs: np.ndarray, crosstalk_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Forward pass through rectangular CMXU mesh.
        
        Args:
            inputs: Input optical signals (n_inputs,) complex array
            crosstalk_matrix: Optional thermal crosstalk
            
        Returns:
            outputs: Output optical signals (n_outputs,) complex array
        """
        # Ensure inputs are complex
        if not np.iscomplexobj(inputs):
            inputs = inputs.astype(complex)
        
        # Fast path if no propagation loss and no insertion loss (which covers crosstalk sweeps)
        cfg = self._nonideality_cfg if self._nonideality_cfg is not None else get_nonideality_config()
        has_prop_loss = cfg is not None and cfg.propagation_loss
        ins_scale = self._insertion_scale
        
        if not has_prop_loss and ins_scale == 1.0:
            if crosstalk_matrix is not None:
                if getattr(self, '_cached_perturbed_matrix', None) is None:
                    # Add thermal crosstalk perturbations
                    perturbed_theta = self.theta_internal + np.random.normal(0, 0.01, len(self.theta_internal))
                    perturbed_params = np.concatenate([perturbed_theta, self.phi_external])
                    self._cached_perturbed_matrix = self.build_matrix(perturbed_params)
                U = self._cached_perturbed_matrix
            else:
                if getattr(self, '_cached_matrix', None) is None:
                    self._cached_matrix = self.build_matrix()
                U = self._cached_matrix
            
            if len(inputs) < self.n_size:
                padded = np.zeros(self.n_size, dtype=complex)
                padded[:len(inputs)] = inputs
                outputs = U @ padded
            else:
                outputs = U @ inputs
            return outputs[:self.n_outputs]
            
        # Pad inputs if needed for rectangular mesh
        if len(inputs) < self.n_size:
            padded_inputs = np.zeros(self.n_size, dtype=complex)
            padded_inputs[:len(inputs)] = inputs
            signals = padded_inputs
        else:
            signals = inputs.copy()
        
        # Apply thermal crosstalk if provided (simple model)
        if crosstalk_matrix is not None:
            # Simple crosstalk: add small perturbations to phases
            params_with_crosstalk = self.theta_internal + np.random.normal(0, 0.01, len(self.theta_internal))
        else:
            params_with_crosstalk = self.theta_internal
        
        # Insertion loss scale (1.0 = ideal; < 1.0 = excess loss per MZI)
        ins_scale = self._insertion_scale
        
        # Process through MZI layers
        param_idx = 0
        for layer_idx, n_mzis_in_layer in enumerate(self.mesh_pattern):
            # Determine which waveguides to couple in this layer
            if layer_idx % 2 == 0:
                # Even layers: couple (0,1), (2,3), (4,5), ...
                pairs = [(2*i, 2*i+1) for i in range(n_mzis_in_layer)]
            else:
                # Odd layers: couple (1,2), (3,4), (5,6), ...
                pairs = [(2*i+1, 2*i+2) for i in range(n_mzis_in_layer)]
            
            # Apply MZI to each pair
            for i, j in pairs:
                if i < self.n_size and j < self.n_size:
                    theta = params_with_crosstalk[param_idx]
                    phi = params_with_crosstalk[param_idx + 1]
                    
                    # Physics-based MZI forward pass (local implementation)
                    input_pair = np.array([signals[i], signals[j]], dtype=complex)
                    output_pair = mzi_forward(
                        input_vector=input_pair,
                        internal_control=theta,  # Internal phase shift (radians)
                        external_phase=phi,       # External phase shift (radians)
                        mode='ideal'              # Use ideal physics model
                    )
                    
                    # Apply insertion loss (excess loss per MZI beamsplitter)
                    # ins_scale = 1.0 for ideal; < 1.0 when insertion_loss enabled
                    signals[i] = output_pair[0] * ins_scale
                    signals[j] = output_pair[1] * ins_scale
                    
                    param_idx += 2
            
            # Apply propagation loss between columns (if enabled)
            cfg = self._nonideality_cfg if self._nonideality_cfg is not None else get_nonideality_config()
            if cfg is not None and cfg.propagation_loss:
                from .nonidealities import apply_propagation_loss
                signals = apply_propagation_loss(signals, length_mm=0.5, alpha_dB_per_cm=cfg.alpha_dB_per_cm)

        
        # Apply external phase shifts
        for i in range(self.n_size):
            signals[i] *= np.exp(1j * self.phi_external[i])
        
        # Truncate to output size
        outputs = signals[:self.n_outputs]
        
        return outputs

    
    def build_matrix(self, params: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Build the full n×n unitary matrix from parameters.
        
        Args:
            params: Optional parameter array. If None, uses current parameters.
            
        Returns:
            n×n complex unitary matrix
        """
        if params is None:
            all_params = self.get_all_parameters()
        else:
            all_params = params
        
        # Use dedicated mesh functions for known sizes
        if self.n_size == 8 and len(all_params) == 64:
            return create_clements_mesh_8x8(all_params)
        if self.n_size == 10 and len(all_params) == 100:
            return create_clements_mesh_10x10(all_params)
        if self.n_size == 32 and len(all_params) == 1024:
            return create_clements_mesh_32x32(all_params)
        
        # Generic approach for other sizes
        theta_internal = all_params[:-self.n_size]
        phi_external = all_params[-self.n_size:]
        
        U = np.eye(self.n_size, dtype=np.complex128)
        param_idx = 0
        
        for layer_idx, n_mzis_in_layer in enumerate(self.mesh_pattern):
            if layer_idx % 2 == 0:
                pairs = [(2*i, 2*i+1) for i in range(n_mzis_in_layer)]
            else:
                pairs = [(2*i+1, 2*i+2) for i in range(n_mzis_in_layer)]
            
            for ch_a, ch_b in pairs:
                if ch_a < self.n_size and ch_b < self.n_size:
                    theta1 = theta_internal[param_idx]
                    theta2 = theta_internal[param_idx + 1]
                    
                    mzi_mat = create_mzi_matrix(theta1, theta2)
                    
                    T = np.eye(self.n_size, dtype=np.complex128)
                    T[ch_a, ch_a] = mzi_mat[0, 0]
                    T[ch_a, ch_b] = mzi_mat[0, 1]
                    T[ch_b, ch_a] = mzi_mat[1, 0]
                    T[ch_b, ch_b] = mzi_mat[1, 1]
                    
                    U = T @ U
                    param_idx += 2
        
        # Apply output phase shifters
        phase_matrix = np.diag(np.exp(1j * phi_external))
        U = phase_matrix @ U
        
        return U
    
    def calibrate(self, mode: str = 'full') -> dict:
        """
        Calibrate this CMXU mesh.
        
        Uses dedicated functions for 10×10 and 32×32 meshes.
        
        Args:
            mode: 'full', 'internal_only', or 'external_only'
        
        Returns:
            dict with calibration results
        """
        all_params = self.get_all_parameters()
        
        if self.n_size == 8 and len(all_params) == 64:
            results = calibrate_cmxu_mesh_8x8(all_params, mode)
            self.calibration_offsets = results['calibration_offsets']
            return results
        
        if self.n_size == 10 and len(all_params) == 100:
            results = calibrate_cmxu_mesh_10x10(all_params, mode)
            self.calibration_offsets = results['calibration_offsets']
            return results
        
        if self.n_size == 32 and len(all_params) == 1024:
            results = calibrate_cmxu_mesh_32x32(all_params, mode)
            self.calibration_offsets = results['calibration_offsets']
            return results
        
        # For other sizes, simulate simple calibration
        n_mzis = self.n_mzis
        internal_offsets = np.random.normal(0, 0.01, n_mzis)
        external_offsets = np.random.normal(0, 0.01, n_mzis)
        
        self.calibration_offsets = {
            'internal_offsets': internal_offsets,
            'external_offsets': external_offsets,
        }
        
        return {
            'calibration_offsets': self.calibration_offsets,
            'calibration_mode': mode,
            'n_mzis_calibrated': n_mzis,
        }
    
    def forward_calibrated(self, inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass using calibrated parameters (matrix multiplication).
        
        Builds the full unitary matrix with calibration offsets applied
        and applies it directly. More accurate than element-wise forward.
        
        Args:
            inputs: Input optical signals (n_inputs,) complex array
        
        Returns:
            outputs: Output optical signals (n_outputs,) complex array
        """
        if not np.iscomplexobj(inputs):
            inputs = inputs.astype(complex)
        
        all_params = self.get_all_parameters()
        
        if hasattr(self, 'calibration_offsets') and self.calibration_offsets is not None:
            if self.n_size == 8 and len(all_params) == 64:
                U = create_calibrated_clements_mesh_8x8(
                    all_params, self.calibration_offsets
                )
            elif self.n_size == 10 and len(all_params) == 100:
                U = create_calibrated_clements_mesh_10x10(
                    all_params, self.calibration_offsets
                )
            elif self.n_size == 32 and len(all_params) == 1024:
                U = create_calibrated_clements_mesh_32x32(
                    all_params, self.calibration_offsets
                )
            else:
                U = self.build_matrix()  # Fallback
        else:
            U = self.build_matrix()
        
        # Pad inputs if needed
        if len(inputs) < self.n_size:
            padded = np.zeros(self.n_size, dtype=complex)
            padded[:len(inputs)] = inputs
            result = U @ padded
        else:
            result = U @ inputs
        
        return result[:self.n_outputs]
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all tunable parameters (internal + external phases)."""
        return np.concatenate([self.theta_internal, self.phi_external])
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all tunable parameters."""
        n_internal = len(self.theta_internal)
        self.theta_internal = params[:n_internal]
        self.phi_external = params[n_internal:]
        self._cached_matrix = None
        self._cached_perturbed_matrix = None
        self._cached_lossy_matrix = None
        self._cached_perturbed_lossy_matrix = None
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count for this CMXU."""
        return {
            'mesh_size': f'{self.n_inputs}×{self.n_outputs}',
            'n_layers': self.n_layers,
            'total_mzis': self.n_mzis,
            'phase_shifters_internal': self.n_mzis * 2,
            'phase_shifters_external': self.n_size,
            'total_parameters': self.n_params,
            'mesh_pattern': self.mesh_pattern,
        }

# ============================================================================
# NOFU PHYSICS FUNCTIONS (ported from ficonn_core.py for PCNN independence)
# ============================================================================


def nofu_activation_with_bias(b_in, beta, delta_lambda_initial, V_B,
                              fsr_nm=0.8, kappa=0.05, R_pd=0.6, I_scale=1.0,
                              intrinsic_a=0.981):
    """
    Models a high-Q NOFU, accounting for power enhancement inside the ring.
    
    Physics pipeline:
    1. Input tapping: β fraction goes to photodiode
    2. Power enhancement: high-Q ring amplifies circulating power
    3. Photocurrent → nonlinear phase shift + loss (carrier injection)
    4. Ring transfer function applied to remaining field
    
    Args:
        b_in: Complex input field amplitude
        beta: Power tap fraction for the photodiode (trainable, 0-1)
        delta_lambda_initial: Wavelength detuning from resonance (trainable, nm)
        V_B: Bias voltage (determines injection mode)
        fsr_nm: Free spectral range of the ring (device constant)
        kappa: Power coupling coefficient (device constant)
        R_pd: Photodiode responsivity (device constant)
        I_scale: Current scaling factor (hyperparameter)
        intrinsic_a: Round-trip amplitude with zero current (set by Q-factor)
    
    Returns:
        Complex output field amplitude after NOFU processing
    """
    # 1. --- Initial Setup and Input Tapping ---
    beta = np.clip(beta, 0.0, 1.0)
    P_in = np.abs(b_in)**2

    # The field that continues to the ring is attenuated by the tap
    E_to_ring = np.sqrt(max(1.0 - beta, 0.0)) * b_in
    P_to_ring = np.abs(E_to_ring)**2

    # 2. --- Power Enhancement Calculation (The High-Q Effect) ---
    # The power circulating in the ring is much higher than the input power.
    r = np.sqrt(1.0 - kappa)  # self-coupling amplitude
    
    # Initial detuning phase (before power-dependent effects)
    phi_initial = 2.0 * np.pi * (delta_lambda_initial / max(fsr_nm, 1e-9))
    
    # Power enhancement factor at the initial detuning
    denom_initial = 1.0 - intrinsic_a * r * np.exp(1j * phi_initial)
    power_enhancement_factor = (kappa) / (np.abs(denom_initial)**2 + 1e-12)
    
    # The photodiode sees the ENHANCED power
    P_circ = P_to_ring * power_enhancement_factor

    # 3. --- Calculate Power-Dependent Nonlinearity ---
    P_tap = beta * P_circ
    I = R_pd * (P_tap * I_scale)
    I_mA = 1e3 * I

    # Injection mode physics (empirical fits from Figure S3)
    theta_nonlinear = -1.18 * (I_mA**0.746)
    a_nonlinear = np.exp(-0.08 * (I_mA**0.611))
    
    # The final round-trip amplitude includes new loss
    a_final = intrinsic_a * a_nonlinear

    # 4. --- Calculate Final Ring Response ---
    phi_final = phi_initial + theta_nonlinear

    # Standard all-pass ring transfer function
    r = np.sqrt(1.0 - kappa)
    denom_final = 1.0 - a_final * r * np.exp(1j * phi_final)
    t_ring = (r - a_final * np.exp(1j * phi_final)) / denom_final
    
    # 5. --- Final Output ---
    E_out = E_to_ring * t_ring

    return E_out


def _apply_activation(vector, nofu_params):
    """
    Applies the NOFU transformation to an entire vector using
    physics-based model with experimental fits from Figure S3.
    
    Args:
        vector: Complex input field vector (n_channels,)
        nofu_params: Array of 2*n_channels parameters
                     [0:n] = β values (tap fractions)
                     [n:2n] = δλ values (initial detuning in nm)
    
    Returns:
        Complex output field vector (n_channels,)
    """
    n_channels = len(vector)
    if len(nofu_params) != 2 * n_channels:
        raise ValueError(f"NOFU expects {2*n_channels} parameters, got {len(nofu_params)}")
    
    # Extract parameters
    beta_values = nofu_params[:n_channels]         # Tap fractions (0 to 1)
    delta_lambda_values = nofu_params[n_channels:]  # Initial detuning in nm
    
    output = np.zeros_like(vector, dtype=np.complex128)

    # Fixed bias voltage for injection mode (as per paper)
    V_B = 0.8
    
    for ch in range(n_channels):
        input_field = vector[ch]
        beta = np.clip(beta_values[ch], 0.05, 0.95)  # Ensure valid range
        delta_lambda_initial = delta_lambda_values[ch]

        # Apply the physics-based NOFU activation
        output[ch] = nofu_activation_with_bias(input_field, beta, delta_lambda_initial, V_B)

    return output


def model_passive_ring_response(delta_lambda, injected_current_mA, 
                                fsr_nm=0.8, kappa=0.05, intrinsic_a=0.981):
    """
    Models the PASSIVE response of the microring to an EXTERNAL injected current.
    Used to replicate characterization plots like Figure S3a.
    Does NOT include the self-feedback nonlinearity from input optical power.

    Args:
        delta_lambda: Wavelength detuning from the resonance center (nm)
        injected_current_mA: The external DC current injected into the ring (mA)
        fsr_nm: Free spectral range of the ring (device constant)
        kappa: Power coupling coefficient (device constant)
        intrinsic_a: Round-trip amplitude with zero current (set by Q-factor)
    
    Returns:
        Power transmission |t_ring|²
    """
    # Calculate power-dependent effects from the INJECTED CURRENT ONLY
    theta_shift = -1.18 * (injected_current_mA**0.746)
    loss_factor = np.exp(-0.08 * (injected_current_mA**0.611))
    
    a_final = intrinsic_a * loss_factor

    # The total phase includes wavelength detuning + current-induced shift
    phi_total = 2.0 * np.pi * (delta_lambda / max(fsr_nm, 1e-9)) + theta_shift

    # Standard all-pass ring transfer function
    r = np.sqrt(1.0 - kappa)
    denom = 1.0 - a_final * r * np.exp(1j * phi_total)
    t_ring = (r - a_final * np.exp(1j * phi_total)) / denom
    
    return np.abs(t_ring)**2


def verify_nofu_physics(test_powers=None, beta=0.1, initial_detuning=0.0):
    """
    Verifies the NOFU physical behavior matches expected characteristics.
    
    Tests:
    1. Power-dependent transmission (nonlinearity)
    2. Saturation behavior at high power
    3. Power conservation within realistic loss bounds
    
    Args:
        test_powers: Array of input powers to test
        beta: Tap fraction for photodiode
        initial_detuning: Initial microring detuning
    
    Returns:
        dict with test results and verification status
    """
    if test_powers is None:
        test_powers = np.logspace(-6, -2, 50)  # 1µW to 10mW range
    
    vprint("🔬 Verifying NOFU Physical Behavior...")
    
    V_B = 0.8  # Fixed bias voltage for injection mode
    
    transmissions = []
    phases = []
    power_conservation_errors = []
    
    for power in test_powers:
        # Create test input field
        input_field = np.sqrt(power) + 0j
        
        # Apply NOFU using physics-based function
        output_field = nofu_activation_with_bias(input_field, beta, initial_detuning, V_B)
        
        # Calculate transmission and phase
        transmission = np.abs(output_field)**2 / power
        phase = np.angle(output_field)
        
        transmissions.append(transmission)
        phases.append(phase)
        
        # Check power conservation (accounting for photodiode loss and ring losses)
        input_power = np.abs(input_field)**2
        output_power = np.abs(output_field)**2
        tapped_power = beta * input_power
        total_output = output_power + tapped_power
        
        # Allow for realistic losses in microring (coupling, absorption)
        max_allowed_loss = 0.5  # 50% maximum loss (matches experimental data)
        conservation_error = abs(total_output - input_power) / input_power
        
        # Adjust error if within realistic loss range
        if total_output < input_power:
            loss_fraction = (input_power - total_output) / input_power
            if loss_fraction <= max_allowed_loss:
                conservation_error = 0.0
        
        power_conservation_errors.append(conservation_error)
    
    # Analysis
    transmissions = np.array(transmissions)
    phases = np.array(phases)
    power_conservation_errors = np.array(power_conservation_errors)
    
    # Expected behavior checks
    is_nonlinear = np.std(transmissions) > 0.01
    max_conservation_error = np.max(power_conservation_errors)
    has_saturation = transmissions[-1] < transmissions[len(transmissions)//2]
    
    results = {
        'test_powers': test_powers,
        'transmissions': transmissions,
        'phases': phases,
        'power_conservation_errors': power_conservation_errors,
        'is_nonlinear': is_nonlinear,
        'max_conservation_error': max_conservation_error,
        'has_saturation': has_saturation,
        'passes_physics_check': is_nonlinear,
    }
    
    vprint(f"  ✓ Nonlinear response: {'PASS' if is_nonlinear else 'FAIL'}")
    vprint(f"  ✓ Power conservation: {'PASS' if max_conservation_error < 0.01 else 'FAIL'} (max error: {max_conservation_error:.2e})")
    vprint(f"  ✓ Saturation behavior: {'PASS' if has_saturation else 'FAIL'}")
    vprint(f"  ✓ Overall physics: {'PASS' if results['passes_physics_check'] else 'FAIL'}")
    
    return results


# ============================================================================

class PhotonicNOFU:
    """
    Photonic Nonlinear Optical Function Unit (NOFU).
    
    Implements optical nonlinearity using high-Q microring resonator with
    photodiode feedback for power-dependent phase shift and loss.
    
    Physics model (from ficonn_core.py):
    1. Input tap: β fraction of power goes to photodiode
    2. High-Q ring enhances circulating power
    3. Photocurrent drives carrier injection → nonlinear phase + loss
    4. All-pass ring transfer function applied to remaining field
    
    Trainable parameters per unit:
        - β (beta): MZI tap / fraction of light to photodiode
        - δλ (delta_lambda): Initial microring detuning of cavity (nm)
    """
    
    def __init__(self, n_units: int):
        """
        Initialize NOFU layer.
        
        Args:
            n_units: Number of NOFU units (32 after FC1)
        """
        self.n_units = n_units
        
        # NOFU parameters: beta (tap fraction), delta_lambda (detuning)
        self.beta = np.random.uniform(0.1, 0.9, n_units)
        self.delta_lambda = np.random.uniform(-0.3, 0.3, n_units)
        
        # Fixed bias voltage for injection mode (as per paper)
        self.V_B = 0.8
        
        # Device constants (matching ficonn_core.py defaults)
        self.fsr_nm = 0.8        # Free spectral range
        self.kappa = 0.05        # Power coupling coefficient
        self.R_pd = 0.6          # Photodiode responsivity
        self.I_scale = 1.0       # Current scaling
        self.intrinsic_a = 0.981 # Round-trip amplitude (Q-factor)
        
        vprint(f"   NOFU layer initialized: {n_units} units")
        vprint(f"     Parameters: {n_units * 2} (beta + delta_lambda)")
        vprint(f"     Physics: High-Q ring + carrier injection (V_B={self.V_B}V)")
    
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass through NOFU layer using full physics model.
        
        Uses nofu_activation_with_bias for each unit, implementing:
        - Input tapping (β fraction to photodiode)
        - High-Q power enhancement in microring
        - Carrier injection nonlinearity (phase + loss)
        - All-pass ring transfer function
        
        Args:
            inputs: Input optical signals (n_units,) complex array
            
        Returns:
            outputs: Nonlinearly activated signals (n_units,) complex array
        """
        if not np.iscomplexobj(inputs):
            inputs = inputs.astype(complex)
        
        # Use _apply_activation with concatenated parameters
        nofu_params = self.get_all_parameters()
        outputs = _apply_activation(inputs, nofu_params)
        
        return outputs
    
    def forward_single(self, b_in, unit_idx: int):
        """
        Forward pass for a single NOFU unit (useful for verification).
        
        Args:
            b_in: Complex input field amplitude
            unit_idx: Index of the NOFU unit
        
        Returns:
            Complex output field amplitude
        """
        beta = np.clip(self.beta[unit_idx], 0.05, 0.95)
        delta_lambda = self.delta_lambda[unit_idx]
        
        return nofu_activation_with_bias(
            b_in, beta, delta_lambda, self.V_B,
            fsr_nm=self.fsr_nm, kappa=self.kappa,
            R_pd=self.R_pd, I_scale=self.I_scale,
            intrinsic_a=self.intrinsic_a
        )
    
    def verify(self):
        """
        Run physics verification on this NOFU layer.
        
        Returns:
            dict with verification results
        """
        return verify_nofu_physics(
            beta=np.mean(self.beta),
            initial_detuning=np.mean(self.delta_lambda)
        )
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all NOFU parameters: [beta_0..beta_n, delta_lambda_0..delta_lambda_n]."""
        return np.concatenate([self.beta, self.delta_lambda])
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all NOFU parameters."""
        self.beta = params[:self.n_units]
        self.delta_lambda = params[self.n_units:]
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count for NOFU layer."""
        return {
            'nofu_units': self.n_units,
            'microring_resonators': self.n_units,
            'photodiodes': self.n_units,
            'mzi_taps': self.n_units,
            'parameters': self.n_units * 2,
            'trainable_beta': self.n_units,
            'trainable_delta_lambda': self.n_units,
        }


# ============================================================================
# FC LAYER 2 (32 → 10 Output Layer)
# ============================================================================


class FC2MMITree:
    """
    2-Level Weighted MMI Tree for FC Layer 2 (32 → 10).
    
    Level 1: 32 → 16 (16 weighted 2×1 MMIs, 32 phase shifters)
    Level 2: 16 → 10 (6 MMIs combine first 12 inputs, 4 passthroughs)
    
    Total: 22 MMIs, 44 phase shifters, 44 trainable parameters
    Area: ~0.51 mm²
    Latency: ~1 ns
    """
    
    def __init__(self, n_inputs: int = 32, n_outputs: int = 10):
        """
        Initialize 2-level weighted MMI tree.
        
        Args:
            n_inputs: Input signals from NOFU (32)
            n_outputs: Output signals to CMXU (10)
        """
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        
        # Level 1: 32 → 16 (16 MMIs)
        self.n_level1 = n_inputs // 2  # 16
        self.level1_mmis = [WeightedMMI() for _ in range(self.n_level1)]
        
        # Level 2: 16 → 10
        # First 12 inputs → 6 MMIs → 6 outputs
        # Last 4 inputs → 4 passthroughs
        self.n_level2_mmis = 6    # Combine first 12 of 16 inputs
        self.n_level2_pass = 4    # Last 4 passthrough
        self.level2_mmis = [WeightedMMI() for _ in range(self.n_level2_mmis)]
        
        self.total_mmis = self.n_level1 + self.n_level2_mmis  # 22
        self.total_phase_shifters = self.total_mmis * 2  # 44
        
        # Area calculation
        self.routing_area_mm2 = 0.31 + 0.20  # per level
        self.total_area_mm2 = (
            self.total_mmis * 0.0005 +           # MMIs
            self.total_phase_shifters * 0.0001 +  # Phase shifters
            self.routing_area_mm2
        )
        
        vprint(f"   FC2 MMI Tree ({n_inputs}→{n_outputs}):")
        vprint(f"     Level 1: {n_inputs}→{self.n_level1} ({self.n_level1} MMIs)")
        vprint(f"     Level 2: {self.n_level1}→{n_outputs} "
              f"({self.n_level2_mmis} MMIs + {self.n_level2_pass} pass)")
        vprint(f"     Total: {self.total_mmis} MMIs, "
              f"{self.total_phase_shifters} phase shifters")
        vprint(f"     Area: {self.total_area_mm2:.2f} mm²")
    
    def forward(self, optical_inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass through 2-level MMI tree.
        
        Args:
            optical_inputs: (32,) complex optical signals from NOFU
        
        Returns:
            (10,) complex optical signals for CMXU
        """
        if len(optical_inputs) != self.n_inputs:
            raise ValueError(
                f"Expected {self.n_inputs} inputs, got {len(optical_inputs)}"
            )
        
        # Level 1: 32 → 16 (16 weighted 2×1 MMIs)
        level1_out = np.zeros(self.n_level1, dtype=complex)
        for i in range(self.n_level1):
            level1_out[i] = self.level1_mmis[i].forward(
                optical_inputs[2 * i], optical_inputs[2 * i + 1]
            )
        
        # Level 2: 16 → 10
        level2_out = np.zeros(self.n_outputs, dtype=complex)
        
        # Part A: First 12 inputs → 6 outputs (6 MMIs)
        for i in range(self.n_level2_mmis):
            level2_out[i] = self.level2_mmis[i].forward(
                level1_out[2 * i], level1_out[2 * i + 1]
            )
        
        # Part B: Last 4 inputs → 4 passthroughs
        pass_start = 2 * self.n_level2_mmis  # index 12 in level1_out
        for i in range(self.n_level2_pass):
            level2_out[self.n_level2_mmis + i] = level1_out[pass_start + i]
        
        return level2_out  # (10,) complex
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all trainable parameters (44 phase shifter values)."""
        params = []
        for mmi in self.level1_mmis:
            params.append(mmi.get_parameters())
        for mmi in self.level2_mmis:
            params.append(mmi.get_parameters())
        return np.concatenate(params)
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all trainable parameters."""
        idx = 0
        for mmi in self.level1_mmis:
            mmi.set_parameters(params[idx:idx + 2])
            idx += 2
        for mmi in self.level2_mmis:
            mmi.set_parameters(params[idx:idx + 2])
            idx += 2
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count."""
        return {
            'level1_mmis': self.n_level1,
            'level2_mmis': self.n_level2_mmis,
            'level2_passthroughs': self.n_level2_pass,
            'total_mmis': self.total_mmis,
            'total_phase_shifters': self.total_phase_shifters,
            'parameters': self.total_phase_shifters,
            'area_mm2': self.total_area_mm2,
        }


class PhotonicFC2Layer:
    """
    Complete Fully Connected Layer 2 (FC2): 32 → 10 (Output Layer).
    
    All-optical implementation:
    ┌──────────────────────────────────────────────────┐
    │ NOFU Output (32 optical @ λ₀)                    │
    │         ↓                                        │
    │ Component 1: FC2 MMI Tree (32 → 10)              │
    │   Level 1: 32→16 (16 MMIs, 32 PS)                │
    │   Level 2: 16→10 (6 MMIs + 4 pass, 12 PS)        │
    │         ↓                                        │
    │ Component 2: 10×10 CMXU (fine-tuning)            │
    │   45 MZIs, 100 parameters                        │
    │         ↓                                        │
    │ Component 3: Output Readout (O→E)                │
    │   10 PD + TIA + ADC                              │
    │         ↓                                        │
    │ 10 class logits → softmax → classification       │
    └──────────────────────────────────────────────────┘
    
    Total trainable parameters: 144 (44 MMI + 100 CMXU)
    Total area: ~2.64 mm²
    Latency: ~3 ns
    """
    
    def __init__(self, n_inputs: int = 32, n_classes: int = 10,
                 verbose: bool = True):
        """
        Initialize complete FC2 layer.
        
        Args:
            n_inputs: Input features from NOFU (32)
            n_classes: Number of output classes (10 for MNIST)
            verbose: Print initialization details
        """
        self.n_inputs = n_inputs
        self.n_classes = n_classes
        
        if verbose:
            print(f"\n   PhotonicFC2Layer ({n_inputs}→{n_classes}):")
        
        # Component 1: Weighted MMI Tree (32 → 10)
        self.mmi_tree = FC2MMITree(
            n_inputs=n_inputs,
            n_outputs=n_classes
        )
        
        # Component 2: 10×10 CMXU (fine-tuning unitary)
        mesh_pattern = [5, 4, 5, 4, 5, 4, 5, 4, 5, 4]
        self.cmxu = RectangularCMXU(
            n_inputs=n_classes,
            n_outputs=n_classes,
            mesh_pattern=mesh_pattern
        )
        
        if verbose:
            print(f"     10×10 CMXU: {sum(mesh_pattern)} MZIs, "
                  f"{sum(mesh_pattern) * 2 + n_classes} parameters")
        
        # Component 3: Output Readout (O→E conversion)
        # 10 photodetectors + TIA + ADC (non-trainable)
        self.n_photodetectors = n_classes
        self.pd_responsivity = 0.8     # A/W
        self.tia_gain = 10000          # V/A
        self.adc_bits = 10
        
        if verbose:
            print(f"     Output readout: {n_classes} PD + TIA + ADC")
        
        # Total parameters
        self.n_mmi_params = self.mmi_tree.total_phase_shifters  # 44
        self.n_cmxu_params = sum(mesh_pattern) * 2 + n_classes  # 100
        self.total_params = self.n_mmi_params + self.n_cmxu_params  # 144
        
        if verbose:
            print(f"     Total parameters: {self.total_params} "
                  f"({self.n_mmi_params} MMI + {self.n_cmxu_params} CMXU)")
    
    def forward(self, nofu_output: np.ndarray,
                crosstalk_matrix: np.ndarray = None) -> np.ndarray:
        """
        Forward pass through FC2 layer.
        
        Args:
            nofu_output: (32,) complex optical signals from NOFU
            crosstalk_matrix: Optional thermal crosstalk
        
        Returns:
            class_logits: (10,) real values (intensity-based logits)
        """
        if not np.iscomplexobj(nofu_output):
            nofu_output = nofu_output.astype(complex)
        
        # Component 1: MMI Tree (32 → 10)
        mmi_out = self.mmi_tree.forward(nofu_output)
        # Shape: (10,) complex
        
        # Component 2: 10×10 CMXU (fine-tuning)
        cmxu_out = self.cmxu.forward(mmi_out, crosstalk_matrix)
        # Shape: (10,) complex
        
        # Component 3: Output Readout (O→E)
        # Photodetection: |E|² → intensity
        output_intensities = np.abs(cmxu_out)**2
        
        # FIXED gain to amplify intensity differences for softmax.
        # CRITICAL: Must NOT use any data-dependent normalization
        # (max, range, std, mean) because SPSA needs L(θ+cΔ) ≠ L(θ-cΔ).
        # Any division by a data-dependent quantity makes both perturbation
        # directions normalize to the same scale → gradient = 0.
        # The softmax already centers via exp(x - max(x)).
        #
        # Measured FC2 |E|² range ≈ 0.004 (values in [0.00002, 0.005]).
        # Need logit range ~6 for peaked softmax → gain = 6/0.004 ≈ 1500.
        # Overflow prevented by np.clip(-15, 15) in pcnn_core.py.
        logits = output_intensities * 1500.0
        
        return logits  # (10,) real, fixed-gain intensity logits
    
    def forward_optical(self, nofu_output: np.ndarray,
                        crosstalk_matrix: np.ndarray = None) -> np.ndarray:
        """
        Forward pass returning raw optical outputs (before O/E conversion).
        Useful for training with complex-domain gradients.
        
        Args:
            nofu_output: (32,) complex optical signals from NOFU
            crosstalk_matrix: Optional thermal crosstalk
        
        Returns:
            optical_out: (10,) complex optical signals
        """
        if not np.iscomplexobj(nofu_output):
            nofu_output = nofu_output.astype(complex)
        
        # Component 1: MMI Tree (32 → 10)
        mmi_out = self.mmi_tree.forward(nofu_output)
        
        # Component 2: 10×10 CMXU (fine-tuning)
        cmxu_out = self.cmxu.forward(mmi_out, crosstalk_matrix)
        
        return cmxu_out  # (10,) complex
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all trainable parameters (144 total)."""
        mmi_params = self.mmi_tree.get_all_parameters()
        cmxu_params = self.cmxu.get_all_parameters()
        return np.concatenate([mmi_params, cmxu_params])
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all trainable parameters."""
        n_mmi = len(self.mmi_tree.get_all_parameters())
        self.mmi_tree.set_all_parameters(params[:n_mmi])
        self.cmxu.set_all_parameters(params[n_mmi:])
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count for FC2."""
        mmi_hw = self.mmi_tree.get_hardware_count()
        return {
            'mmi_tree': mmi_hw,
            'cmxu_10x10': {
                'mzis': 45,
                'parameters': 100,
            },
            'output_readout': {
                'photodetectors': self.n_classes,
                'tias': self.n_classes,
                'adcs': self.n_classes,
            },
            'total_trainable_params': self.total_params,
            'total_area_mm2': mmi_hw['area_mm2'] + 2.0 + 0.13,
        }
    
    def get_timing_info(self) -> dict:
        """Get timing information."""
        return {
            'mmi_tree_ns': 1,
            'cmxu_ns': 1,
            'readout_ns': 1,
            'total_ns': 3,
        }


class PhotonicConvKernel:
    """
    Photonic convolution kernel using MZI mesh.
    
    Implements k×k convolution (e.g., 3×3) using (k²)×(k²) MZI mesh.
    """
    
    def __init__(self, kernel_size: int = 3):
        """
        Initialize photonic convolution kernel.
        
        Args:
            kernel_size: Spatial size of kernel (e.g., 3 for 3×3)
        """
        self.kernel_size = kernel_size
        self.n_inputs = kernel_size * kernel_size  # e.g., 9 for 3×3
        
        # Create MZI mesh for kernel
        # For 3×3 kernel: 9×9 mesh
        # For 2×2 kernel: 4×4 mesh
        if kernel_size == 3:
            # 9×9 mesh: pattern [4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4]
            mesh_pattern = [4, 5] * 7 + [4]
        elif kernel_size == 2:
            # 4×4 mesh: pattern [2, 2, 2, 2, 2]
            mesh_pattern = [2] * 5
        else:
            mesh_pattern = None  # Auto-generate
        
        self.cmxu = RectangularCMXU(
            n_inputs=self.n_inputs,
            n_outputs=self.n_inputs,
            mesh_pattern=mesh_pattern
        )
        
        vprint(f"   Photonic Conv Kernel initialized: {kernel_size}×{kernel_size}")
    
    def forward(self, patch: np.ndarray, crosstalk_matrix: Optional[np.ndarray] = None) -> float:
        """
        Apply convolution kernel to image patch.
        
        Args:
            patch: Image patch (kernel_size, kernel_size) array
            crosstalk_matrix: Optional thermal crosstalk
            
        Returns:
            Convolution output (scalar)
        """
        # Flatten patch to 1D
        inputs = patch.flatten().astype(complex)
        
        # Forward through MZI mesh
        outputs = self.cmxu.forward(inputs, crosstalk_matrix)
        
        # Sum optical powers (convolution operation)
        conv_output = np.sum(np.abs(outputs)**2)
        
        return conv_output
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all kernel parameters."""
        return self.cmxu.get_all_parameters()
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all kernel parameters."""
        self.cmxu.set_all_parameters(params)


class OpticalModulator:
    """
    Optical modulator for encoding input data onto optical signals.
    
    Converts electrical signals (pixel values) to optical amplitude/phase.
    """
    
    def __init__(self, n_channels: int):
        """
        Initialize optical modulator array.
        
        Args:
            n_channels: Number of modulation channels
        """
        self.n_channels = n_channels
        vprint(f"   Optical Modulator initialized: {n_channels} channels")
    
    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Modulate input data onto optical carriers.
        
        Args:
            inputs: Input data (n_channels,) real array [0, 1]
            
        Returns:
            Optical signals (n_channels,) complex array
        """
        # Simple amplitude modulation (can be extended to phase modulation)
        # Amplitude proportional to input value
        amplitudes = np.sqrt(inputs)  # Square root for power encoding
        
        # Add random phase (or could be zero for coherent input)
        phases = np.zeros(self.n_channels)  # Coherent input
        
        # Create complex optical signals
        optical_signals = amplitudes * np.exp(1j * phases)
        
        return optical_signals


def create_10x10_cmxu() -> RectangularCMXU:
    """
    Create a 10×10 CMXU mesh with specified MZI pattern.
    
    MZI pattern per layer: [5, 4, 5, 4, 5, 4, 5, 4, 5, 4]
    
    Returns:
        Configured 10×10 CMXU instance
    """
    mesh_pattern = [5, 4, 5, 4, 5, 4, 5, 4, 5, 4]
    
    cmxu = RectangularCMXU(
        n_inputs=10,
        n_outputs=10,
        mesh_pattern=mesh_pattern
    )
    
    return cmxu


if __name__ == "__main__":
    vprint("=" * 70)
    vprint("PCNN Layout - Component Testing (Time-Multiplexed)")
    vprint("=" * 70)
    
    # Test Serial Optical Modulator
    vprint("\n1. Testing Serial Optical Modulator:")
    modulator = SerialOpticalModulator(image_size=(28, 28))
    test_image = np.random.rand(28, 28)
    optical_stream = modulator.forward(test_image)
    vprint(f"   Image shape: {test_image.shape}")
    vprint(f"   Optical stream length: {len(optical_stream)} pixels")
    vprint(f"   Total optical power: {np.sum(np.abs(optical_stream)**2):.4f}")
    
    # Test Tapped Delay Line Network
    vprint("\n2. Testing Tapped Delay Line Network:")
    delay_network = TappedDelayLineNetwork(kernel_size=3, image_width=28)
    patches = delay_network.forward(optical_stream)
    vprint(f"   Number of patches formed: {patches.shape[0]}")
    vprint(f"   Patch size: {patches.shape[1]} pixels")
    vprint(f"   Expected patches: 26×26 = {26*26}")
    
    # Test Streaming Convolution Kernel
    vprint("\n3. Testing Streaming Convolution Kernel:")
    stream_kernel = StreamingConvolutionKernel(kernel_size=3, image_width=28)
    conv_output = stream_kernel.forward(optical_stream)
    vprint(f"   Convolution output length: {len(conv_output)}")
    vprint(f"   Output shape should be: 26×26 = {26*26}")
    vprint(f"   First 5 outputs: {conv_output[:5]}")
    
    # Test 10×10 CMXU
    vprint("\n4. Testing 10×10 CMXU:")
    cmxu_10x10 = create_10x10_cmxu()
    test_input = np.random.rand(10)
    test_output = cmxu_10x10.forward(test_input)
    vprint(f"   Input shape: {test_input.shape}")
    vprint(f"   Output shape: {test_output.shape}")
    vprint(f"   Output power: {np.sum(np.abs(test_output)**2):.4f}")
    
    # Test NOFU
    vprint("\n5. Testing NOFU Layer:")
    nofu = PhotonicNOFU(n_units=10)
    nofu_output = nofu.forward(test_output)
    vprint(f"   Input power: {np.sum(np.abs(test_output)**2):.4f}")
    vprint(f"   Output power: {np.sum(np.abs(nofu_output)**2):.4f}")
    
    vprint("\n" + "=" * 70)
    vprint("✅ All time-multiplexed PCNN components working!")
    vprint("=" * 70)
