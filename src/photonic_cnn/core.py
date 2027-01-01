"""
PCNN Core - Photonic Convolutional Neural Network Implementation
==================================================================

This module implements the complete PCNN architecture with:
- Photonic convolution layers
- Optical pooling
- Fully-connected photonic layers
- Forward propagation
- Loss calculation

Author: FICONN Team
Date: January 2026
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
from .nonidealities import NonIdealityConfig
from . import layout as pcnn_layout

# Module-level verbosity flag — set to False to suppress init prints during training
_VERBOSE = False

def vprint(*args, **kwargs):
    """Print only when _VERBOSE is True."""
    if _VERBOSE:
        print(*args, **kwargs)
from .layout import (
    RectangularCMXU,
    PhotonicNOFU,
    PhotonicConvKernel,
    OpticalModulator,
    SerialOpticalModulator,
    StreamingConvLayer,
    OpticalPoolingLayer,
    OpticalPoolingLayer2,    # WDM-based Pool Layer 2
    PhotodetectorArray,
    create_10x10_cmxu,
    DepthwiseConvLayer,      # Conv2 Step 2A
    PointwiseConvLayer,      # Conv2 Step 2B
    FC1Interface,            # FC Layer 1 O/E/O interface
    WeightedMMITree,         # FC Layer 1 MMI tree (200→32)
    PhotonicFC1Layer,        # Complete FC Layer 1
    FC2MMITree,              # FC Layer 2 MMI tree (32→10)
    PhotonicFC2Layer,        # Complete FC Layer 2 (output)
    create_crosstalk_matrix  # Local implementation for code independence
)


class PhotonicConvLayer:
    """
    Time-multiplexed photonic convolution layer - ALL OPTICAL OUTPUT.
    
    Complete Conv Layer 1 Architecture:
    ┌──────────────────────────────────────────────────────────────────┐
    │ STAGE 1: Serial MZM Modulator                                    │
    │   Image → Serial optical stream (28×28 → 784 ns)                 │
    ├──────────────────────────────────────────────────────────────────┤
    │ STAGE 2: Tapped Delay Line Network (9 spiral waveguides)         │
    │   Serial stream → 3×3 aligned patches (676 patches @ 1 ns)       │
    ├──────────────────────────────────────────────────────────────────┤
    │ STAGE 3: Shared 10×10 CMXU (45 MZIs)                             │
    │   9+1 inputs → 4 filter outputs simultaneously                   │
    └──────────────────────────────────────────────────────────────────┘
    
    OUTPUT: OPTICAL signals (complex amplitudes @ λ₀)
    No photodetection - signal stays optical for optical pooling!
    
    Result: 26×26×4 optical feature map in 676 ns
    """
    
    def __init__(self, n_filters: int, kernel_size: int = 3, input_channels: int = 1, 
                 image_width: int = 28, verbose: bool = True):
        """
        Initialize photonic convolution layer with complete 4-stage pipeline.
        
        Args:
            n_filters: Number of convolution filters (output channels)
            kernel_size: Spatial size of kernel (e.g., 3 for 3×3)
            input_channels: Number of input channels
            image_width: Width of input image (for delay calculation)
            verbose: Print initialization details
        """
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.input_channels = input_channels
        self.image_width = image_width
        
        # ONE shared streaming conv layer per input channel
        # Each layer has: Delay Network + CMXU (NO photodetectors - all optical!)
        self.streaming_layers = []
        for c in range(input_channels):
            layer = StreamingConvLayer(
                n_filters=n_filters,
                kernel_size=kernel_size,
                image_width=image_width
            )
            self.streaming_layers.append(layer)
        
        if verbose:
            print(f"   Photonic Conv Layer (All-Optical): {n_filters} filters, {kernel_size}×{kernel_size}, {input_channels} ch")
            print(f"     Hardware: MZM → Delay Lines → CMXU → Optical Output @ λ₀")
        
        # Calculate output size (valid convolution)
        self.output_size = None  # Will be set during forward pass
    
    def forward(self, image: np.ndarray, crosstalk_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Forward pass through all-optical convolution pipeline.
        
        Processing Timeline (for 28×28 input):
        ────────────────────────────────────────────────────────────────
        t = 0-783 ns:    Image serialization (MZM modulation)
        t = 0-57 ns:     Delay lines filling up
        t = 58-733 ns:   Patches processed through CMXU (1 patch/ns)
        ────────────────────────────────────────────────────────────────
        
        OUTPUT: Optical signals (complex amplitudes @ λ₀) for pooling layer
        
        Args:
            image: Input image (height, width, channels) or (height, width)
            crosstalk_matrix: Optional thermal crosstalk
            
        Returns:
            Optical feature maps (n_patches, n_filters) complex array
        """
        # Handle single channel input
        if image.ndim == 2:
            image = image[:, :, np.newaxis]
        
        h, w, c = image.shape
        assert c == self.input_channels, f"Expected {self.input_channels} channels, got {c}"
        
        # Calculate output dimensions (valid convolution)
        out_h = h - self.kernel_size + 1
        out_w = w - self.kernel_size + 1
        n_patches = out_h * out_w
        self.output_size = (out_h, out_w)
        
        # Initialize feature maps: (n_patches, n_filters) COMPLEX
        feature_maps = np.zeros((n_patches, self.n_filters), dtype=complex)
        
        # Process each input channel through optical pipeline
        for ch in range(self.input_channels):
            # Get channel image
            channel_image = image[:, :, ch]
            
            # STAGE 1: Convert to serial optical stream
            modulator = SerialOpticalModulator(image_size=(h, w))
            optical_stream = modulator.forward(channel_image)
            
            # STAGES 2-3: Delay lines → CMXU
            # Output: (n_patches, n_filters) OPTICAL complex amplitudes
            channel_output = self.streaming_layers[ch].forward(
                optical_stream, crosstalk_matrix
            )
            
            # Sum optical fields across channels (coherent addition)
            feature_maps += channel_output
        
        # Return flat optical feature map for optical pooling
        # Shape: (n_patches, n_filters) complex
        return feature_maps
    
    def get_timing_info(self) -> dict:
        """Get timing information for this conv layer."""
        return self.streaming_layers[0].get_timing_info((28, self.image_width))
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all parameters from all streaming layers."""
        params = []
        for layer in self.streaming_layers:
            params.append(layer.get_all_parameters())
        return np.concatenate(params)
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all parameters for all streaming layers."""
        idx = 0
        for layer in self.streaming_layers:
            layer_params = layer.get_all_parameters()
            n_params = len(layer_params)
            layer.set_all_parameters(params[idx:idx+n_params])
            idx += n_params


class PhotonicConvLayer2:
    """
    Photonic Conv Layer 2 with Depthwise Separable Convolution.
    
    Architecture - Two Steps:
    ┌─────────────────────────────────────────────────────────────────┐
    │ STEP 2A: DEPTHWISE CONVOLUTION                                  │
    │   4 input channels → 4 parallel 9→1 MZI trees → 4 output ch     │
    │   Each channel: 1×9 Split → Delay → MZITree9x1 → Output         │
    ├─────────────────────────────────────────────────────────────────┤
    │ STEP 2B: POINTWISE CONVOLUTION (PENDING)                        │
    │   4 depthwise outputs → 4×8 Matrix → 8 output channels          │
    └─────────────────────────────────────────────────────────────────┘
    
    Input: 13×13×4 optical feature map @ λ₀ (from Pool1)
    Output: 11×11×8 optical feature map @ λ₀ (for Pool2)
    
    TIMING:
    Step 2A: 149 ns (28ns delay + 121ns processing)
    Step 2B: TBD (awaiting design)
    """
    
    def __init__(self, n_input_channels: int = 4, n_output_filters: int = 8,
                 feature_width: int = 13, kernel_size: int = 3, verbose: bool = True):
        """
        Initialize photonic conv layer 2.
        
        Args:
            n_input_channels: Number of input channels (4 from Pool1)
            n_output_filters: Number of output filters (8)
            feature_width: Width of input feature map (13)
            kernel_size: Kernel size (3)
            verbose: Print initialization details
        """
        self.n_input_channels = n_input_channels
        self.n_output_filters = n_output_filters
        self.feature_width = feature_width
        self.kernel_size = kernel_size
        
        # Output dimensions
        self.out_height = feature_width - kernel_size + 1  # 11
        self.out_width = feature_width - kernel_size + 1   # 11
        
        if verbose:
            print(f"   Photonic Conv Layer 2 (Depthwise Separable):")
            print(f"     Input: {feature_width}×{feature_width}×{n_input_channels}")
            print(f"     Output: {self.out_height}×{self.out_height}×{n_output_filters}")
        
        # ===== STEP 2A: DEPTHWISE CONVOLUTION =====
        if verbose:
            print(f"     Step 2A: Depthwise (4 parallel 9→1 MZI trees)")
        self.depthwise = DepthwiseConvLayer(
            n_channels=n_input_channels,
            feature_width=feature_width,
            kernel_size=kernel_size
        )
        
        # Number of spatial positions after depthwise
        self.n_positions = self.out_height * self.out_width  # 121
        
        # ===== STEP 2B: POINTWISE CONVOLUTION =====
        if verbose:
            print(f"     Step 2B: Pointwise (4→8 channels, 8×8 CMXU)")
        self.pointwise = PointwiseConvLayer(
            n_input_channels=n_input_channels,
            n_output_channels=n_output_filters,
            n_positions=self.n_positions
        )
    
    def forward(self, optical_features: np.ndarray,
                crosstalk_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Forward pass through depthwise separable convolution.
        
        TIMING:
        t = 0:       Input starts (169 pixels/channel, 4 channels parallel)
        t = 28 ns:   Step 2A first output (after delay fill)
        t = 28-148:  Step 2A outputs (121 patches)
        t = 149-269: Step 2B outputs (121 positions × 8 channels)
        
        Args:
            optical_features: (n_pixels, n_channels) optical signals
                              169×4 for 13×13×4 input
            crosstalk_matrix: Optional thermal crosstalk
            
        Returns:
            Conv2 output (n_patches, n_output_filters) optical signals
            121×8 for 11×11×8 output
        """
        # STEP 2A: Depthwise (4 parallel 9→1 MZI binary trees)
        depthwise_out = self.depthwise.forward(optical_features, crosstalk_matrix)
        # Shape: (121, 4) complex @ λ₀
        
        # STEP 2B: Pointwise (single 8×8 CMXU, time-multiplexed)
        pointwise_out = self.pointwise.forward(depthwise_out, crosstalk_matrix)
        # Shape: (121, 8) complex @ λ₀
        
        return pointwise_out
    
    def get_output_shape(self) -> Tuple[int, int, int]:
        """Get output shape."""
        return (self.out_height, self.out_width, self.n_output_filters)
    
    def get_timing_info(self) -> dict:
        """Get timing information."""
        step2a_timing = self.depthwise.get_timing_info()
        step2b_timing = self.pointwise.get_timing_info()
        return {
            'step2a_delay_ns': step2a_timing['max_delay_ns'],
            'step2a_latency_ns': step2a_timing['total_latency_ns'],
            'step2b_latency_ns': step2b_timing['processing_ns'],
            'total_latency_ns': step2a_timing['total_latency_ns'] + step2b_timing['processing_ns'],
            'output_shape': (self.out_height, self.out_width, self.n_output_filters),
        }
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count."""
        step2a_hw = self.depthwise.get_hardware_count()
        step2b_hw = self.pointwise.get_hardware_count()
        return {
            'step2a_mmi_splitters': step2a_hw['mmi_splitters_1x9'],
            'step2a_delay_networks': step2a_hw['delay_networks'],
            'step2a_cmxus_10x10': step2a_hw['cmxus_10x10'],
            'step2a_mzis': step2a_hw['mzis_total'],
            'step2a_params': step2a_hw['parameters'],
            'step2b_cmxu_8x8': step2b_hw['cmxu_8x8'],
            'step2b_mzis': step2b_hw['mzis'],
            'step2b_params': step2b_hw['parameters'],
            'total_mzis': step2a_hw['mzis_total'] + step2b_hw['mzis'],
            'total_params': step2a_hw['parameters'] + step2b_hw['parameters'],
        }
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all trainable parameters."""
        depthwise_params = self.depthwise.get_all_parameters()
        pointwise_params = self.pointwise.get_all_parameters()
        return np.concatenate([depthwise_params, pointwise_params])
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all trainable parameters."""
        depthwise_params = self.depthwise.get_all_parameters()
        n_depthwise = len(depthwise_params)
        
        self.depthwise.set_all_parameters(params[:n_depthwise])
        self.pointwise.set_all_parameters(params[n_depthwise:])


class PhotonicPoolingLayer:
    """
    All-optical 2×2 max pooling layer.
    
    Architecture:
    ┌─────────────────────────────────────────────────────────────────┐
    │ OPTICAL INPUT: Feature map @ λ₀ (complex amplitudes)           │
    ├─────────────────────────────────────────────────────────────────┤
    │ Per channel:                                                    │
    │   [Delay Network] → 4 aligned pixels (2×2 window)              │
    │   [3× OpticalMaxUnits] → max(4 pixels) via binary tree         │
    ├─────────────────────────────────────────────────────────────────┤
    │ OPTICAL OUTPUT: Pooled feature map @ λ₀                        │
    └─────────────────────────────────────────────────────────────────┘
    
    Uses: Bistable disks, GST attenuators, wavelength converters
    All operations in optical domain - no O/E/O conversion!
    """
    
    def __init__(self, pool_size: int = 2, n_channels: int = 4, feature_width: int = 26,
                 verbose: bool = True):
        """
        Initialize all-optical pooling layer.
        
        Args:
            pool_size: Size of pooling window (2 for 2×2)
            n_channels: Number of input channels
            feature_width: Width of input feature map
            verbose: Print initialization details
        """
        self.pool_size = pool_size
        self.n_channels = n_channels
        self.feature_width = feature_width
        
        # Create optical pooling layer
        self.optical_pool = OpticalPoolingLayer(
            n_channels=n_channels,
            feature_width=feature_width
        )
        
        if verbose:
            print(f"   Photonic Pooling Layer (All-Optical): {pool_size}×{pool_size} max pooling")
            print(f"     Hardware: Delay Lines → Bistable Disks → GST Attenuators")
    
    def forward(self, optical_features: np.ndarray, return_optical: bool = True) -> np.ndarray:
        """
        Forward pass through all-optical pooling layer.
        
        Args:
            optical_features: Input optical features (n_patches, n_channels) complex
            return_optical: If True, return optical output; else convert to intensity
            
        Returns:
            Pooled features (n_pooled, n_channels) complex or real
        """
        # Check if input is already 2D (n_patches, n_channels)
        if optical_features.ndim == 3:
            # Input is (H, W, C) - flatten to (n_patches, n_channels)
            h, w, c = optical_features.shape
            optical_features = optical_features.reshape(h * w, c)
        
        # All-optical max pooling
        pooled = self.optical_pool.forward(optical_features)
        
        if return_optical:
            return pooled  # Complex optical amplitudes
        else:
            # Convert to intensity (for debugging/visualization)
            return np.abs(pooled) ** 2
    
    def get_output_shape(self) -> Tuple[int, int, int]:
        """Get output feature map shape."""
        return self.optical_pool.get_output_shape()
    
    def get_timing_info(self) -> dict:
        """Get timing information."""
        return self.optical_pool.get_timing_info()


class PhotonicPoolingLayer2:
    """
    WDM-based all-optical 2×2 max pooling layer for Pool Layer 2.
    
    Uses Wavelength Division Multiplexing (WDM) to process 8 channels
    through shared delay lines with different wavelengths (1548-1569nm).
    
    Architecture:
    ┌─────────────────────────────────────────────────────────────────┐
    │ Conv2 Output: 11×11×8 @ 8 wavelengths                          │
    ├─────────────────────────────────────────────────────────────────┤
    │ 8×1 AWG Combiner → Single waveguide (all λ's)                  │
    │ 1×4 Splitter → Shared delay network                            │
    │ 4× 1×8 AWG Demux → Separate channels                           │
    │ 8× Max Pool Units → One per channel                            │
    ├─────────────────────────────────────────────────────────────────┤
    │ Output: 5×5×8 @ 8 wavelengths                                  │
    └─────────────────────────────────────────────────────────────────┘
    """
    
    def __init__(self, pool_size: int = 2, n_channels: int = 8, 
                 feature_width: int = 11, verbose: bool = True):
        """
        Initialize WDM-based pooling layer.
        
        Args:
            pool_size: Pooling window size (2)
            n_channels: Number of wavelength channels (8)
            feature_width: Width of input feature map (11)
            verbose: Print initialization details
        """
        self.pool_size = pool_size
        self.n_channels = n_channels
        self.feature_width = feature_width
        
        # Create WDM optical pooling layer
        self.optical_pool = OpticalPoolingLayer2(
            n_channels=n_channels,
            feature_width=feature_width,
            pool_size=pool_size
        )
        
        if verbose:
            print(f"   Photonic Pooling Layer 2 (WDM): {pool_size}×{pool_size} max pooling")
            print(f"     8 wavelengths: 1548-1569nm (3nm spacing)")
            print(f"     Hardware: AWG → Shared Delays → AWG Demux → Max Units")
    
    def forward(self, optical_features: np.ndarray, 
                return_optical: bool = True) -> np.ndarray:
        """
        Forward pass through WDM-based pooling layer.
        
        Args:
            optical_features: (n_patches, n_channels) complex optical signals
                              121×8 for 11×11×8 input
            return_optical: If True, return optical output; else intensity
            
        Returns:
            Pooled features (n_pooled, n_channels) complex or real
            25×8 for 5×5×8 output
        """
        if optical_features.ndim == 3:
            h, w, c = optical_features.shape
            optical_features = optical_features.reshape(h * w, c)
        
        pooled = self.optical_pool.forward(optical_features)
        
        if return_optical:
            return pooled
        else:
            return np.abs(pooled) ** 2
    
    def get_output_shape(self) -> Tuple[int, int, int]:
        """Get output shape."""
        return self.optical_pool.get_output_shape()
    
    def get_timing_info(self) -> dict:
        """Get timing information."""
        return self.optical_pool.get_timing_info()
    
    def get_hardware_count(self) -> dict:
        """Get hardware component count."""
        return self.optical_pool.get_hardware_count()


class PCNN:
    """
    Complete Photonic Convolutional Neural Network.
    
    Architecture (as specified):
        Input (28×28×1)
        → Conv Layer 1 (n_filters_1, 3×3)
        → Pooling Layer 1 (2×2 max pool)
        → Conv Layer 2 (n_filters_2, 3×3)
        → Pooling Layer 2 (2×2 max pool)
        → Fully Connected Layer 1 (flattened → fc_hidden)
        → NOFU (Nonlinear activation)
        → Fully Connected Layer 2 (fc_hidden → n_classes)
        → Output (10 classes)
    """
    
    def __init__(self, 
                 n_classes: int = 10,
                 conv1_filters: int = 4,
                 conv2_filters: int = 8,
                 fc_hidden: int = 32,
                 kernel_size: int = 3,
                 nonideality_cfg: Optional[NonIdealityConfig] = None):
        """
        Initialize PCNN architecture.
        
        Args:
            n_classes: Number of output classes (default: 10 for full MNIST)
            conv1_filters: Number of filters in first conv layer
            conv2_filters: Number of filters in second conv layer
            fc_hidden: Number of hidden units in FC layer
            kernel_size: Convolution kernel size
            nonideality_cfg: Optional NonIdealityConfig to enable physical
                             non-idealities (propagation loss, insertion loss,
                             fabrication error) across ALL CMXU meshes.
                             None = ideal simulation (default).
        """
        self.n_classes = n_classes
        self.conv1_filters = conv1_filters
        self.conv2_filters = conv2_filters
        self.fc_hidden = fc_hidden
        self.kernel_size = kernel_size
        self.nonideality_cfg = nonideality_cfg
        
        # ---- Activate non-idealities BEFORE building any CMXU layers ----
        # set_nonideality_config() sets the module-level default used by every
        # RectangularCMXU instance created below (fallback when no local cfg passed).
        pcnn_layout.set_nonideality_config(nonideality_cfg)
        
        vprint("=" * 70)
        vprint("Initializing PCNN Architecture")
        vprint("=" * 70)
        vprint(f"Target: {n_classes}-class MNIST digit classification")
        vprint(f"Architecture: Image→Conv1→Pool→Conv2→Pool→FC1→NOFU→FC2→Output")
        
        # Input modulator
        vprint("\n1. Input Modulator:")
        self.modulator = OpticalModulator(n_channels=28*28)
        
        # Conv Layer 1
        vprint("\n2. Convolution Layer 1:")
        self.conv1 = PhotonicConvLayer(
            n_filters=conv1_filters,
            kernel_size=kernel_size,
            input_channels=1,
            image_width=28
        )
        
        # Pooling Layer 1 (input: 676 optical signals @ 4 channels)
        vprint("\n3. Pooling Layer 1 (All-Optical):")
        self.pool1 = PhotonicPoolingLayer(
            pool_size=2,
            n_channels=conv1_filters,
            feature_width=26,
            verbose=True
        )
        
        # Conv Layer 2 (Depthwise Separable: Step 2A + Step 2B)
        vprint("\n4. Convolution Layer 2 (Depthwise Separable):")
        self.conv2 = PhotonicConvLayer2(
            n_input_channels=conv1_filters,    # 4 from Pool1
            n_output_filters=conv2_filters,    # 8 output filters
            feature_width=13,                  # 13×13 after Pool1
            kernel_size=kernel_size
        )
        
        # Pooling Layer 2 (WDM-based: 8 wavelengths through shared delay)
        vprint("\n5. Pooling Layer 2 (WDM-Based All-Optical):")
        # After conv2: 11×11×8 optical outputs → pool to 5×5×8
        self.pool2 = PhotonicPoolingLayer2(
            pool_size=2,
            n_channels=conv2_filters,
            feature_width=11,
            verbose=True
        )
        
        # FC1: Complete Photonic FC Layer 1 (O/E/O + MMI Tree + CMXU)
        vprint("\n6. FC Layer 1 (PhotonicFC1Layer):")
        self.fc1_layer = PhotonicFC1Layer(
            n_channels=conv2_filters,   # 8 wavelength channels
            n_positions=25,             # 5×5 spatial positions
            n_hidden=self.fc_hidden,    # 32 hidden units
            verbose=True
        )
        
        # FC2 and NOFU (will be initialized after first forward pass)
        vprint("\n7. FC Layer 2 + Output:")
        self.fc2 = None
        self.nofu_fc = None
        
        # Thermal crosstalk matrix (optional)
        self.crosstalk_matrix = None
        
        vprint("\n" + "=" * 70)
        vprint("✅ PCNN Architecture Initialized")
        if nonideality_cfg is not None:
            vprint(f"   Non-ideality profile: propagation={nonideality_cfg.propagation_loss}, "
                   f"insertion={nonideality_cfg.insertion_loss}, "
                   f"fabrication={nonideality_cfg.fabrication_error}")
        vprint("=" * 70)
        
        # Reset module-level config after init so it doesn't affect other code
        pcnn_layout.set_nonideality_config(None)
    
    def _initialize_fc2_layers(self):
        """Initialize NOFU and FC2 layers (FC1 is handled by PhotonicFC1Layer)."""
        vprint(f"\n   Initializing NOFU + FC2:")
        
        # NOFU after FC1 (32 units, 64 parameters)
        vprint(f"   NOFU: {self.fc_hidden} units")
        self.nofu_fc = PhotonicNOFU(n_units=self.fc_hidden)
        
        # FC2: fc_hidden → n_classes (MMI tree + 10×10 CMXU + readout)
        self.fc2 = PhotonicFC2Layer(
            n_inputs=self.fc_hidden,
            n_classes=self.n_classes,
            verbose=True
        )
    
    def forward(self, image: np.ndarray) -> np.ndarray:
        """
        Forward pass through ALL-OPTICAL PCNN.
        
        Architecture: Image→Conv1→Pool→Conv2→Pool→Photodetector→FC1→NOFU→FC2→Output
        
        Optical domain until after Pool2, then converted to digital for FC layers.
        
        Args:
            image: Input image (28, 28) grayscale
            
        Returns:
            Class probabilities (n_classes,)
        """
        # Ensure image is 2D
        if image.ndim == 1:
            image = image.reshape(28, 28)
        
        # ========== OPTICAL DOMAIN ==========
        
        # Conv1 (ALL-OPTICAL output: 676 patches × 4 filters)
        conv1_out = self.conv1.forward(image, self.crosstalk_matrix)
        # conv1_out shape: (676, 4) complex
        
        # Pool1 (ALL-OPTICAL: 676 → 169 per channel)
        pool1_out = self.pool1.forward(conv1_out, return_optical=True)
        # pool1_out shape: (169, 4) complex
        
        # Convert Pool1 optical to intensity for Conv2 modulation
        # Conv2 depthwise expects (n_pixels, n_channels) = (169, 4)
        pool1_intensity = np.abs(pool1_out) ** 2
        
        # Conv2 (ALL-OPTICAL output: patches × 8 filters)
        conv2_out = self.conv2.forward(pool1_intensity, self.crosstalk_matrix)
        # conv2_out shape: (n_patches, 8) complex
        
        # Pool2 (ALL-OPTICAL)
        pool2_out = self.pool2.forward(conv2_out, return_optical=True)
        # pool2_out shape: (25, 8) complex for 5×5 output
        
        # ========== FC LAYER 1 (Complete) ==========
        
        # PhotonicFC1Layer: Pool2 → O/E/O → MMI tree (200→32) → CMXU 32×32
        fc1_out = self.fc1_layer.forward(pool2_out, self.crosstalk_matrix)
        # Shape: (32,) complex
        
        # Initialize NOFU + FC2 if needed
        if self.nofu_fc is None:
            self._initialize_fc2_layers()
        
        # NOFU (nonlinear activation, 32 microring resonators)
        fc1_activated = self.nofu_fc.forward(fc1_out)
        # Shape: (32,) complex
        
        # FC2 (Output layer: MMI tree 32→10, 10×10 CMXU, readout)
        fc2_logits = self.fc2.forward(fc1_activated, self.crosstalk_matrix)
        # Shape: (10,) real (digitized intensities from O/E conversion)
        
        # No gain amplification — let the network learn its own logit scale.
        # Clip to prevent exp() overflow in softmax.
        fc2_logits = np.clip(fc2_logits, -15, 15)
        
        # Softmax (digital post-processing)
        output_probs = self.softmax(fc2_logits)
        
        return output_probs
    
    def softmax(self, x: np.ndarray) -> np.ndarray:
        """Softmax activation (digital)."""
        exp_x = np.exp(x - np.max(x))  # Numerical stability
        return exp_x / np.sum(exp_x)
    
    def calculate_loss(self, predictions: np.ndarray, target: int) -> float:
        """
        Calculate cross-entropy loss.
        
        Args:
            predictions: Predicted probabilities (n_classes,)
            target: True class label (0 to n_classes-1)
            
        Returns:
            Cross-entropy loss
        """
        # Avoid log(0)
        epsilon = 1e-10
        predictions = np.clip(predictions, epsilon, 1 - epsilon)
        
        # Cross-entropy loss
        loss = -np.log(predictions[target])
        
        return loss
    
    def predict(self, image: np.ndarray) -> int:
        """
        Predict class label for input image.
        
        Args:
            image: Input image (28, 28)
            
        Returns:
            Predicted class label
        """
        probs = self.forward(image)
        return np.argmax(probs)
    
    def get_all_parameters(self) -> np.ndarray:
        """Get all trainable parameters from the network."""
        params = []
        
        # Conv layers
        params.append(self.conv1.get_all_parameters())
        params.append(self.conv2.get_all_parameters())
        
        # FC1 layer (O/E/O + MMI tree + CMXU)
        params.append(self.fc1_layer.get_all_parameters())
        
        if self.nofu_fc is not None:
            params.append(self.nofu_fc.get_all_parameters())
        
        if self.fc2 is not None:
            params.append(self.fc2.get_all_parameters())
        
        return np.concatenate(params)
    
    def set_all_parameters(self, params: np.ndarray):
        """Set all trainable parameters."""
        idx = 0
        
        # Conv layers
        conv1_params = self.conv1.get_all_parameters()
        self.conv1.set_all_parameters(params[idx:idx+len(conv1_params)])
        idx += len(conv1_params)
        
        conv2_params = self.conv2.get_all_parameters()
        self.conv2.set_all_parameters(params[idx:idx+len(conv2_params)])
        idx += len(conv2_params)
        
        # FC1 layer (O/E/O + MMI tree + CMXU)
        fc1_params = self.fc1_layer.get_all_parameters()
        self.fc1_layer.set_all_parameters(params[idx:idx+len(fc1_params)])
        idx += len(fc1_params)
        
        if self.nofu_fc is not None:
            nofu_fc_params = self.nofu_fc.get_all_parameters()
            self.nofu_fc.set_all_parameters(params[idx:idx+len(nofu_fc_params)])
            idx += len(nofu_fc_params)
        
        if self.fc2 is not None:
            fc2_params = self.fc2.get_all_parameters()
            self.fc2.set_all_parameters(params[idx:idx+len(fc2_params)])
            idx += len(fc2_params)
    
    def initialize_hardware_imperfections(self, crosstalk_factor: float = 0.1):
        """Initialize thermal crosstalk matrix."""
        # Get total number of parameters
        total_params = len(self.get_all_parameters())
        
        # Create crosstalk matrix
        self.crosstalk_matrix = create_crosstalk_matrix(
            total_params, 
            crosstalk_factor
        )
        
        vprint(f"\n   Hardware imperfections initialized:")
        vprint(f"     Thermal crosstalk factor: {crosstalk_factor}")
        vprint(f"     Crosstalk matrix size: {self.crosstalk_matrix.shape}")


if __name__ == "__main__":
    vprint("\n" + "=" * 70)
    vprint("PCNN Core - Testing Complete Architecture")
    vprint("=" * 70)
    
    # Create PCNN for 10-class MNIST
    pcnn = PCNN(
        n_classes=10,
        conv1_filters=4,
        conv2_filters=8,
        fc_hidden=32,
        kernel_size=3
    )
    
    # Test forward pass
    vprint("\n" + "=" * 70)
    vprint("Testing Forward Pass")
    vprint("=" * 70)
    
    test_image = np.random.rand(28, 28)
    vprint(f"\nInput image shape: {test_image.shape}")
    
    output = pcnn.forward(test_image)
    vprint(f"Output probabilities shape: {output.shape}")
    vprint(f"Output probabilities: {output}")
    vprint(f"Sum of probabilities: {np.sum(output):.6f}")
    
    # Test prediction
    predicted_class = pcnn.predict(test_image)
    vprint(f"\nPredicted class: {predicted_class}")
    
    # Test loss calculation
    true_class = 2
    loss = pcnn.calculate_loss(output, true_class)
    vprint(f"Loss for true class {true_class}: {loss:.4f}")
    
    # Get parameter count
    all_params = pcnn.get_all_parameters()
    vprint(f"\nTotal trainable parameters: {len(all_params)}")
    
    # Initialize hardware imperfections
    pcnn.initialize_hardware_imperfections(crosstalk_factor=0.1)
    
    vprint("\n" + "=" * 70)
    vprint("✅ PCNN Core Testing Complete!")
    vprint("=" * 70)
