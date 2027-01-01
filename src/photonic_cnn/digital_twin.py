import torch
import torch.nn as nn
try:
    # pyrefly: ignore [missing-import]
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
except ImportError:
    # Mocking for local environment parity check
    class transforms: 
        @staticmethod
        def Compose(x): return x
        @staticmethod
        def ToTensor(): return None
        @staticmethod
        def Normalize(a, b): return None
    class DataLoader: pass
    datasets = type('obj', (object,), {'MNIST': None})

import argparse
import numpy as np
import time
import os
from typing import Optional, List, Tuple

# Use complex128 for high precision matching with pcnn_core.py
TORCH_COMPLEX = torch.complex128
TORCH_FLOAT = torch.float64

def _mzi_ideal_physics_torch(input_vector, theta, phi):
    """
    Differentiable MZI physics in PyTorch.
    
    matrix = i * exp(i*theta/2) * [ exp(i*phi)*sin(theta/2)  exp(i*phi)*cos(theta/2) ]
                                  [ cos(theta/2)           -sin(theta/2)          ]
    """
    half_theta = theta / 2.0
    c = torch.cos(half_theta)
    s = torch.sin(half_theta)
    
    common_phase = 1j * torch.exp(1j * half_theta)
    external_phi = torch.exp(1j * phi)
    
    # Construct 2x2 matrix
    # Row 1
    m00 = external_phi * s
    m01 = external_phi * c
    # Row 2
    m10 = c
    m11 = -s
    
    # Apply i * exp(i*theta/2)
    m00 = m00 * common_phase
    m01 = m01 * common_phase
    m10 = m10 * common_phase
    m11 = m11 * common_phase
    
    # Matrix multiply
    out0 = m00 * input_vector[0] + m01 * input_vector[1]
    out1 = m10 * input_vector[0] + m11 * input_vector[1]
    
    return torch.stack([out0, out1])

class MZIModule(nn.Module):
    """PyTorch module for a single MZI."""
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor(np.random.uniform(0, 2*np.pi), dtype=TORCH_FLOAT))
        self.phi = nn.Parameter(torch.tensor(np.random.uniform(0, 2*np.pi), dtype=TORCH_FLOAT))
        
    def forward(self, x):
        return _mzi_ideal_physics_torch(x, self.theta, self.phi)

class ClementsMesh(nn.Module):
    """
    Differentiable Clements Mesh (Rectangular CMXU).
    Matches RectangularCMXU in pcnn_layout.py.
    """
    def __init__(self, n_inputs: int, n_outputs: int, mesh_pattern: Optional[List[int]] = None):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.n_size = max(n_inputs, n_outputs)
        
        # Generate mesh pattern if not provided
        if mesh_pattern is None:
            self.mesh_pattern = self._generate_clements_pattern(self.n_size)
        else:
            self.mesh_pattern = mesh_pattern
            
        self.n_layers = len(self.mesh_pattern)
        self.n_mzis = sum(self.mesh_pattern)
        
        # Parameters (INTERLEAVED to match NumPy: [theta0, phi0, theta1, phi1, ...])
        self.mzi_params = nn.Parameter(torch.tensor(np.random.uniform(0, 2*np.pi, (self.n_mzis, 2)), dtype=TORCH_FLOAT))
        self.ext_phi = nn.Parameter(torch.tensor(np.random.uniform(0, 2*np.pi, self.n_size), dtype=TORCH_FLOAT))
        
    def _generate_clements_pattern(self, n: int) -> List[int]:
        pattern = []
        for i in range(2 * n - 3):
            if i % 2 == 0:
                pattern.append(n // 2)
            else:
                pattern.append((n - 1) // 2)
        return pattern

    def forward(self, x):
        # x is (batch, n_inputs) or (n_inputs,)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.size(0)
        
        # Pad inputs if needed for rectangular mesh
        if x.size(1) < self.n_size:
            padding = torch.zeros(batch_size, self.n_size - self.n_inputs, device=x.device, dtype=x.dtype)
            x_padded = torch.cat([x, padding], dim=1)
        else:
            x_padded = x
            
        # Use a list of waveguides to avoid in-place ops that break autograd
        # Each element is a (batch,) tensor
        waveguides = [x_padded[:, k] for k in range(self.n_size)]
        
        mzi_idx = 0
        for layer_idx, n_mzis_in_layer in enumerate(self.mesh_pattern):
            if layer_idx % 2 == 0:
                pairs = [(2*k, 2*k+1) for k in range(n_mzis_in_layer)]
            else:
                pairs = [(2*k+1, 2*k+2) for k in range(n_mzis_in_layer)]
                
            for i, j in pairs:
                s_i = waveguides[i]
                s_j = waveguides[j]
                
                theta = self.mzi_params[mzi_idx, 0]
                phi = self.mzi_params[mzi_idx, 1]
                
                half_theta = theta / 2.0
                c = torch.cos(half_theta)
                s = torch.sin(half_theta)
                common_phase = 1j * torch.exp(1j * half_theta)
                ext_p = torch.exp(1j * phi)
                
                # No in-place ops: create new tensors
                waveguides[i] = common_phase * ext_p * (s * s_i + c * s_j)
                waveguides[j] = common_phase * (c * s_i - s * s_j)
                
                mzi_idx += 1
                
        # Apply external phases
        ext_phases = torch.exp(1j * self.ext_phi)
        waveguides = [waveguides[k] * ext_phases[k] for k in range(self.n_size)]
        
        # Stack and truncate to n_outputs, return (batch, n_outputs)
        return torch.stack(waveguides[:self.n_outputs], dim=1)

class PhotonicNOFUModule(nn.Module):
    """
    Differentiable NOFU based on high-Q microring resonator.
    Matches nofu_activation_with_bias in pcnn_layout.py exactly.
    """
    def __init__(self, n_units: int = 32):
        super().__init__()
        self.n_units = n_units
        # Trainable parameters (θ and β)
        self.beta = nn.Parameter(torch.tensor(np.random.uniform(0.1, 0.5, n_units), dtype=TORCH_FLOAT))
        self.detuning = nn.Parameter(torch.tensor(np.random.normal(0, 0.05, n_units), dtype=TORCH_FLOAT))
        
        # Fixed device constants
        self.fsr_nm = 0.8
        self.kappa = 0.05
        self.R_pd = 0.6
        self.intrinsic_a = 0.981
        self.I_scale = 1.0
        
    def forward(self, b_in):
        # b_in: (batch, n_units) complex
        # Hardware explicitly restricts beta to [0.05, 0.95]
        beta = torch.clamp(self.beta, 0.05, 0.95)
        
        # 1. Input Tapping
        E_to_ring = torch.sqrt(torch.clamp(1.0 - beta, min=1e-6)).unsqueeze(0) * b_in
        P_to_ring = torch.abs(E_to_ring)**2
        
        # 2. Power Enhancement (High-Q)
        r = np.sqrt(1.0 - self.kappa)
        phi_initial = 2.0 * np.pi * (self.detuning / self.fsr_nm)
        
        # denom = 1 - a*r*exp(i*phi)
        denom_initial = 1.0 - self.intrinsic_a * r * torch.exp(1j * phi_initial)
        power_enhancement = self.kappa / (torch.abs(denom_initial)**2 + 1e-12)
        
        P_circ = P_to_ring * power_enhancement.unsqueeze(0)
        
        # 3. Calculate Nonlinearity (Carrier Injection)
        P_tap = beta.unsqueeze(0) * P_circ
        I_mA = 1000.0 * self.R_pd * (P_tap * self.I_scale)
        
        # Empirical fits from hardware Figure S3
        theta_nonlinear = -1.18 * (torch.pow(torch.clamp(I_mA, min=1e-6), 0.746))
        a_nonlinear = torch.exp(-0.08 * (torch.pow(torch.clamp(I_mA, min=1e-6), 0.611)))
        
        a_final = self.intrinsic_a * a_nonlinear
        phi_final = phi_initial.unsqueeze(0) + theta_nonlinear
        
        # 4. Ring Transfer Function (All-pass)
        exp_phi = torch.exp(1j * phi_final)
        num = r - a_final * exp_phi
        den = 1.0 - a_final * r * exp_phi
        t_ring = num / den
        
        # 5. Final Output
        return E_to_ring * t_ring

class OpticalPoolingModule(nn.Module):
    """Fixed-function 2x2 max pooling for optical signals."""
    def __init__(self, n_channels: int, feature_width: int):
        super().__init__()
        self.n_channels = n_channels
        self.feature_width = feature_width
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
    def forward(self, x):
        # x: (batch, n_patches, n_channels)
        batch_size = x.size(0)
        h = w = self.feature_width
        # Reshape to (batch, channels, h, w)
        x = x.view(batch_size, h, w, self.n_channels).permute(0, 3, 1, 2)
        # Apply max pool (on power)
        power = torch.abs(x)**2
        pooled_power = self.pool(power).to(TORCH_COMPLEX)
        # Return as (batch, n_new_patches, n_channels)
        new_h = h // 2
        return pooled_power.permute(0, 2, 3, 1).reshape(batch_size, -1, self.n_channels)

class WeightedMMIModule(nn.Module):
    """PyTorch version of Weighted 2x1 MMI."""
    def __init__(self):
        super().__init__()
        self.phi1 = nn.Parameter(torch.tensor(np.random.uniform(0, 2*np.pi), dtype=TORCH_FLOAT))
        self.phi2 = nn.Parameter(torch.tensor(np.random.uniform(0, 2*np.pi), dtype=TORCH_FLOAT))
        
    def forward(self, x1, x2):
        # E_out = (E1*exp(i*phi1) + E2*exp(i*phi2)) / sqrt(2)
        e1 = x1 * torch.exp(1j * self.phi1)
        e2 = x2 * torch.exp(1j * self.phi2)
        return (e1 + e2) / 1.4142135623730951 # np.sqrt(2)

class WeightedMMITreeModule(nn.Module):
    """PyTorch version of WeightedMMITree (200 -> 32)."""
    def __init__(self, n_inputs=200, n_outputs=32):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        
        # Level 1: 200 -> 100
        self.level1 = nn.ModuleList([WeightedMMIModule() for _ in range(100)])
        # Level 2: 100 -> 50
        self.level2 = nn.ModuleList([WeightedMMIModule() for _ in range(50)])
        # Level 3: 50 -> 32 (18 MMIs + 14 passthroughs)
        self.level3 = nn.ModuleList([WeightedMMIModule() for _ in range(18)])
        
    def forward(self, x):
        # x: (batch, 200) complex
        # Level 1
        l1_out = []
        for i in range(100):
            l1_out.append(self.level1[i](x[:, 2*i], x[:, 2*i+1]))
        l1_out = torch.stack(l1_out, dim=1) # (batch, 100)
        
        # Level 2
        l2_out = []
        for i in range(50):
            l2_out.append(self.level2[i](l1_out[:, 2*i], l1_out[:, 2*i+1]))
        l2_out = torch.stack(l2_out, dim=1) # (batch, 50)
        
        # Level 3
        l3_out = []
        for i in range(18):
            l3_out.append(self.level3[i](l2_out[:, 2*i], l2_out[:, 2*i+1]))
        # 14 passthroughs
        for i in range(14):
            l3_out.append(l2_out[:, 36+i])
            
        return torch.stack(l3_out, dim=1) # (batch, 32)

class MZITree9x1Module(nn.Module):
    """
    Differentiable 9-input, 1-output binary MZI combiner tree.
    Matches MZITree9x1 in pcnn_layout.py.
    
    Architecture (4 levels, 8 MZIs):
    Level 1 (4 MZIs): (x0,x1)->y0  (x2,x3)->y1  (x4,x5)->y2  (x6,x7)->y3
    Level 2 (2 MZIs): (y0,y1)->z0  (y2,y3)->z1
    Level 3 (1 MZI):  (z0,z1)->w0
    Level 4 (1 MZI):  (w0,x8)->output
    """
    N_MZIS = 8
    N_PARAMS = 16
    
    def __init__(self):
        super().__init__()
        # 8 MZIs, each with (theta, phi)
        self.mzi_params = nn.Parameter(
            torch.tensor(np.random.uniform(0, 2*np.pi, (self.N_MZIS, 2)), dtype=TORCH_FLOAT)
        )
    
    def _mzi_combine(self, a, b, mzi_idx):
        """Apply one MZI to two inputs, return top output."""
        theta = self.mzi_params[mzi_idx, 0]
        phi = self.mzi_params[mzi_idx, 1]
        
        half_theta = theta / 2.0
        c = torch.cos(half_theta)
        s = torch.sin(half_theta)
        common_phase = 1j * torch.exp(1j * half_theta)
        ext_p = torch.exp(1j * phi)
        
        # Top output of the MZI
        return common_phase * ext_p * (s * a + c * b)
    
    def forward(self, x):
        """
        Args:
            x: (batch, 9) complex tensor
        Returns:
            (batch,) complex tensor — single output per sample
        """
        # Level 1: 4 MZIs
        y0 = self._mzi_combine(x[:, 0], x[:, 1], 0)
        y1 = self._mzi_combine(x[:, 2], x[:, 3], 1)
        y2 = self._mzi_combine(x[:, 4], x[:, 5], 2)
        y3 = self._mzi_combine(x[:, 6], x[:, 7], 3)
        
        # Level 2: 2 MZIs
        z0 = self._mzi_combine(y0, y1, 4)
        z1 = self._mzi_combine(y2, y3, 5)
        
        # Level 3: 1 MZI
        w0 = self._mzi_combine(z0, z1, 6)
        
        # Level 4: 1 MZI — brings in the 9th input
        out = self._mzi_combine(w0, x[:, 8], 7)
        
        return out


class PhotonicPCNNPyTorch(nn.Module):
    """
    Complete PCNN implemented in PyTorch for differentiable training.
    Architecture matches pcnn_core.py EXACTLY.
    """
    def __init__(self, n_classes: int = 10):
        super().__init__()
        
        # Exact mesh patterns from hardware
        mesh_10x10 = [5, 4, 5, 4, 5, 4, 5, 4, 5, 4]
        mesh_8x8 = [4, 3, 4, 3, 4, 3, 4, 3]
        mesh_32x32 = [16, 15] * 16
        
        # Conv1: 1->4 filters, 3x3 kernel (10x10 CMXU)
        self.conv1_mesh = ClementsMesh(10, 10, mesh_pattern=mesh_10x10)
        
        # Conv2: Depthwise Separable
        # 2A: Depthwise (4 × 9→1 MZI binary trees, 16 params each)
        self.conv2a_trees = nn.ModuleList([MZITree9x1Module() for _ in range(4)])
        # 2B: Pointwise (8x8 CMXU, 4->8 channels)
        self.conv2b_mesh = ClementsMesh(8, 8, mesh_pattern=mesh_8x8)
        
        # FC1: 200 -> 32
        # 1. MMITree (200 -> 32)
        self.fc1_tree = WeightedMMITreeModule(200, 32)
        # 2. 32x32 CMXU
        self.fc1_mesh = ClementsMesh(32, 32, mesh_pattern=mesh_32x32)
        
        # NOFU: 32 units
        self.nofu = PhotonicNOFUModule(32)
        
        # FC2: 32 -> 10
        # MMI Tree (32 -> 10)
        self.fc2_tree = WeightedMMITreeModule_32_10()
        # 10x10 CMXU
        self.fc2_mesh = ClementsMesh(10, 10, mesh_pattern=mesh_10x10)
        
    def forward(self, x):
        # x: (batch, 1, 28, 28) or (batch, 28, 28) or (batch, 784)
        if x.dim() == 4:
            x = x.squeeze(1)  # (batch, 1, 28, 28) -> (batch, 28, 28)
        if x.dim() == 2 and x.size(1) == 784:
            x = x.view(-1, 28, 28)
        
        batch_size = x.size(0)
        
        if x.is_complex():
            e_in = x.to(torch.complex128).reshape(batch_size, 784)
        else:
            x_flat = x.reshape(batch_size, 784)
            # MODULATOR: I -> E (matches SerialOpticalModulator in pcnn_layout.py)
            # E = sqrt(I) for optical modulation
            e_in = torch.sqrt(torch.clamp(x_flat, min=1e-12)).to(torch.complex128)
        
        # Conv1 ----
        patches1 = self._extract_patches(e_in.reshape(batch_size, 28, 28), kernel_size=3) # (batch, 676, 9)
        # Pad to 10 for mesh
        patches1_pad = torch.cat([patches1, torch.zeros(batch_size, 676, 1, device=x.device, dtype=torch.complex128)], dim=2)
        conv1_out_all = self.conv1_mesh(patches1_pad.view(-1, 10)) # (batch*676, 10)
        conv1_out = conv1_out_all[:, :4].view(batch_size, 676, 4)
        
        # Pool1 ----
        pool1_out = self._optical_pooling_1(conv1_out, n_channels=4, feature_width=26) # (batch, 169, 4)
        
        # Conv2 Transition ----
        # Hardware uses intensity for Conv2 input according to pcnn_core.py
        pool1_intensity = torch.abs(pool1_out)**2
        
        # Conv2 ----
        # 2A: Depthwise (9→1 MZI binary trees, no padding needed)
        conv2a_results = []
        for ch in range(4):
            ch_data = pool1_intensity[:, :, ch]
            ch_patches = self._extract_patches(ch_data.reshape(batch_size, 13, 13), kernel_size=3) # (batch, 121, 9)
            ch_out = self.conv2a_trees[ch](ch_patches.reshape(-1, 9)) # (batch*121,) scalar output
            conv2a_results.append(ch_out.view(batch_size, 121, 1))
        conv2a_out = torch.cat(conv2a_results, dim=2)
        
        # 2B: Pointwise
        conv2b_pad = torch.cat([conv2a_out, torch.zeros(batch_size, 121, 4, device=x.device, dtype=torch.complex128)], dim=2)
        conv2_out = self.conv2b_mesh(conv2b_pad.view(-1, 8)).view(batch_size, 121, 8)
        
        # Pool2 ----
        pool2_out = self._optical_pooling_2(conv2_out, n_channels=8, feature_width=11) # (batch, 25, 8)
        
        # FC1 Interface (O/E/O Pipeline) ----
        fc1_input = self._fc1_interface_oeo(pool2_out) # (batch, 200) complex
        
        # FC1 ----
        fc1_tree_out = self.fc1_tree(fc1_input)
        fc1_out = self.fc1_mesh(fc1_tree_out) # (batch, 32)
        
        # NOFU ----
        nofu_out = self.nofu(fc1_out) # (batch, 32)
        
        # FC2 ----
        fc2_tree_out = self.fc2_tree(nofu_out.to(torch.complex128))
        logits = self.fc2_mesh(fc2_tree_out) # (batch, 10)
        
        # FINAL: Square magnitude (intensity) and Apply gain
        output_intensities = torch.abs(logits)**2
        # Hardware uses 1500x gain and strictly clips to [-15, 15] before softmax
        logits_scaled = torch.clamp(output_intensities * 1500.0, min=-15.0, max=15.0)
        
        # Loss criterion expects unnormalized logits, so skip softmax during training
        if self.training:
            return logits_scaled
            
        # Parity check and eval expect probabilities
        probs = torch.softmax(logits_scaled, dim=1)
        
        return probs

    def _extract_patches(self, x, kernel_size):
        # x: (batch, h, w)
        batch, h, w = x.shape
        unfold = nn.Unfold(kernel_size=(kernel_size, kernel_size), stride=1)
        # unfold expects (batch, channels, h, w)
        out = unfold(x.unsqueeze(1)) # (batch, kernel*kernel, n_patches)
        return out.transpose(1, 2) # (batch, n_patches, kernel*kernel)

    def _optical_pooling_1(self, x, n_channels, feature_width):
        """
        Hardware-accurate Pool1 (OpticalPoolingLayer).
        Includes 2.5dB structural loss (MaxUnits + WDM filter)
        and asymmetric delay line losses [0, 0.1, 2.6, 2.7] dB.
        """
        batch_size = x.size(0)
        out_width = feature_width // 2
        
        # Reshape to spatial: (batch, channels, H, W)
        x_spatial = x.view(batch_size, feature_width, feature_width, n_channels).permute(0, 3, 1, 2)
        
        # Hardware applies different loss to each pixel in the 2x2 window due to delay lines
        # Delays for W=26 are [0, 1, 26, 27] ns -> losses are [0, 0.1, 2.6, 2.7] dB
        # Raster order: (1,1)[bot-right] is 0dB, (1,0)[bot-left] is 0.1dB, 
        # (0,1)[top-right] is 2.6dB, (0,0)[top-left] is 2.7dB
        loss_db_window = torch.tensor([[2.7, 2.6], [0.1, 0.0]], device=x.device, dtype=torch.float64)
        amp_loss_window = 10 ** (-loss_db_window / 20.0) # (2, 2)
        
        # Apply window loss block-wise
        # Expand amp_loss_window to match (batch, channels, H, W)
        amp_loss_full = amp_loss_window.repeat(feature_width // 2, feature_width // 2)
        amp_loss_full = amp_loss_full.unsqueeze(0).unsqueeze(0) # (1, 1, H, W)
        
        # Apply delay losses to input
        x_delayed = x_spatial * amp_loss_full
        
        # Compute power for comparison
        power = torch.abs(x_delayed)**2
        
        # Get indices of max-power pixels
        _, indices = nn.functional.max_pool2d(power.float(), 2, 2, return_indices=True)
        
        # Gather original complex values (the already-delayed ones)
        x_delayed_flat = x_delayed.reshape(batch_size, n_channels, -1)
        indices_flat = indices.reshape(batch_size, n_channels, -1)
        pooled = torch.gather(x_delayed_flat, 2, indices_flat)
        
        # Structural loss: Max tree (2.0dB) + WDM Filter (0.5dB) = 2.5dB total
        structural_loss = 10 ** (-2.5 / 20.0)
        pooled = pooled * structural_loss
        
        return pooled.reshape(batch_size, n_channels, out_width, out_width).permute(0, 2, 3, 1).reshape(batch_size, -1, n_channels)

    def _optical_pooling_2(self, x, n_channels, feature_width):
        """
        Hardware-accurate Pool2 (PhotonicPoolingLayer2).
        Includes 2.0dB structural loss (AWG Combiner + AWG Demux)
        and asymmetric delay line losses [0, 0.1, 1.1, 1.2] dB.
        """
        batch_size = x.size(0)
        out_width = feature_width // 2
        
        x_spatial = x.view(batch_size, feature_width, feature_width, n_channels).permute(0, 3, 1, 2)
        
        # Delay lines for W=11 are [0, 1, 11, 12] ns -> losses are [0, 0.1, 1.1, 1.2] dB
        loss_db_window = torch.tensor([[1.2, 1.1], [0.1, 0.0]], device=x.device, dtype=torch.float64)
        amp_loss_window = 10 ** (-loss_db_window / 20.0)
        
        # Max pool out_width=5 means we only process 5*2=10 pixels in each dimension.
        # But the input x_spatial is 11x11.
        # We repeat the 2x2 pattern enough times to cover 12x12, then slice to 11x11
        amp_loss_full = amp_loss_window.repeat(feature_width // 2 + 1, feature_width // 2 + 1)
        amp_loss_full = amp_loss_full[:feature_width, :feature_width].unsqueeze(0).unsqueeze(0)
        
        x_delayed = x_spatial * amp_loss_full
        
        power = torch.abs(x_delayed)**2
        _, indices = nn.functional.max_pool2d(power.float(), 2, 2, return_indices=True)
        
        x_delayed_flat = x_delayed.reshape(batch_size, n_channels, -1)
        indices_flat = indices.reshape(batch_size, n_channels, -1)
        pooled = torch.gather(x_delayed_flat, 2, indices_flat)
        
        # Structural loss: AWG Combiner (1.0dB) + AWG Demux (1.0dB) = 2.0dB
        structural_loss = 10 ** (-2.0 / 20.0)
        pooled = pooled * structural_loss
        
        return pooled.reshape(batch_size, n_channels, out_width, out_width).permute(0, 2, 3, 1).reshape(batch_size, -1, n_channels)

    def _fc1_interface_oeo(self, pool2_out):
        """
        FC1 Interface (O/E/O Pipeline).
        Hardware: OEConversionArray -> ElectronicBuffer -> EOModulatorArray.
        1. O/E: I = |E|² * responsivity (1.0). Clip to [0, 1].
        2. Buffer: Reshape to flat (batch, 200).
        3. E/O: E = sqrt(I) * sqrt(P_mod). 
           P_mod = 50mW * 10^(-4dB/10) / 200 = 0.099527 mW.
        """
        batch_size = pool2_out.size(0)
        
        # 1. O/E Conversion: |E|² * responsivity
        pd_responsivity = 1.0
        intensities = torch.abs(pool2_out)**2 * pd_responsivity
        
        # Fixed reference normalisation and clipping.
        fixed_ref = 1.0
        normalized = torch.clamp(intensities / fixed_ref, min=0.0, max=1.0)
        
        # 2. Electronic Buffer
        # Hardware uses channel-interleaved layout:
        # Channel 1: positions 0-24, Channel 2: positions 25-49, etc.
        # normalized is (batch, 25, 8). We need (batch, 8, 25) before flattening.
        normalized_transposed = normalized.permute(0, 2, 1) # (batch, 8, 25)
        buffered_values = normalized_transposed.reshape(batch_size, 200)
        
        # 3. E/O Modulator Array
        # 50 mW laser, 8 splitter levels -> 4 dB loss. Divide by 200 modulators.
        splitter_loss_db = 4.0
        power_per_mod_mw = (50.0 * (10 ** (-splitter_loss_db / 10.0))) / 200.0
        
        # Output amplitude ≈ sqrt(value) * sqrt(P_mod)
        amplitudes = torch.sqrt(buffered_values) * np.sqrt(power_per_mod_mw)
        
        return amplitudes.to(torch.complex128)

    def get_all_params_count(self):
        return sum(p.numel() for p in self.parameters())

class WeightedMMITreeModule_32_10(nn.Module):
    """
    FC2 MMI Tree: 32 -> 10.
    Matches FC2MMITree in pcnn_layout.py exactly.
    """
    def __init__(self):
        super().__init__()
        # Level 1: 32 -> 16 (16 MMIs)
        self.level1 = nn.ModuleList([WeightedMMIModule() for _ in range(16)])
        # Level 2: 16 -> 10 (6 MMIs + 4 passthroughs)
        self.level2 = nn.ModuleList([WeightedMMIModule() for _ in range(6)])
        
    def forward(self, x):
        # x: (batch, 32) complex
        # Level 1: 16 MMIs
        l1_out = torch.stack([self.level1[i](x[:, 2*i], x[:, 2*i+1]) for i in range(16)], dim=1)
        
        # Level 2: 6 MMIs + 4 passthroughs
        l2_out = []
        for i in range(6):
            l2_out.append(self.level2[i](l1_out[:, 2*i], l1_out[:, 2*i+1]))
        for i in range(4):
            l2_out.append(l1_out[:, 12+i])
            
        return torch.stack(l2_out, dim=1) # (batch, 10)

def load_mnist_torch(batch_size=64):
    """Load MNIST as PyTorch DataLoaders.

    Loads from mnist_pcnn_10class.npz (already in the project directory).
    No torchvision required.

    The npz contains:
        X_train, X_test : float64 images in [0, 1], shape (N, 28, 28)
        y_train, y_test : int64 labels, shape (N,)

    Images are normalised to match torchvision's standard transform:
        pixel = (pixel - 0.1307) / 0.3081
    """
    from torch.utils.data import TensorDataset, DataLoader as TDL

    # Locate the pre-saved npz
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mnist_pcnn_10class.npz'),
        os.path.join(os.getcwd(), 'mnist_pcnn_10class.npz'),
    ]
    npz_path = next((p for p in candidates if os.path.exists(p)), None)

    if npz_path is not None:
        print(f"   [MNIST] Loading from {os.path.basename(npz_path)}")
        d = np.load(npz_path)
        # X_train/X_test: (N, 784) float32 in [0, 1]
        def to_tensor_norm(x):
            t = torch.from_numpy(x.astype(np.float32))
            if t.ndim == 2:               # (N, 784) → (N, 1, 28, 28)
                t = t.view(-1, 1, 28, 28)
            elif t.ndim == 3:             # (N, 28, 28) → (N, 1, 28, 28)
                t = t.unsqueeze(1)
            return (t - 0.1307) / 0.3081

        X_train = to_tensor_norm(d['X_train'])   # (60000, 1, 28, 28)
        y_train = torch.from_numpy(d['y_train'].astype(np.int64))
        X_test  = to_tensor_norm(d['X_test'])    # (10000, 1, 28, 28)
        y_test  = torch.from_numpy(d['y_test'].astype(np.int64))

        # Use all available CPU cores for parallel data loading (critical for GPU utilization)
        # Note: os is imported at module level, do NOT re-import here (causes UnboundLocalError)
        _nw = min(8, os.cpu_count() or 4)
        train_loader = TDL(TensorDataset(X_train, y_train),
                           batch_size=batch_size, shuffle=True,
                           num_workers=_nw, pin_memory=True, persistent_workers=True)
        test_loader  = TDL(TensorDataset(X_test, y_test),
                           batch_size=batch_size, shuffle=False,
                           num_workers=_nw, pin_memory=True, persistent_workers=True)
        return train_loader, test_loader

    # Fallback: use photonic_cnn.datasets.load_mnist_numpy (handles torchvision, sklearn, or IDX download)
    from .datasets import load_mnist_numpy

    X_train_np, y_train_np, X_test_np, y_test_np = load_mnist_numpy(download=True)
    X_train = (torch.from_numpy(X_train_np.astype(np.float32)).unsqueeze(1) - 0.1307) / 0.3081
    y_train = torch.from_numpy(y_train_np.astype(np.int64))
    X_test = (torch.from_numpy(X_test_np.astype(np.float32)).unsqueeze(1) - 0.1307) / 0.3081
    y_test = torch.from_numpy(y_test_np.astype(np.int64))
    return (
        TDL(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True),
        TDL(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False),
    )


def load_image_folder_torch(root_dir, batch_size=32, test_split=0.2, seed=42, invert=False):
    """Load a custom ``root/<class_name>/*.png`` dataset as PyTorch DataLoaders."""
    from torch.utils.data import TensorDataset, DataLoader as TDL
    from .datasets import load_image_folder

    images, labels, class_names = load_image_folder(root_dir, size=(28, 28), invert=invert)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(labels))
    images, labels = images[idx], labels[idx]
    split = max(1, int(len(labels) * (1.0 - test_split)))

    def _to_tensor(arr):
        t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(1)
        return (t - 0.1307) / 0.3081

    train_ds = TensorDataset(_to_tensor(images[:split]), torch.from_numpy(labels[:split]))
    test_ds = TensorDataset(_to_tensor(images[split:]), torch.from_numpy(labels[split:]))
    return (
        TDL(train_ds, batch_size=batch_size, shuffle=True),
        TDL(test_ds, batch_size=batch_size, shuffle=False),
        class_names,
    )



# ============================================================================
# NOISE-AUGMENTED PRE-TRAINING
# ============================================================================

class PhaseNoiseAugmentation:
    """
    Injects Gaussian phase noise into all MZI parameters during training.

    Rationale:
        Fabrication introduces random phase disorder on every MZI (σ ≈ 0.02 rad).
        Training with noise augmentation exposes the network to this during
        backpropagation, forcing it to find solutions that are robust to
        phase perturbations — similar to dropout for electronic networks.

    How it works:
        At each training step, for every parameter in the model that
        corresponds to an MZI phase (theta or phi), we add N(0, σ²) noise
        BEFORE the forward pass and restore afterwards. Gradients flow through
        the noisy parameters, so the optimizer naturally minimizes sensitivity.

    Usage:
        augmenter = PhaseNoiseAugmentation(sigma_theta=0.02, sigma_phi=0.05)
        with augmenter.inject(model):   # context manager
            outputs = model(inputs)     # forward pass uses noisy params
        # params restored automatically after 'with' block
    """

    def __init__(self, sigma_theta: float = 0.02, sigma_phi: float = 0.05):
        self.sigma_theta = sigma_theta
        self.sigma_phi   = sigma_phi
        self._backups = {}   # param_name → original data tensor

    def _inject_noise(self, model: 'nn.Module') -> None:
        """Add noise to all mzi_params and ext_phi in the model."""
        self._backups = {}
        for name, param in model.named_parameters():
            if 'mzi_params' in name:
                # mzi_params: shape (N, 2) — col 0 = theta, col 1 = phi
                self._backups[name] = param.data.clone()
                noise = torch.zeros_like(param.data)
                noise[:, 0] = torch.randn(param.size(0), dtype=param.dtype) * self.sigma_theta
                noise[:, 1] = torch.randn(param.size(0), dtype=param.dtype) * self.sigma_phi
                param.data = param.data + noise
            elif 'ext_phi' in name or 'phi1' in name or 'phi2' in name:
                # Scalar or 1-D phi parameters
                self._backups[name] = param.data.clone()
                noise = torch.randn_like(param.data) * self.sigma_phi
                param.data = param.data + noise

    def _restore(self, model: 'nn.Module') -> None:
        """Restore original (clean) parameters after noisy forward pass."""
        for name, param in model.named_parameters():
            if name in self._backups:
                param.data = self._backups[name]
        self._backups = {}

    class _NoisyContext:
        """Context manager returned by inject()."""
        def __init__(self, augmenter, model):
            self.augmenter = augmenter
            self.model = model
        def __enter__(self):
            self.augmenter._inject_noise(self.model)
            return self
        def __exit__(self, *args):
            self.augmenter._restore(self.model)

    def inject(self, model: 'nn.Module') -> '_NoisyContext':
        """Use as: `with augmenter.inject(model): output = model(x)`"""
        return self._NoisyContext(self, model)

def main(noise_augment: bool = True,
         sigma_theta: float = 0.02,
         sigma_phi:   float = 0.05,
         n_epochs:    int   = 100,
         batch_size:  int   = 32):
    """
    Train the PCNN digital twin, optionally with noise-augmented pre-training.

    Args:
        noise_augment : If True, inject Gaussian phase noise each training step
                        to produce fabrication-robust weights.
        sigma_theta   : Std-dev of theta noise (rad).  Default 0.02.
        sigma_phi     : Std-dev of phi noise   (rad).  Default 0.05.
        n_epochs      : Number of training epochs.
        batch_size    : Mini-batch size.
    """
    import sys, os, time as _time
    os.environ["PYTHONUNBUFFERED"] = "1"  # Force unbuffered output for live HPC logs

    def _log(msg):
        """Timestamped print that flushes immediately."""
        ts = _time.strftime("%H:%M:%S")
        print(f"[{ts}] {msg}", flush=True)

    _log("🚀 Initializing Differentiable Photonic PCNN...")
    model = PhotonicPCNNPyTorch()
    _log(f"   Total Trainable Phase Parameters: {model.get_all_params_count()}")

    # --- Noise augmentation setup ---
    augmenter = None
    if noise_augment:
        augmenter = PhaseNoiseAugmentation(sigma_theta=sigma_theta,
                                           sigma_phi=sigma_phi)
        _log(f"⚡ Noise-Augmented Pre-Training ENABLED")
        _log(f"   σ_theta = {sigma_theta} rad  |  σ_phi = {sigma_phi} rad")
        _log(f"   (Phase noise injected at every training step, restored for eval)")
    else:
        _log("📌 Standard pre-training (no noise augmentation)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    _log(f"Device: {device}")
    _log(f"Loading MNIST data with batch_size={batch_size}...")

    # Training setup
    train_loader, test_loader = load_mnist_torch(batch_size=batch_size)
    optimizer  = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-5
    )
    criterion  = nn.CrossEntropyLoss()

    best_acc        = 0
    epoch_losses    = []
    epoch_accs      = []
    epoch_train_accs = []

    _log(f"Starting Training ({n_epochs} epochs, device={device})...")
    _log("-" * 60)
    for epoch in range(n_epochs):
        model.train()
        total_loss    = 0
        correct_train = 0
        total_train   = 0
        n_batches     = 0

        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            # --- NOISE-AUGMENTED FORWARD PASS ---
            if augmenter is not None:
                with augmenter.inject(model):
                    outputs = model(images)
            else:
                outputs = model(images)

            loss = criterion(outputs, labels)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss    += loss.item()
            n_batches     += 1
            preds          = torch.argmax(outputs, dim=1)
            correct_train += (preds == labels).sum().item()
            total_train   += labels.size(0)

            if i % 200 == 0:
                _log(f"  Epoch {epoch+1}/{n_epochs}  batch {i}  loss={loss.item():.4f}")

        scheduler.step()

        avg_loss  = total_loss / n_batches
        train_acc = correct_train / total_train * 100
        epoch_losses.append(avg_loss)
        epoch_train_accs.append(train_acc)

        # Validation — always uses CLEAN (non-noisy) parameters
        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds   = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()

        acc = correct / 10000 * 100
        epoch_accs.append(acc)
        current_lr = scheduler.get_last_lr()[0]
        _log(f"Epoch {epoch+1:2d}/{n_epochs}  loss={avg_loss:.4f}  "
              f"train={train_acc:.2f}%  test={acc:.2f}%  lr={current_lr:.2e}")

        # Save best model
        if acc > best_acc:
            best_acc = acc
            # Save clean parameters (noise-free) — these transfer to hardware
            suffix = "_noiseaugmented" if noise_augment else ""
            pth_name = f"pcnn_pytorch_best{suffix}.pth"
            npz_name = f"pcnn_trained_phases{suffix}.npz"
            torch.save(model.state_dict(), pth_name)
            params = {n: p.detach().cpu().numpy()
                      for n, p in model.named_parameters()}
            np.savez(npz_name, **params)
            _log(f"   🎯 New best: {best_acc:.2f}% → saved {pth_name}")

        # Save training curves
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            epochs_range = list(range(1, len(epoch_losses) + 1))
            suffix = "_noiseaugmented" if noise_augment else ""

            fig1, ax1 = plt.subplots(figsize=(8, 5))
            ax1.plot(epochs_range, epoch_losses, 'o-', color='#e74c3c',
                     linewidth=2, markersize=4)
            ax1.set_xlabel('Epoch', fontsize=13)
            ax1.set_ylabel('Average Training Loss', fontsize=13)
            ax1.set_title(
                f'PCNN Training Loss{"  [Noise Augmented]" if noise_augment else ""}',
                fontsize=14, fontweight='bold'
            )
            ax1.grid(True, alpha=0.3)
            fig1.tight_layout()
            fig1.savefig(f'pcnn_loss_curve{suffix}.png', dpi=200)
            plt.close(fig1)

            fig2, ax2 = plt.subplots(figsize=(8, 5))
            ax2.plot(epochs_range, epoch_train_accs, 'o-', color='#3498db',
                     linewidth=2, markersize=4, label='Train')
            ax2.plot(epochs_range, epoch_accs, 's-', color='#2ecc71',
                     linewidth=2, markersize=4, label='Test')
            ax2.axhline(y=best_acc, color='#e67e22', linestyle='--', alpha=0.8,
                        label=f'Best: {best_acc:.2f}%')
            ax2.set_xlabel('Epoch', fontsize=13)
            ax2.set_ylabel('Accuracy (%)', fontsize=13)
            ax2.set_title(
                f'PCNN Accuracy{"  [Noise Augmented]" if noise_augment else ""}',
                fontsize=14, fontweight='bold'
            )
            ax2.legend(fontsize=11, loc='lower right')
            ax2.grid(True, alpha=0.3)
            fig2.tight_layout()
            fig2.savefig(f'pcnn_training_curve{suffix}.png', dpi=200)
            plt.close(fig2)

            print(f"      📊 Curves saved.")
        except ImportError:
            pass


def cli_main():
    parser = argparse.ArgumentParser(
        description='Train PCNN differentiable digital twin (ex-situ pre-training).'
    )
    parser.add_argument(
        '--noise-augment', action='store_true', default=True,
        help='Enable phase noise augmentation during training (default: True)'
    )
    parser.add_argument(
        '--no-noise-augment', dest='noise_augment', action='store_false',
        help='Disable phase noise augmentation (train clean).'
    )
    parser.add_argument(
        '--sigma-theta', type=float, default=0.02,
        help='Std-dev of theta phase noise (rad) for noise augmentation (default: 0.02)'
    )
    parser.add_argument(
        '--sigma-phi', type=float, default=0.05,
        help='Std-dev of phi phase noise (rad) for noise augmentation (default: 0.05)'
    )
    parser.add_argument(
        '--epochs', type=int, default=50,
        help='Number of training epochs (default: 50)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=32,
        help='Training mini-batch size (default: 32)'
    )
    args = parser.parse_args()
    main(
        noise_augment=args.noise_augment,
        sigma_theta=args.sigma_theta,
        sigma_phi=args.sigma_phi,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    cli_main()

