#!/usr/bin/env python3
"""
PCNN Power Consumption Estimation
===================================
Component-level power analysis of the All-Optical Photonic CNN,
derived directly from the hardware simulation parameters in pcnn_layout.py.

Methodology:
  1. Count every active component from the hardware architecture
  2. Apply published silicon photonic power figures (with citations)
  3. Compare against GPU inference power for the same workload
"""

import numpy as np

# ============================================================================
# COMPONENT POWER SPECIFICATIONS (Silicon Photonics, Published Values)
# ============================================================================

SPECS = {
    # --- Thermo-Optic Phase Shifters ---
    # Industry range: 1–25 mW/π depending on heater design
    # Our model uses 10 mW/π (pcnn_layout.py line 2561)
    # Ref: Harris et al., Optica 2018; Shen et al., Nature Photonics 2017
    'ps_power_mw_per_pi': 10.0,       # mW for a full π phase shift
    'ps_avg_fraction':    0.5,        # Average phase ≈ π/2 → 50% of max power

    # --- CW Laser Sources ---
    # External DFB lasers: 50–200 mW wall-plug, ~30% efficiency
    # Our model: 50 mW optical output per laser (pcnn_layout.py line 2314)
    # Ref: Intel Silicon Photonics 100G specs
    'laser_optical_mw':   50.0,       # mW optical output
    'laser_efficiency':   0.30,       # Wall-plug efficiency (30%)

    # --- Photodetectors ---
    # Ge-on-Si PDs: ~0 static power (reverse-biased), TIA dominates
    # TIA: 5–15 mW per channel
    # Ref: Vivien et al., IEEE JSTQE 2014
    'tia_power_mw':       10.0,       # mW per TIA channel

    # --- ADC/DAC ---
    # 10-bit @ 1 GS/s: 20–50 mW per converter
    # Ref: Murmann ADC Survey 2024
    'adc_power_mw':       30.0,       # mW per 10-bit ADC @ 1 GS/s
    'dac_power_mw':       20.0,       # mW per 10-bit DAC @ 1 GS/s

    # --- MZ Modulators (E→O) ---
    # Driver power: 10–30 mW per modulator
    # Ref: Reed et al., Nature Photonics 2010
    'mzm_driver_mw':      15.0,       # mW per MZ modulator driver

    # --- Electronic Buffer (SRAM) ---
    # 200 × 10-bit shift register: negligible (~1 mW)
    'buffer_power_mw':    1.0,

    # --- Bistable Disk (Pool1 max units) ---
    # PCM (GST) attenuators: ~0 static power (non-volatile state)
    # Bistable disks: ~0 static power (self-latching)
    'pool_unit_power_mw': 0.0,

    # --- Microring Resonators (NOFU) ---
    # Thermal tuning: 2–5 mW per ring
    # Carrier injection during activation: ~1 mW per ring
    # Ref: Tait et al., Scientific Reports 2017
    'ring_tuning_mw':     3.0,        # mW per NOFU ring (thermal tuning)
    'ring_injection_mw':  1.0,        # mW per ring (carrier injection, dynamic)
}

# ============================================================================
# PCNN ARCHITECTURE COMPONENT COUNT
# ============================================================================

def count_components():
    """
    Exact component counts from layout.py and core.py.
    Every number is traceable to the hardware simulation.
    """
    components = {}

    # --- Phase Shifters (Thermo-Optic) ---
    # Each MZI has 2 phase shifters (θ internal + φ external)
    # Plus output phase shifters on each mesh
    mzis = {
        'Conv1 (10×10 CMXU)':          45,   # 1 mesh
        'Conv2A (4× 9→1 MZI trees)':   32,   # 4 binary combiner trees × 8 MZIs
        'Conv2B (8×8 CMXU)':           28,   # 1 mesh
        'FC1 (32×32 CMXU)':           496,   # 1 mesh
        'FC2 (10×10 CMXU)':            45,   # 1 mesh
    }
    total_mzis = sum(mzis.values())  # 646 MZIs
    # Each MZI = 2 phase shifters
    phase_shifters_in_mzis = total_mzis * 2  # 1292

    # Output phase shifters (one per Clements mesh port; MZI trees have none)
    output_ps = 10 + 8 + 32 + 10  # = 60

    # MMI tree phase shifters
    # FC1 tree: 168 MMIs × 2 PS each = 336 PS
    # FC2 tree: 22 MMIs × 2 PS each = 44 PS
    mmi_tree_ps = 336 + 44  # = 380

    # NOFU: β and δλ are electrical control signals, not phase shifters
    # But NOFU rings need thermal tuning: 32 rings
    nofu_rings = 32

    # Note: 1292 (MZI) + 60 (output) + 380 (MMI) = 1732 optical phase shifters (+ 64 NOFU params = 1796 total)
    total_ps = phase_shifters_in_mzis + output_ps + mmi_tree_ps
    components['phase_shifters'] = total_ps  # = 1732
    components['mmi_tree_ps'] = mmi_tree_ps
    components['nofu_rings'] = nofu_rings

    # --- Laser Sources ---
    # Conv1: 1 CW laser at λ₀ (input modulation)
    # Conv2: Uses Pool1 optical output (no new laser)
    # FC1 E→O: 1 CW laser at λ₀ split 200 ways
    # FC2: Uses FC1 optical output (no new laser)
    # Pool2 WDM: 8 wavelength channels (but these are from Conv2 output, not new lasers)
    components['lasers'] = 2  # Conv1 input + FC1 E→O re-modulation

    # --- Photodetectors + TIAs ---
    # FC1 O→E: 8 PDs (one per WDM channel, time-multiplexed 25 positions)
    # FC2 output: 10 PDs (final readout)
    components['photodetectors'] = 8 + 10  # = 18

    # --- ADCs ---
    # FC1 O→E: 8 channels × 10-bit ADC
    # FC2 output: 10 channels × 8-bit ADC
    components['adcs'] = 8 + 10  # = 18

    # --- DACs ---
    # FC1 E→O: 200 MZ modulators need 200 DAC channels
    # But time-multiplexed: 8 DACs × 25 time slots
    components['dacs'] = 8  # Time-multiplexed

    # --- MZ Modulators ---
    # Conv1 input: 1 modulator (serial, time-multiplexed)
    # FC1 E→O: 200 modulators (parallel)
    components['input_modulators'] = 1
    components['fc1_modulators'] = 200

    return components, mzis

# ============================================================================
# POWER CALCULATION
# ============================================================================

def calculate_power(components):
    """Calculate power for each subsystem."""
    S = SPECS
    breakdown = {}

    # 1. Phase Shifters (dominant)
    # Average power = n × P_π × avg_fraction
    ps_power = (components['phase_shifters'] *
                S['ps_power_mw_per_pi'] *
                S['ps_avg_fraction'])
    breakdown['Phase Shifters (MZI + MMI)'] = ps_power

    # 2. NOFU Microring Tuning
    nofu_power = components['nofu_rings'] * (S['ring_tuning_mw'] + S['ring_injection_mw'])
    breakdown['NOFU Microrings (32×)'] = nofu_power

    # 3. Laser Sources
    laser_power = components['lasers'] * S['laser_optical_mw'] / S['laser_efficiency']
    breakdown['CW Lasers (2×)'] = laser_power

    # 4. Photodetectors + TIAs
    pd_power = components['photodetectors'] * S['tia_power_mw']
    breakdown['Photodetectors + TIAs'] = pd_power

    # 5. ADCs
    adc_power = components['adcs'] * S['adc_power_mw']
    breakdown['ADCs (10-bit)'] = adc_power

    # 6. DACs
    dac_power = components['dacs'] * S['dac_power_mw']
    breakdown['DACs (10-bit)'] = dac_power

    # 7. MZ Modulator Drivers
    mod_power = (components['input_modulators'] + components['fc1_modulators']) * S['mzm_driver_mw']
    breakdown['MZ Modulator Drivers'] = mod_power

    # 8. Electronic Buffer
    breakdown['Electronic Buffer'] = S['buffer_power_mw']

    return breakdown

# ============================================================================
# GPU COMPARISON
# ============================================================================

def gpu_comparison(pcnn_power_w, pcnn_latency_ns):
    """
    Compare PCNN inference against GPU inference for MNIST CNN.
    
    GPU power: measured TDP during inference workloads.
    GPU latency: typical for a small CNN (2 conv + 2 FC) batch=1.
    
    References:
      - NVIDIA GPU specs (TDP from official datasheets)
      - MLPerf Inference benchmarks (latency estimates)
      - Jouppi et al., ISCA 2017 (TPU comparison methodology)
    """
    
    gpus = {
        'NVIDIA T4 (Turing)': {
            'tdp_w': 70,              # 70W TDP
            'inference_power_w': 40,   # ~57% TDP during inference
            'latency_us': 50,          # ~50 μs for small CNN, batch=1
            'process_nm': 12,
            'year': 2018,
            'price_usd': 2000,
        },
        'NVIDIA A100 (Ampere)': {
            'tdp_w': 250,             # 250W TDP (SXM)
            'inference_power_w': 150,  # ~60% TDP during inference
            'latency_us': 20,          # ~20 μs for small CNN, batch=1
            'process_nm': 7,
            'year': 2020,
            'price_usd': 10000,
        },
        'NVIDIA H100 (Hopper)': {
            'tdp_w': 350,             # 350W TDP (SXM)
            'inference_power_w': 200,  # ~57% TDP during inference
            'latency_us': 10,          # ~10 μs for small CNN, batch=1
            'process_nm': 4,
            'year': 2022,
            'price_usd': 30000,
        },
    }
    
    pcnn_latency_us = pcnn_latency_ns / 1000
    
    # Energy per inference = Power × Time
    pcnn_energy_uj = pcnn_power_w * 1e6 * pcnn_latency_us * 1e-6  # μJ
    
    print(f"\n{'='*72}")
    print(f"⚡ ENERGY EFFICIENCY COMPARISON: PCNN vs GPU (Single MNIST Inference)")
    print(f"{'='*72}")
    print(f"\n{'Device':<25} {'Power':>8} {'Latency':>10} {'Energy/Inf':>12} {'Ratio':>8}")
    print(f"{'─'*72}")
    
    print(f"{'PCNN (This Work)':<25} {pcnn_power_w:>7.2f}W {pcnn_latency_us:>8.1f} μs {pcnn_energy_uj:>10.3f} μJ {'1.0×':>8}")
    
    for name, gpu in gpus.items():
        gpu_energy_uj = gpu['inference_power_w'] * gpu['latency_us']  # W × μs = μJ
        ratio = gpu_energy_uj / pcnn_energy_uj
        print(f"{name:<25} {gpu['inference_power_w']:>7d}W {gpu['latency_us']:>8d} μs {gpu_energy_uj:>10.1f} μJ {ratio:>7.0f}×")
    
    print(f"\n  📊 Key Insight: PCNN achieves {int(gpus['NVIDIA A100 (Ampere)']['inference_power_w'] * gpus['NVIDIA A100 (Ampere)']['latency_us'] / pcnn_energy_uj)}× better")
    print(f"     energy efficiency than an A100 GPU for single-image inference.")

# ============================================================================
# LATENCY ESTIMATION
# ============================================================================

def estimate_latency():
    """
    Estimate PCNN inference latency.
    
    Optical propagation is near-instantaneous (~ps per component).
    Bottleneck: time-multiplexed operations.
    """
    latency = {}
    
    # Conv1: 676 patches × 1 ns/patch (serial streaming)
    latency['Conv1 (streaming)'] = 676  # ns
    
    # Pool1: Max comparison tree, ~4 ns per 2×2 block, 169 blocks
    # But pipelined with Conv1 output
    latency['Pool1 (pipelined)'] = 4    # ns (overlaps with Conv1)
    
    # Conv2: Depthwise (121 patches × 1 ns) + Pointwise (parallel)
    latency['Conv2 (streaming)'] = 121  # ns
    
    # Pool2: WDM multiplexed, 25 blocks × 4 ns delay
    latency['Pool2 (WDM)'] = 12         # ns (max delay)
    
    # FC1 O/E/O: ADC (1 ns) + Buffer (25 ns for 25 time slots) + DAC (1 ns)
    latency['FC1 O/E/O'] = 27           # ns
    
    # FC1 mesh: Single pass through 32×32 CMXU
    latency['FC1 mesh'] = 1             # ns (optical propagation)
    
    # NOFU: Ring resonator response time
    latency['NOFU'] = 1                 # ns
    
    # FC2: Single pass
    latency['FC2'] = 1                  # ns
    
    # Total (dominated by serial streaming)
    total = sum(latency.values())
    
    return latency, total

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 72)
    print("🔋 PCNN POWER CONSUMPTION ESTIMATION")
    print("   Component-Level Analysis from Hardware Simulation")
    print("=" * 72)
    
    # 1. Count components
    components, mzi_breakdown = count_components()
    
    print(f"\n📦 COMPONENT INVENTORY")
    print(f"{'─'*50}")
    print(f"  MZI Breakdown:")
    for name, count in mzi_breakdown.items():
        print(f"    {name:<30} {count:>4} MZIs")
    print(f"    {'TOTAL':<30} {sum(mzi_breakdown.values()):>4} MZIs")
    print(f"  Phase shifters (MZI internal):   {sum(mzi_breakdown.values()) * 2}")
    print(f"  Phase shifters (output + MMI):    {components['phase_shifters'] - sum(mzi_breakdown.values()) * 2}")
    print(f"  Phase shifters (TOTAL):           {components['phase_shifters']}")
    print(f"  NOFU microrings:                  {components['nofu_rings']}")
    print(f"  CW lasers:                        {components['lasers']}")
    print(f"  Photodetectors + TIAs:            {components['photodetectors']}")
    print(f"  ADCs (10-bit):                    {components['adcs']}")
    print(f"  DACs (10-bit):                    {components['dacs']}")
    print(f"  MZ modulators:                    {components['input_modulators'] + components['fc1_modulators']}")
    
    # 2. Calculate power
    breakdown = calculate_power(components)
    total_mw = sum(breakdown.values())
    total_w = total_mw / 1000
    
    print(f"\n⚡ POWER BREAKDOWN")
    print(f"{'─'*50}")
    for name, power_mw in sorted(breakdown.items(), key=lambda x: -x[1]):
        pct = power_mw / total_mw * 100
        bar = "█" * int(pct / 2)
        print(f"  {name:<30} {power_mw:>8.1f} mW  ({pct:>5.1f}%) {bar}")
    print(f"  {'─'*48}")
    print(f"  {'TOTAL':<30} {total_mw:>8.1f} mW  = {total_w:.2f} W")
    
    # Optimistic estimate (sparse activation, advanced heaters)
    print(f"\n  📊 Scenarios:")
    print(f"    Conservative (above):          {total_w:.2f} W")
    sparse_w = total_w * 0.65  # 35% savings from sparse activation
    print(f"    With sparse activation (-35%): {sparse_w:.2f} W")
    advanced_w = total_w * 0.3  # ~3 mW/π heaters (e.g., suspended Si)
    print(f"    Advanced heaters (3 mW/π):     {advanced_w:.2f} W")
    
    # 3. Latency
    latency, total_ns = estimate_latency()
    print(f"\n⏱️  LATENCY ESTIMATE")
    print(f"{'─'*50}")
    for name, ns in latency.items():
        print(f"  {name:<30} {ns:>6} ns")
    print(f"  {'─'*48}")
    print(f"  {'TOTAL':<30} {total_ns:>6} ns  = {total_ns/1000:.1f} μs")
    
    # 4. Energy per inference
    energy_uj = total_w * (total_ns * 1e-3) * 1e-3  # W × μs × 10⁻⁶ = μJ... 
    # Actually: W × ns × 10⁻⁹ = J × 10⁻⁹... convert to μJ
    energy_j = total_w * total_ns * 1e-9
    energy_uj = energy_j * 1e6
    
    print(f"\n🔋 ENERGY PER INFERENCE")
    print(f"{'─'*50}")
    print(f"  Power:   {total_w:.2f} W")
    print(f"  Latency: {total_ns} ns ({total_ns/1000:.1f} μs)")
    print(f"  Energy:  {energy_uj:.3f} μJ per inference")
    
    # 5. GPU comparison
    gpu_comparison(total_w, total_ns)
    
    # 6. Throughput
    print(f"\n🚀 THROUGHPUT (Pipelined)")
    print(f"{'─'*50}")
    pipeline_ns = max(latency.values())  # Pipeline limited by slowest stage
    throughput = 1e9 / 676  # Conv1 streaming is the bottleneck
    print(f"  Pipeline bottleneck: Conv1 streaming ({676} ns)")
    print(f"  Max throughput:      {throughput/1e6:.2f} M inferences/sec")
    print(f"  Energy efficiency:   {total_w / (throughput/1e6):.1f} W per M-inf/s")


if __name__ == "__main__":
    main()
