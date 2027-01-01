# Early Exploratory GDSFactory Prototype

> **Transparency note:** These files are an **early exploratory PCell prototype** created with `gdsfactory`/`kfactory` to study basic photonic primitives (`waveguide`, `directional_coupler`, `phase_shifter`, `mzi`, `microring`, and splitter cells).
>
> **They are NOT a DRC/LVS-signed-off, foundry-PDK, or tape-out-ready chip layout.** In particular, `cmxu_6x6` and `build_full_onn` inside `ficonn_layout_gdsfactory.py` contain placeholder comments and simplified routing approximations.

## Files

- `ficonn_layout_gdsfactory.py` — Parametric GDSFactory cell definitions for straight waveguides, directional couplers, heater phase shifters, MZIs, photodetectors, and placeholder higher-level blocks.
- `full_onn.gds` — Exported GDSII snapshot (159 KB) containing generated waveguide, coupler, ring-coupler, and MZI cells.

To explore the Python script locally, install the optional extra:

```bash
pip install "photonic-cnn[gds]"
```

