"""Pure-NumPy unit tests for the photonic_cnn hardware simulator & benchmarks."""

from __future__ import annotations

import unittest

import numpy as np

from photonic_cnn import (
    AVAILABLE_WEIGHTS,
    MZITree9x1,
    NonIdealityConfig,
    PCNN,
    RectangularCMXU,
    apply_propagation_loss,
    create_crosstalk_matrix,
    get_weight_path,
    load_pretrained_pcnn,
    mzi_insertion_scale,
)
from photonic_cnn.benchmarks import build_unitary, fidelity, run_benchmark
from photonic_cnn.power import count_components


class TestPhotonicCNNCore(unittest.TestCase):
    def test_clements_mesh_unitarity(self):
        mesh = RectangularCMXU(10, 10, mesh_pattern=[5, 4, 5, 4, 5, 4, 5, 4, 5, 4])
        rng = np.random.default_rng(7)
        x = rng.normal(size=10) + 1j * rng.normal(size=10)
        y = mesh.forward(x)
        self.assertEqual(y.shape, (10,))
        self.assertAlmostEqual(np.linalg.norm(y), np.linalg.norm(x), places=10)

    def test_mzi_tree_9x1(self):
        tree = MZITree9x1()
        self.assertEqual(tree.N_MZIS, 8)
        self.assertEqual(len(tree.get_all_parameters()), 16)
        x = np.ones(9, dtype=complex)
        out = tree.forward(x)
        self.assertTrue(np.isfinite(out))

    def test_nonidealities_physics(self):
        E = np.ones(4, dtype=complex)
        E_att = apply_propagation_loss(E, length_mm=10.0, alpha_dB_per_cm=3.0)
        expected = 10.0 ** (-3.0 / 20.0)
        np.testing.assert_allclose(np.abs(E_att), expected, rtol=1e-12)

        scale = mzi_insertion_scale(0.2)
        self.assertAlmostEqual(scale, 10.0 ** (-0.2 / 20.0), places=12)

        xt = create_crosstalk_matrix(12, crosstalk_factor=0.1)
        self.assertEqual(xt.shape, (12, 12))
        np.testing.assert_allclose(np.diag(xt), 1.0, rtol=1e-12)

    def test_pcnn_param_and_mzi_counts(self):
        pcnn = PCNN(n_classes=10)
        pcnn._initialize_fc2_layers()
        params = pcnn.get_all_parameters()
        self.assertEqual(len(params), 1796)

        components, mzis = count_components()
        self.assertEqual(sum(mzis.values()), 646)
        self.assertEqual(components["phase_shifters"], 1732)
        self.assertEqual(components["nofu_rings"], 32)
        self.assertEqual(components["phase_shifters"] + components["nofu_rings"] * 2, len(params))

    def test_bundled_weights_exist_and_run(self):
        for alias in AVAILABLE_WEIGHTS:
            self.assertTrue(get_weight_path(alias).is_file())

        rng = np.random.default_rng(123)
        img = rng.uniform(0.0, 1.0, (28, 28))

        for alias in ("pretrained", "pretrained_noise_augmented", "finetuned"):
            pcnn = load_pretrained_pcnn(alias)
            probs = pcnn.forward(img)
            self.assertEqual(probs.shape, (10,))
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=10)

    def test_noisy_pcnn_forward(self):
        rng = np.random.default_rng(0)
        img = rng.uniform(0.0, 1.0, (28, 28))
        pcnn_ideal = load_pretrained_pcnn("pretrained")
        pcnn_noisy = load_pretrained_pcnn(
            "pretrained",
            nonideality_cfg=NonIdealityConfig.full(seed=42),
            crosstalk_factor=0.10,
        )
        p_ideal = pcnn_ideal.forward(img)
        p_noisy = pcnn_noisy.forward(img)
        self.assertAlmostEqual(float(p_noisy.sum()), 1.0, places=10)
        self.assertGreater(float(np.max(np.abs(p_ideal - p_noisy))), 0.0)

    def test_cmxu_fidelity_benchmark_smoke(self):
        rng = np.random.default_rng(42)
        th = rng.uniform(0, 2 * np.pi, 45)
        ph = rng.uniform(0, 2 * np.pi, 45)
        op = rng.uniform(0, 2 * np.pi, 10)
        U = build_unitary(th, ph, op, n=10)
        self.assertAlmostEqual(fidelity(U, U), 1.0, places=12)

        results = run_benchmark(n=10, n_trials=5, n_iter=20, verbose=False)
        self.assertEqual(results["ideal"].shape, (5,))
        self.assertAlmostEqual(float(results["ideal"].mean()), 1.0, places=12)
        self.assertGreater(float(results["corrected"].mean()), float(results["direct"].mean()))


if __name__ == "__main__":
    unittest.main()

