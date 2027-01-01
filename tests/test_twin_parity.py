"""Parity check: NumPy hardware simulator vs. PyTorch differentiable twin.

Updated to match the current Conv2A depthwise 9->1 MZI combiner trees
(``conv2a_trees`` / ``mzi_trees``). Skips cleanly when PyTorch is not installed.
"""

from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed (install photonic-cnn[torch])")
class TestTwinParity(unittest.TestCase):
    @staticmethod
    def _sync_mesh(torch_mesh, np_cmxu):
        p = np_cmxu.get_all_parameters()
        n_mzis = np_cmxu.n_mzis
        n_size = np_cmxu.n_size
        torch_mesh.mzi_params.data = torch.from_numpy(p[: n_mzis * 2].reshape(n_mzis, 2)).to(torch.float64)
        torch_mesh.ext_phi.data = torch.from_numpy(p[n_mzis * 2 : n_mzis * 2 + n_size]).to(torch.float64)

    @staticmethod
    def _sync_mmi_tree(torch_tree, np_tree):
        p = np_tree.get_all_parameters()
        idx = 0
        for level_name in ("level1", "level2", "level3"):
            level = getattr(torch_tree, level_name, None)
            if level is None:
                continue
            for mmi in level:
                mmi.phi1.data = torch.tensor(p[idx], dtype=torch.float64)
                mmi.phi2.data = torch.tensor(p[idx + 1], dtype=torch.float64)
                idx += 2

    def test_single_mzi_parity(self):
        from photonic_cnn.digital_twin import _mzi_ideal_physics_torch
        from photonic_cnn.layout import _mzi_ideal_physics

        rng = np.random.default_rng(0)
        for _ in range(10):
            inp = rng.normal(size=2) + 1j * rng.normal(size=2)
            theta = float(rng.uniform(0, 2 * np.pi))
            phi = float(rng.uniform(0, 2 * np.pi))
            out_np = _mzi_ideal_physics(inp, theta, phi)
            out_pt = _mzi_ideal_physics_torch(
                torch.from_numpy(inp),
                torch.tensor(theta, dtype=torch.float64),
                torch.tensor(phi, dtype=torch.float64),
            ).numpy()
            self.assertLess(np.max(np.abs(out_np - out_pt)), 1e-12)

    def test_clements_10x10_parity(self):
        from photonic_cnn.digital_twin import ClementsMesh
        from photonic_cnn.layout import RectangularCMXU

        pattern = [5, 4, 5, 4, 5, 4, 5, 4, 5, 4]
        np_mesh = RectangularCMXU(10, 10, mesh_pattern=pattern)
        pt_mesh = ClementsMesh(10, 10, mesh_pattern=pattern)
        self._sync_mesh(pt_mesh, np_mesh)

        rng = np.random.default_rng(1)
        for _ in range(5):
            inp = rng.normal(size=10) + 1j * rng.normal(size=10)
            out_np = np_mesh.forward(inp)
            with torch.no_grad():
                out_pt = pt_mesh(torch.from_numpy(inp).unsqueeze(0)).squeeze(0).numpy()
            self.assertLess(np.max(np.abs(out_np - out_pt)), 1e-12)

    def test_mzi_tree_9x1_parity(self):
        from photonic_cnn.digital_twin import MZITree9x1Module
        from photonic_cnn.layout import MZITree9x1

        np_tree = MZITree9x1()
        pt_tree = MZITree9x1Module()
        pt_tree.mzi_params.data = torch.from_numpy(
            np_tree.get_all_parameters().reshape(np_tree.N_MZIS, 2)
        ).to(torch.float64)

        rng = np.random.default_rng(2)
        inp = rng.normal(size=9) + 1j * rng.normal(size=9)
        out_np = np_tree.forward(inp)
        with torch.no_grad():
            out_pt = pt_tree(torch.from_numpy(inp).unsqueeze(0)).squeeze(0).numpy()
        self.assertLess(abs(out_np - out_pt), 1e-12)

    def test_full_pipeline_parity(self):
        from photonic_cnn.core import PCNN
        from photonic_cnn.digital_twin import PhotonicPCNNPyTorch

        pcnn_np = PCNN(n_classes=10)
        pcnn_pt = PhotonicPCNNPyTorch(n_classes=10)

        self._sync_mesh(pcnn_pt.conv1_mesh, pcnn_np.conv1.streaming_layers[0].cmxu)
        for i in range(4):
            tree_params = pcnn_np.conv2.depthwise.mzi_trees[i].get_all_parameters()
            pcnn_pt.conv2a_trees[i].mzi_params.data = torch.from_numpy(
                tree_params.reshape(8, 2)
            ).to(torch.float64)
        self._sync_mesh(pcnn_pt.conv2b_mesh, pcnn_np.conv2.pointwise.cmxu)
        self._sync_mmi_tree(pcnn_pt.fc1_tree, pcnn_np.fc1_layer.mmi_tree)
        self._sync_mesh(pcnn_pt.fc1_mesh, pcnn_np.fc1_layer.cmxu)

        pcnn_np._initialize_fc2_layers()
        nofu_params = pcnn_np.nofu_fc.get_all_parameters()
        pcnn_pt.nofu.beta.data = torch.from_numpy(nofu_params[:32]).to(torch.float64)
        pcnn_pt.nofu.detuning.data = torch.from_numpy(nofu_params[32:]).to(torch.float64)

        self._sync_mmi_tree(pcnn_pt.fc2_tree, pcnn_np.fc2.mmi_tree)
        self._sync_mesh(pcnn_pt.fc2_mesh, pcnn_np.fc2.cmxu)

        rng = np.random.default_rng(3)
        img = rng.uniform(0.1, 0.9, (28, 28))
        out_np = pcnn_np.forward(img)
        with torch.no_grad():
            pcnn_pt.eval()
            out_pt = pcnn_pt(torch.from_numpy(img).unsqueeze(0)).numpy()[0]

        self.assertLess(float(np.max(np.abs(out_np - out_pt))), 1e-6)


if __name__ == "__main__":
    unittest.main()

