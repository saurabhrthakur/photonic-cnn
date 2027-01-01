"""
Transfer trained phase angles from PyTorch Digital Twin to Hardware PCNN.
Loads pcnn_trained_phases.npz and injects into pcnn_core.py PCNN instance,
then evaluates on MNIST test set.
"""
import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from .core import PCNN
from .datasets import load_mnist_numpy
from .weights import get_weight_path

def load_and_transfer(pcnn: PCNN, npz_path: str):
    """
    Transfer all 1796 trained phase angles from PyTorch npz into the hardware PCNN.
    
    Parameter mapping (PyTorch → Hardware):
        conv1_mesh.mzi_params (45,2) + ext_phi (10) → conv1.streaming_layers[0].cmxu
        conv2a_trees[i].mzi_params (8,2) → conv2.depthwise.mzi_trees[i]
        conv2b_mesh.mzi_params (28,2) + ext_phi (8) → conv2.pointwise.cmxu
        fc1_tree.level{1,2,3}[i].phi{1,2} → fc1_layer.mmi_tree
        fc1_mesh.mzi_params (496,2) + ext_phi (32) → fc1_layer.cmxu
        nofu.beta (32), nofu.detuning (32) → nofu_fc
        fc2_tree.level{1,2}[i].phi{1,2} → fc2.mmi_tree
        fc2_mesh.mzi_params (45,2) + ext_phi (10) → fc2.cmxu
    """
    d = np.load(npz_path)
    
    # === Helper: Mesh transfer ===
    def transfer_mesh(hw_cmxu, prefix):
        """Transfer mzi_params (n,2) + ext_phi to a RectangularCMXU."""
        mzi_params = d[f'{prefix}.mzi_params']  # (n_mzis, 2)
        ext_phi = d[f'{prefix}.ext_phi']        # (n_size,)
        # Hardware stores theta_internal as flat [θ0, φ0, θ1, φ1, ...]
        theta_internal = mzi_params.flatten()
        hw_cmxu.set_all_parameters(np.concatenate([theta_internal, ext_phi]))
    
    # === Helper: MMI tree transfer ===
    def transfer_mmi_tree(hw_tree, prefix, levels):
        """Transfer phi1/phi2 scalars to a WeightedMMITree or FC2MMITree."""
        params = []
        for level_name, n_mmis in levels:
            for i in range(n_mmis):
                phi1 = float(d[f'{prefix}.{level_name}.{i}.phi1'])
                phi2 = float(d[f'{prefix}.{level_name}.{i}.phi2'])
                params.extend([phi1, phi2])
        hw_tree.set_all_parameters(np.array(params))
    
    # ---- Conv1 (10x10 CMXU, 45 MZIs) ----
    transfer_mesh(pcnn.conv1.streaming_layers[0].cmxu, 'conv1_mesh')
    print(f"  ✅ Conv1: 100 params transferred")
    
    # ---- Conv2A Depthwise (4× 9→1 MZI Trees, 16 params each) ----
    for i in range(4):
        tree_params = d[f'conv2a_trees.{i}.mzi_params']  # (8, 2)
        pcnn.conv2.depthwise.mzi_trees[i].set_all_parameters(tree_params.flatten())
    print(f"  ✅ Conv2A: 64 params transferred (4× MZI trees)")
    
    # ---- Conv2B Pointwise (8x8 CMXU, 28 MZIs) ----
    transfer_mesh(pcnn.conv2.pointwise.cmxu, 'conv2b_mesh')
    print(f"  ✅ Conv2B: 64 params transferred")
    
    # ---- FC1 MMI Tree (200→32, 168 MMIs) ----
    transfer_mmi_tree(pcnn.fc1_layer.mmi_tree, 'fc1_tree', 
                      [('level1', 100), ('level2', 50), ('level3', 18)])
    print(f"  ✅ FC1 Tree: 336 params transferred")
    
    # ---- FC1 Mesh (32x32 CMXU, 496 MZIs) ----
    transfer_mesh(pcnn.fc1_layer.cmxu, 'fc1_mesh')
    print(f"  ✅ FC1 Mesh: 1024 params transferred")
    
    # ---- NOFU (32 beta + 32 detuning) ----
    # nofu_fc is lazy-initialised on first forward(); trigger it explicitly.
    if pcnn.nofu_fc is None:
        pcnn._initialize_fc2_layers()
    nofu_beta = d['nofu.beta']          # (32,)
    nofu_detuning = d['nofu.detuning']  # (32,)
    pcnn.nofu_fc.set_all_parameters(np.concatenate([nofu_beta, nofu_detuning]))
    print(f"  ✅ NOFU: 64 params transferred")
    
    # ---- FC2 MMI Tree (32→10, 22 MMIs) ----
    transfer_mmi_tree(pcnn.fc2.mmi_tree, 'fc2_tree',
                      [('level1', 16), ('level2', 6)])
    print(f"  ✅ FC2 Tree: 44 params transferred")
    
    # ---- FC2 Mesh (10x10 CMXU, 45 MZIs) ----
    transfer_mesh(pcnn.fc2.cmxu, 'fc2_mesh')
    print(f"  ✅ FC2 Mesh: 100 params transferred")
    
    total = 100 + 64 + 64 + 336 + 1024 + 64 + 44 + 100
    print(f"\n  📊 Total: {total} parameters transferred")
    return total


def evaluate_mnist(pcnn: PCNN, n_test: int = 10000):
    """Evaluate hardware PCNN on MNIST test set."""
    _, _, x_test, y_test = load_mnist_numpy()
    
    if n_test < len(x_test):
        x_test = x_test[:n_test]
        y_test = y_test[:n_test]
    
    correct = 0
    total = len(x_test)
    
    # Per-class tracking
    class_correct = np.zeros(10)
    class_total = np.zeros(10)
    confusion = np.zeros((10, 10), dtype=int)
    
    running_accs = []
    evaluate_steps = []
    
    print(f"\n🔬 Evaluating on {total} MNIST test images...")
    for i in range(total):
        img = x_test[i]
        label = y_test[i]
        
        probs = pcnn.forward(img)
        pred = np.argmax(probs)
        
        confusion[label][pred] += 1
        class_total[label] += 1
        if pred == label:
            correct += 1
            class_correct[label] += 1
        
        if (i + 1) % 100 == 0:
            acc_so_far = correct / (i + 1) * 100
            running_accs.append(acc_so_far)
            evaluate_steps.append(i + 1)
            
        if (i + 1) % 500 == 0:
            acc_so_far = correct / (i + 1) * 100
            print(f"   [{i+1}/{total}] Running accuracy: {acc_so_far:.2f}%")
    
    accuracy = correct / total * 100
    
    print(f"\n{'='*50}")
    print(f"📊 HARDWARE PCNN — MNIST Test Results")
    print(f"{'='*50}")
    print(f"Overall Accuracy: {accuracy:.2f}% ({correct}/{total})")
    print(f"\nPer-class accuracy:")
    for c in range(10):
        ca = class_correct[c] / max(class_total[c], 1) * 100
        print(f"  Digit {c}: {ca:.1f}% ({int(class_correct[c])}/{int(class_total[c])})")
    
    print(f"\nConfusion Matrix:")
    print("     " + " ".join(f"{c:4d}" for c in range(10)))
    for r in range(10):
        row = " ".join(f"{confusion[r][c]:4d}" for c in range(10))
        print(f"  {r}: {row}")
        
    # --- Save Evaluation Visualizations ---
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        # Figure 1: Running Accuracy
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(evaluate_steps, running_accs, 'b-', linewidth=2)
        ax1.set_xlabel('Images Evaluated', fontsize=12)
        ax1.set_ylabel('Running Accuracy (%)', fontsize=12)
        ax1.set_title(f'PCNN Hardware Running Test Accuracy (Final: {accuracy:.2f}%)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        fig1.tight_layout()
        fig1.savefig('pcnn_hardware_running_acc.png', dpi=200)
        plt.close(fig1)
        
        # Figure 2: Confusion Matrix Heatmap
        fig2, ax2 = plt.subplots(figsize=(8, 7))
        im = ax2.imshow(confusion, cmap='Blues', interpolation='nearest')
        for r in range(confusion.shape[0]):
            for c in range(confusion.shape[1]):
                val = int(confusion[r, c])
                ax2.text(c, r, str(val), ha='center', va='center',
                         color='white' if val > confusion.max() * 0.5 else 'black', fontsize=8)
        ax2.set_xticks(range(10))
        ax2.set_yticks(range(10))
        ax2.set_xlabel('Predicted Digit', fontsize=12, fontweight='bold')
        ax2.set_ylabel('True Digit', fontsize=12, fontweight='bold')
        ax2.set_title(f'PCNN Hardware Confusion Matrix (Acc: {accuracy:.2f}%)', fontsize=14, fontweight='bold')
        fig2.tight_layout()
        fig2.savefig('pcnn_hardware_confusion.png', dpi=200)
        plt.close(fig2)
        
        print("\n  📊 Visualizations saved: pcnn_hardware_running_acc.png, pcnn_hardware_confusion.png")
    except ImportError:
        print("\n  ⚠️  matplotlib not available. Skipping visual plots.")
        
    return accuracy


def crosstalk_sweep(pcnn: PCNN, n_test: int = 500):
    """Measure accuracy degradation across a range of crosstalk factors."""
    _, _, x_test, y_test = load_mnist_numpy()
    x_test = x_test[:n_test]
    y_test = y_test[:n_test]
    
    # Save original parameters
    original_params = pcnn.get_all_parameters().copy()
    
    factors = [0.0, 0.02, 0.05, 0.08, 0.10, 0.12]
    results = []
    
    print(f"\n{'='*60}")
    print(f"🌡️  Thermal Crosstalk Degradation Sweep ({n_test} images)")
    print(f"{'='*60}")
    
    for factor in factors:
        # Reset params to original trained values
        pcnn.set_all_parameters(original_params)
        
        # Enable crosstalk
        if factor > 0:
            pcnn.initialize_hardware_imperfections(crosstalk_factor=factor)
        else:
            pcnn.crosstalk_matrix = None
        
        correct = 0
        for i in range(n_test):
            probs = pcnn.forward(x_test[i])
            if np.argmax(probs) == y_test[i]:
                correct += 1
        
        acc = correct / n_test * 100
        results.append((factor, acc))
        bar = "█" * int(acc / 2) + "░" * (50 - int(acc / 2))
        print(f"  XT={factor:.2f}: {bar} {acc:.1f}%")
    
    # Summary
    ideal_acc = results[0][1]
    print(f"\n  📊 Summary:")
    print(f"  {'Factor':>8s} {'Accuracy':>10s} {'Drop':>8s}")
    print(f"  {'-'*30}")
    for factor, acc in results:
        drop = ideal_acc - acc
        print(f"  {factor:>8.2f} {acc:>9.1f}% {drop:>+7.1f}%")
    
    # Restore ideal state
    pcnn.crosstalk_matrix = None
    pcnn.set_all_parameters(original_params)
    
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Transfer PyTorch PCNN weights to hardware simulator and evaluate.')
    parser.add_argument('--weights', type=str, default='pretrained',
                        help='Checkpoint alias (pretrained, pretrained_noise_augmented) or path to .npz')
    parser.add_argument('--n-test', type=int, default=10000, help='Number of MNIST test images to evaluate')
    parser.add_argument('--sweep-n', type=int, default=500, help='Number of test images for crosstalk sweep (0 to skip)')
    args = parser.parse_args()

    print("=" * 60)
    print("🔄 Hardware Parameter Transfer: PyTorch → PCNN")
    print("=" * 60)

    if os.path.isfile(args.weights):
        npz_path = args.weights
    else:
        npz_path = str(get_weight_path(args.weights))

    print(f"\n📂 Using weights: {npz_path}")

    # 1. Initialize hardware PCNN
    print("\n1️⃣  Initializing Hardware PCNN...")
    pcnn = PCNN(n_classes=10)

    # 2. Transfer trained parameters
    print("\n2️⃣  Transferring trained parameters...")
    load_and_transfer(pcnn, npz_path)

    # 3. Evaluation on MNIST test images
    print(f"\n3️⃣  MNIST Evaluation ({args.n_test} images)...")
    accuracy = evaluate_mnist(pcnn, n_test=args.n_test)

    print(f"\n{'='*60}")
    if accuracy > 85:
        print(f"✅ SUCCESS: {accuracy:.2f}% — Transfer verified!")
    elif accuracy > 50:
        print(f"⚠️  PARTIAL: {accuracy:.2f}% — Some divergence")
    else:
        print(f"❌ FAILURE: {accuracy:.2f}% — Transfer error detected")
    print(f"{'='*60}")

    if args.sweep_n > 0:
        print(f"\n4️⃣  Crosstalk Degradation Sweep ({args.sweep_n} images)...")
        crosstalk_sweep(pcnn, n_test=args.sweep_n)


if __name__ == "__main__":
    main()
