"""Run all 4 experiments on Split-MNIST, Permuted-MNIST, and Split-CIFAR-10."""
import os
import time
import torch

# Fix global seed at import time
import random, numpy as np
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

from experiments import exp1, exp2, exp3, exp4

if __name__ == "__main__":
    os.makedirs("./results", exist_ok=True)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device_str}")

    start = time.time()

    t0 = time.time()
    exp1()
    print(f"  [Exp 1 done in {time.time()-t0:.1f}s]")

    t0 = time.time()
    exp2()
    print(f"  [Exp 2 done in {time.time()-t0:.1f}s]")

    t0 = time.time()
    exp3()
    print(f"  [Exp 3 done in {time.time()-t0:.1f}s]")

    t0 = time.time()
    exp4()
    print(f"  [Exp 4 done in {time.time()-t0:.1f}s]")

    print(f"\nAll experiments complete. Total time: {time.time()-start:.1f}s")
    print("Plots and JSON saved to ./results/  (prefixed by dataset tag)")
