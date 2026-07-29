import numpy as np
from utils.numba_2048 import run_training_episodes
from constants import base_6_shapes, NUM_STAGES
import time

NUM_WEIGHTS = len(base_6_shapes) * 16777216
print("Compiling Numba functions (this might take a few seconds)...")
start = time.time()

v = np.zeros((NUM_STAGES, NUM_WEIGHTS), dtype=np.float64)
a = np.zeros((NUM_STAGES, NUM_WEIGHTS), dtype=np.float64)
u = np.zeros((NUM_STAGES, NUM_WEIGHTS), dtype=np.float64)

# dry run to trigger jit compilation
run_training_episodes(1, v, a, u, 0.5, False)
print(f"Compilation finished in {time.time() - start:.2f}s")

print("Running 10,000 episodes on 1 thread...")
start = time.time()
scores, best_boards = run_training_episodes(10000, v, a, u, 0.5, False)
elapsed = time.time() - start

print(f"Finished 10,000 episodes in {elapsed:.2f}s!")
print(f"Speed: {10000 / elapsed:.2f} episodes per second!")
print(f"Final average score (last 100): {np.mean(scores[-100:]):.2f}")