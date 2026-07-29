import random
import threading
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import multiprocessing as mp
import ctypes
import json
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
from utils.game_utils import board_to_log2
from envs.FastSGAI_2048 import FastSGAI_2048
from constants import base_6_shapes, PATTERNS_6, pattern_to_shape, NUM_WEIGHTS, NUM_STAGES
from utils.numba_2048 import run_training_episodes

# hyperparams
LAMBDA = 0.5
GAMMA = 1.0

SAVE_INTERVAL = 1000        # set to 0 to disable

MODEL_FILE = "models/compiled/2048_ntuple_weights0.npz"

# create shared memory arrays in RAM — TCL needs 3 parallel arrays
shared_values = None
shared_accum  = None
shared_updvu  = None
TABLE_VALUES = None
TABLE_ACCUM  = None
TABLE_UPDVU  = None
TINY = np.finfo(np.float64).tiny

worker_values = None
worker_accum  = None
worker_updvu  = None

def init_worker(sh_val, sh_acc, sh_upd):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    global worker_values, worker_accum, worker_updvu
    
    # reshape arrays into 2D [num_stages, NUM_WEIGHTS]
    worker_values = np.frombuffer(sh_val, dtype=np.float64).reshape((NUM_STAGES, NUM_WEIGHTS))
    worker_accum  = np.frombuffer(sh_acc, dtype=np.float64).reshape((NUM_STAGES, NUM_WEIGHTS))
    worker_updvu  = np.frombuffer(sh_upd, dtype=np.float64).reshape((NUM_STAGES, NUM_WEIGHTS))

TOTAL_TUPLE_EVALS = len(PATTERNS_6)
SHAPE_OFFSETS = np.array([s * 16777216 for s in pattern_to_shape], dtype=np.int64)

_save_lock = threading.Lock()

def save_model(filepath=MODEL_FILE, blocking_save=False):
    """Saves TCL tables in a background thread to prevent blocking, 
    with an option to block if shutting down."""
    def _save_bg():
        with _save_lock:
            try:
                # Always prefer the main process TABLE variables if available, 
                # otherwise fallback to worker arrays.
                v = TABLE_VALUES if TABLE_VALUES is not None else worker_values
                a = TABLE_ACCUM if TABLE_ACCUM is not None else worker_accum
                u = TABLE_UPDVU if TABLE_UPDVU is not None else worker_updvu
                
                if v is not None:
                    os.makedirs(os.path.dirname(filepath), exist_ok=True)
                    temp_filepath = f"{filepath}.{os.getpid()}.tmp.npz"
                    np.savez(temp_filepath, values=v, accum=a, updvu=u)
                    os.replace(temp_filepath, filepath)
                    print(f"\n[Disk I/O] TCL model successfully saved to {filepath}", flush=True)
            except Exception as e:
                print(f"\n[Disk I/O Error] Failed to save model: {e}", flush=True)

    if blocking_save:
        _save_bg()
    else:
        # Non-daemon thread so it finishes writing even if main code wraps up soon
        t = threading.Thread(target=_save_bg, daemon=False)
        t.start()
        return t
def load_model(filepath=MODEL_FILE):
    """Loads tables from file."""
    global TABLE_VALUES, TABLE_ACCUM, TABLE_UPDVU
    if os.path.exists(filepath):
        try:
            data = np.load(filepath, allow_pickle=True)
            if "values" in data:
                vals = data["values"]
                accs = data["accum"]
                upds = data["updvu"]
                if vals.shape == TABLE_VALUES.shape:
                    TABLE_VALUES[:] = vals
                    TABLE_ACCUM[:]  = accs
                    TABLE_UPDVU[:]  = upds
                    print(f"Loaded TCL weights from {filepath}")
                    return True
                elif vals.size == TABLE_VALUES.size:
                    TABLE_VALUES[:] = vals.reshape(TABLE_VALUES.shape)
                    TABLE_ACCUM[:]  = accs.reshape(TABLE_ACCUM.shape)
                    TABLE_UPDVU[:]  = upds.reshape(TABLE_UPDVU.shape)
                    print(f"Loaded TCL weights (reshaped) from {filepath}")
                    return True
                elif vals.size == NUM_WEIGHTS:
                    for s in range(NUM_STAGES):
                        TABLE_VALUES[s] = vals.flatten()
                        TABLE_ACCUM[s]  = accs.flatten()
                        TABLE_UPDVU[s]  = upds.flatten()
                    print(f"Loaded legacy 1D TCL weights across all stages from {filepath}")
                    return True
                else:
                    print(f"Shape mismatch ({vals.shape} vs {TABLE_VALUES.shape}). Starting fresh.")
        except Exception as e:
            print(f"Failed to load: {e}")
    print(f"No valid weights found at {filepath}")
    return False

def value_heuristic_worker(board_log2):
    t6 = board_log2[PATTERNS_6]
    idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
    idx6 += SHAPE_OFFSETS
    return float(worker_values[idx6].sum())

def worker_train_batch(args):
    """
    Worker: plays episodes with Numba JIT engine.
    """
    worker_id, num_episodes, start_ep, total_episodes, log_queue = args
    local_scores = []
    best_local_score = 0
    
    chunk_size = 100
    num_chunks = num_episodes // chunk_size
    remainder = num_episodes % chunk_size
    
    for chunk in range(num_chunks + (1 if remainder else 0)):
        eps_to_run = chunk_size if chunk < num_chunks else remainder
        current_ep = start_ep + (chunk * chunk_size)
        
        # determine if we should use tc for this chunk
        use_tc = (current_ep >= int(total_episodes * 0.9))
        
        # run the numba jit compiled trraining loop
        scores, best_boards_64 = run_training_episodes(eps_to_run, worker_values, worker_accum, worker_updvu, LAMBDA, use_tc)
        
        local_scores.extend(scores.tolist())
        
        if worker_id == 0:
            recent_avg = np.mean(local_scores[-100:]) if len(local_scores) >= 100 else (np.mean(local_scores) if local_scores else 0)
            print(f"Worker 0 | Episode {current_ep:5d}/{total_episodes} | Recent Avg: {recent_avg:7.1f}", flush=True)
            if log_queue is not None:
                log_queue.put({"ep": current_ep, "avg_score": recent_avg, "score": scores[-1], "max_tile": 0})
        
        # periodic cp saving
        if worker_id == 0 and chunk > 0 and SAVE_INTERVAL > 0 and (chunk * chunk_size) % SAVE_INTERVAL == 0:
            save_model()
            
        max_chunk_score = np.max(scores)
        if max_chunk_score > best_local_score:
            best_local_score = max_chunk_score
            if log_queue is not None:
                boards_list = [[int(2**((b >> (i*4)) & 0xF)) if ((b >> (i*4)) & 0xF) > 0 else 0 for i in range(16)] for b in best_boards_64 if b != 0]
                log_queue.put({"type": "best_game", "score": int(max_chunk_score), "boards": boards_list})
                
    return local_scores



def main():
    global worker_values, worker_accum, worker_updvu
    global shared_values, shared_accum, shared_updvu
    global TABLE_VALUES, TABLE_ACCUM, TABLE_UPDVU

    shared_values = mp.RawArray(ctypes.c_double, NUM_STAGES * NUM_WEIGHTS)
    shared_accum  = mp.RawArray(ctypes.c_double, NUM_STAGES * NUM_WEIGHTS)
    shared_updvu  = mp.RawArray(ctypes.c_double, NUM_STAGES * NUM_WEIGHTS)

    TABLE_VALUES = np.frombuffer(shared_values, dtype=np.float64).reshape((NUM_STAGES, NUM_WEIGHTS))
    TABLE_ACCUM  = np.frombuffer(shared_accum,  dtype=np.float64).reshape((NUM_STAGES, NUM_WEIGHTS))
    TABLE_UPDVU  = np.frombuffer(shared_updvu,  dtype=np.float64).reshape((NUM_STAGES, NUM_WEIGHTS))

    TABLE_ACCUM[:] = TINY
    TABLE_UPDVU[:] = TINY
    TABLE_VALUES[:] = 5000.0

    load_model()
    worker_values = TABLE_VALUES
    worker_accum  = TABLE_ACCUM
    worker_updvu  = TABLE_UPDVU
    num_workers_est = min(32, mp.cpu_count()) # automatically use all available cpu cores
    total_episodes = 12_000_000
    num_episodes = total_episodes // num_workers_est
    all_scores = []
    
    m = mp.Manager()
    log_queue = m.Queue()
    args_list = [(i, num_episodes, i * num_episodes, total_episodes, log_queue) for i in range(num_workers_est)]
    
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter("runs/2048_compiled_fixed0")
    except ImportError:
        print("TensorBoard not available.")

    print("Starting parallel training")
    print(f"Total Episodes: {total_episodes:,} across {num_workers_est} CPU workers ({num_episodes:,} episodes each)\n")



    try:
        with mp.Pool(num_workers_est, initializer=init_worker, initargs=(shared_values, shared_accum, shared_updvu)) as pool:
            result_async = pool.map_async(worker_train_batch, args_list)
            global_best_score = 0
            
            while not result_async.ready():
                while not log_queue.empty():
                    data = log_queue.get()
                    if data.get("type") == "best_game":
                        if data["score"] > global_best_score:
                            global_best_score = data["score"]
                            with open("best_game_sequence.json", "w") as f:
                                json.dump({"score": data["score"], "boards": data.get("boards", [])}, f)
                    elif writer:
                        writer.add_scalar("Score/Episode", data.get("score", 0), data["ep"])
                        writer.add_scalar("Score/Recent_Avg_100", data["avg_score"], data["ep"])
                        if data.get("max_tile", 0) > 0:
                            writer.add_scalar("Max_Tile/Episode", data["max_tile"], data["ep"])
                result_async.wait(0.1)
                
            while not log_queue.empty():
                data = log_queue.get()
                if data.get("type") == "best_game":
                    if data["score"] > global_best_score:
                        global_best_score = data["score"]
                        with open("best_game_sequence.json", "w") as f:
                            json.dump({"score": data["score"], "boards": data.get("boards", [])}, f)
                elif writer:
                    writer.add_scalar("Score/Recent_Avg_100", data["avg_score"], data["ep"])
                    
            results = result_async.get()

        # average scores across workers and combine into one graph
        results_array = np.array([res for res in results if isinstance(res, list)])
        if len(results_array) > 0:
            avg_scores_per_step = results_array.mean(axis=0)
            all_scores = avg_scores_per_step.tolist()
            
            # compute overall max
            flat_scores = results_array.flatten()
            print(f"\nFinished {len(flat_scores):,} parallel episodes")
            print(f"Average Score: {np.mean(flat_scores):.1f}")
            print(f"Max Score: {np.max(flat_scores):,}")
        else:
            all_scores = []

    except KeyboardInterrupt:
        print("\n[Ctrl+C detected] Shutting down workers and saving model...")
        pool.terminate()
        pool.join()
        
    except Exception as e:
        print(e)

    finally:
        save_model(blocking_save=False)
        if writer:
            writer.close()
        if 'all_scores' in locals() and all_scores:
            x = range(len(all_scores))
            y = np.array(all_scores)

            window_size = 100

            y_smooth = pd.Series(y).rolling(window=window_size, min_periods=1).mean()
            plt.figure(figsize=(10, 6))
            plt.plot(x, y, alpha=0.25, color="gray", label="Raw Score")
            plt.plot(
                x,
                y_smooth,
                color="red",
                linewidth=2,
                label=f"{window_size}-Episode Moving Avg",
            )
            plt.xlabel("Episode")
            plt.ylabel("Score")
            plt.title("Score vs. Episode")
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.show()

if __name__ == "__main__":
    main()
    #train_with_expectimax(50, 2)
    save_model()