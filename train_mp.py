import random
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
from utils.game_utils import simulate_fast_move, board_to_log2
from envs.FastSGAI_2048 import FastSGAI_2048
from constants import base_6_shapes

# hyperparams
LAMBDA = 0.5
GAMMA = 1.0

SAVE_INTERVAL = 1000        # set to 0 to disable

MODEL_FILE = "models/TC/2048_ntuple_weights_unoptimistic.npz"

def get_rotations_and_flips(tuple_indices):
    def idx_to_rc(i): return(i // 4, i % 4)
    def rc_to_idx(row, col): return row * 4 + col
    coords = [idx_to_rc(i) for i in tuple_indices]
    sym_tuples = []
    for rot in range(4):
        for flip in [False, True]:
            transformed = []
            for row, col in coords:
                if rot == 0: rot_r, rot_c = row, col            # 0
                elif rot == 1: rot_r, rot_c = col, 3-row        # 90 clockwise
                elif rot == 2: rot_r, rot_c, = 3-row, 3-col     # 180
                elif rot == 3: rot_r, rot_c = 3-col, row        # 270 clockwise
                if flip: rot_c = 3 - rot_c                  # horizontal reflection
                transformed.append(rc_to_idx(rot_r, rot_c))
            sym_tuples.append(tuple(transformed))
    return list(set(sym_tuples))

all_6_patterns = []
pattern_to_shape = []  # tracks which base shape index each pattern belongs to
for shape_idx, base in enumerate(base_6_shapes):
    syms = get_rotations_and_flips(base)
    for s in syms:
        all_6_patterns.append(s)
        pattern_to_shape.append(shape_idx)

PATTERNS_6 = np.array(all_6_patterns, dtype=np.int32)

# create shared memory arrays in RAM — TCL needs 3 parallel arrays
NUM_WEIGHTS = len(base_6_shapes) * 16777216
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
    worker_values = np.frombuffer(sh_val, dtype=np.float64)
    worker_accum  = np.frombuffer(sh_acc, dtype=np.float64)
    worker_updvu  = np.frombuffer(sh_upd, dtype=np.float64)

TOTAL_TUPLE_EVALS = len(PATTERNS_6)
SHAPE_OFFSETS = np.array([s * 16777216 for s in pattern_to_shape], dtype=np.int64)

def save_model(filepath=MODEL_FILE):
    """Saves TCL tables to a compressed numpy file."""
    v = worker_values if worker_values is not None else TABLE_VALUES
    a = worker_accum  if worker_accum  is not None else TABLE_ACCUM
    u = worker_updvu  if worker_updvu  is not None else TABLE_UPDVU
    if v is not None:
        temp_filepath = filepath + ".tmp.npz"
        np.savez(temp_filepath, values=v, accum=a, updvu=u)
        os.replace(temp_filepath, filepath)
        print(f"TCL model saved to {filepath}")

def load_model(filepath=MODEL_FILE):
    """Loads tables from file."""
    global TABLE_VALUES, TABLE_ACCUM, TABLE_UPDVU
    if os.path.exists(filepath):
        try:
            data = np.load(filepath, allow_pickle=True)
            if "values" in data and len(data["values"]) == NUM_WEIGHTS:
                TABLE_VALUES[:] = data["values"]
                TABLE_ACCUM[:]  = data["accum"]
                TABLE_UPDVU[:]  = data["updvu"]
                print(f"Loaded TCL weights from {filepath}")
                return True
            else:
                print(f"Shape mismatch. Starting fresh.")
        except Exception as e:
            print(f"Failed to load: {e}")
    print(f"No valid weights found at {filepath}")
    return False

def value_heuristic_worker(board_log2):
    t6 = board_log2[PATTERNS_6]
    idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
    idx6 += SHAPE_OFFSETS
    return float(worker_values[idx6].sum())

def play_greedy_move(board):  # 100% pure greedy policy
    best_score = -float('inf')
    best_action = None
    for action in [0, 1, 2, 3]:
        afterstate, reward = simulate_fast_move(board, action)
        if afterstate != board:  # check for legal move (no -10 reward)
            # was maximizing afterstate value. had no incentive to merge
            afterstate_log2 = board_to_log2(afterstate)
            value = reward + value_heuristic_worker(afterstate_log2)  # include merge reward in value calculation
            if value > best_score:
                best_score = value
                best_action = action
    return best_action if best_action is not None else 0  # 0 is falsy, use is not None

def e_greedy_select_move_worker(board, epsilon=0.1): # update to only make legal moves
    legal_actions = []
    for action in [0, 1, 2, 3]: # check all actions for legality
        afterstate, _ = simulate_fast_move(board, action)
        if afterstate != board: # if board changed after move
            legal_actions.append(action)
    if not legal_actions:
        return 0
    if random.random() < epsilon:
        return random.choice(legal_actions)
    else:
        return play_greedy_move(board)


def expectimax_chance_node(afterstate_raw: tuple, depth: int) -> float:
    empty_indices = [i for i, val in enumerate(afterstate_raw) if val == 0]

    # if no empty cells, game over
    if not empty_indices:
        return 0.0

    total_expected_value = 0.0
    num_empty = len(empty_indices)

    # loop over every empty cell
    for idx in empty_indices:
        # try spawning a '2' tile
        board_2 = list(afterstate_raw)
        board_2[idx] = 2
        board_2_tuple = tuple(board_2)

        # try spawning a '4' tile
        board_4 = list(afterstate_raw)
        board_4[idx] = 4
        board_4_tuple = tuple(board_4)

        # evaluate next player turn (MAX node)
        val_2 = expectimax_max_node(board_2_tuple, depth)
        val_4 = expectimax_max_node(board_4_tuple, depth)

        # add weigthed probability
        total_expected_value += (0.9 * val_2 + 0.1 * val_4) / num_empty

    return total_expected_value

def expectimax_max_node(raw_board: tuple, depth: int) -> float:
    """Finds maximum expected score across legal actions"""
    best_value = -float('inf')
    has_legal_move = False

    for action in [0, 1, 2, 3]:
        afterstate_raw, reward = simulate_fast_move(raw_board, action)
        if afterstate_raw != raw_board:
            has_legal_move = True

            if depth == 1:
                value = reward + value_heuristic_worker(board_to_log2(afterstate_raw))
            else:
                value = reward + expectimax_chance_node(afterstate_raw, depth - 1)

            if value > best_value:
                best_value = value

    return best_value if has_legal_move else 0.0

def play_expectimax_move(raw_board: tuple, depth: int = 2) -> int:
    """Selects the optimal action using N-ply expectimax Search"""
    best_score = -float('inf')
    best_action = 0

    for action in [0, 1, 2, 3]:
        afterstate_raw, reward = simulate_fast_move(raw_board, action)

        if afterstate_raw != raw_board:
            if depth == 1:
                value = reward + value_heuristic_worker(board_to_log2(afterstate_raw))
            else:
                value = reward + expectimax_chance_node(afterstate_raw, depth)

            if value > best_score:
                best_score = value
                best_action = action

    return best_action

def worker_train_batch(args):
    """
    Worker: plays episodes with greedy policy + TCL backward TD(lambda).
    """
    worker_id, num_episodes, start_ep, total_episodes, log_queue = args
    env = FastSGAI_2048()
    local_scores = []
    best_local_score = 0
    for ep in range(num_episodes):
        current_ep = start_ep + ep
        if worker_id == 0:
            recent_avg = np.mean(local_scores[-100:]) if len(local_scores) >= 100 else (np.mean(local_scores) if local_scores else 0)
            if ep % 100 == 0:
                print(f"Worker 0 | Episode {current_ep:5d}/{total_episodes} | Recent Avg: {recent_avg:7.1f}", flush=True)
                if log_queue is not None:
                    log_queue.put({"ep": current_ep, "avg_score": recent_avg, "score": env.total_score if local_scores else 0, "max_tile": max(env.board_tuple) if env.game_over else 0})
        # periodic cp saving
        if worker_id == 0 and ep > 0 and SAVE_INTERVAL > 0 and ep % SAVE_INTERVAL == 0:
            save_model()
        # compute phase
        use_tc = (ep >= int(num_episodes * 0.9))
        env.reset()
        history = []
        while not env.game_over:
            raw_board = env.board_tuple
            action = play_greedy_move(raw_board)
            curr_raw, reward = simulate_fast_move(raw_board, action)
            curr_log2 = board_to_log2(curr_raw)
            history.append((curr_log2, reward))
            env.step(action)
        # backward TD(lambda)
        z = 0.0
        r = 0.0
        v = 0.0
        for i in range(len(history) - 1, -1, -1):
            z = r + (LAMBDA * z + (1 - LAMBDA) * v)
            curr_log2, reward = history[i]
            r = reward
            t6 = curr_log2[PATTERNS_6]
            idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
            idx6 += SHAPE_OFFSETS
            v_old = float(worker_values[idx6].sum())
            if use_tc:
                # tcl
                error = (z - v_old) / TOTAL_TUPLE_EVALS
                a = worker_accum[idx6]
                u = worker_updvu[idx6]
                tc_rate = np.abs(a) / u
                np.add.at(worker_values, idx6, error * tc_rate)
                np.add.at(worker_accum,  idx6, error)
                np.add.at(worker_updvu,  idx6, np.abs(error))
            else:
                # alpha OTD
                delta = (0.1 / TOTAL_TUPLE_EVALS) * (z - v_old)
                np.add.at(worker_values, idx6, delta)
            v = float(worker_values[idx6].sum())
        local_scores.append(env.total_score)
        if env.total_score > best_local_score:
            best_local_score = env.total_score
            if log_queue is not None:
                log_queue.put({"type": "best_game", "score": env.total_score})
    return local_scores



def main():
    global worker_values, worker_accum, worker_updvu
    global shared_values, shared_accum, shared_updvu
    global TABLE_VALUES, TABLE_ACCUM, TABLE_UPDVU

    shared_values = mp.RawArray(ctypes.c_double, NUM_WEIGHTS)
    shared_accum  = mp.RawArray(ctypes.c_double, NUM_WEIGHTS)
    shared_updvu  = mp.RawArray(ctypes.c_double, NUM_WEIGHTS)

    TABLE_VALUES = np.frombuffer(shared_values, dtype=np.float64)
    TABLE_ACCUM  = np.frombuffer(shared_accum,  dtype=np.float64)
    TABLE_UPDVU  = np.frombuffer(shared_updvu,  dtype=np.float64)

    TABLE_ACCUM[:] = TINY
    TABLE_UPDVU[:] = TINY
    TABLE_VALUES[:] = 5000.0

    load_model()
    worker_values = TABLE_VALUES
    worker_accum  = TABLE_ACCUM
    worker_updvu  = TABLE_UPDVU
    num_workers_est = min(32, mp.cpu_count()) # automatically use all available cpu cores
    total_episodes = 6_000_000
    num_episodes = total_episodes // num_workers_est
    all_scores = []
    
    m = mp.Manager()
    log_queue = m.Queue()
    args_list = [(i, num_episodes, i * num_episodes, total_episodes, log_queue) for i in range(num_workers_est)]
    
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter("runs/2048_TC_lambda_unoptimistic")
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
        print("\n[Ctrl+C detected] Gracefully shutting down workers and saving model...")
        pool.terminate()
        pool.join()
        
    except Exception as e:
        print(e)

    finally:
        save_model()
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