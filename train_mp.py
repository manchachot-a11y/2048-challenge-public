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
EPS_START = 0.05
EPS_END = 0.001
EPS_DECAY_EPISODES = 1000000

ALPHA_START = 0.05
ALPHA_END = 0.0005
ALPHA_DECAY_EPISODES = 1000000

SAVE_INTERVAL = 1000        # set to 0 to disable

GAMMA = 1.0
MODEL_FILE = "models/2048_ntuple_weights.npz"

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
for base in base_6_shapes:
    all_6_patterns.extend(get_rotations_and_flips(base))

PATTERNS_6 = np.array(all_6_patterns, dtype=np.int32)

# create shared memory arrays in RAM
shared_s1 = mp.RawArray(ctypes.c_double, 4 * 16777216)
shared_s2 = mp.RawArray(ctypes.c_double, 4 * 16777216)
# wrap as np arrays
TABLE_6_STAGE_1 = np.frombuffer(shared_s1, dtype=np.float64)
TABLE_6_STAGE_2 = np.frombuffer(shared_s2, dtype=np.float64)
# worker init function
worker_s1 = None
worker_s2 = None

import signal

def init_worker(sh_s1, sh_s2):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    global worker_s1, worker_s2
    worker_s1 = np.frombuffer(sh_s1, dtype=np.float64)
    worker_s2 = np.frombuffer(sh_s2, dtype=np.float64)

TOTAL_TUPLE_EVALS = len(PATTERNS_6)

SHAPE_OFFSETS = np.zeros(TOTAL_TUPLE_EVALS, dtype=np.int32)
for i in range(TOTAL_TUPLE_EVALS):
    SHAPE_OFFSETS[i] = (i // 8) * 16777216

def save_model(filepath=MODEL_FILE):
    """Saves tables to a compressed numpy file."""
    t1 = worker_s1 if worker_s1 is not None else TABLE_6_STAGE_1
    t2 = worker_s2 if worker_s2 is not None else TABLE_6_STAGE_2
    if t1 is not None and t2 is not None:
        temp_filepath = filepath + ".tmp.npz"
        np.savez_compressed(temp_filepath, table6_s1=t1, table6_s2=t2)
        os.replace(temp_filepath, filepath)
        print(f"MS-TD model weights safely saved to {filepath}")

def load_model(filepath=MODEL_FILE):
    """Loads tables from file. fully backwards compatible"""
    global TABLE_6_STAGE_1, TABLE_6_STAGE_2
    if os.path.exists(filepath):
        try:
            data = np.load(filepath, allow_pickle=True)
            t1 = data["table6_s1"][()] if data["table6_s1"].shape == () else data["table6_s1"]
            t2 = data["table6_s2"][()] if data["table6_s2"].shape == () else data["table6_s2"]
            if len(t1) == 4 * 16777216:
                TABLE_6_STAGE_1[:] = t1
                if not np.any(t2):
                    print("Initializing Stage 2 with Stage 1 weights.")
                    TABLE_6_STAGE_2[:] = t1
                else:
                    TABLE_6_STAGE_2[:] = t2
                print(f"Loaded mstd from {filepath}")
                return True
        except Exception as e:
            print(f"Failed to load: {e}")
    print(f"No existing weights found at {filepath}")
    return False

def get_stage(board_tuple: tuple) -> int:
    """Returns 2 if the board has a 4096 tile or higher, else 1."""
    if max(board_tuple) >= 4096:
        return 2
    return 1

def value_heuristic_worker(board_log2, stage: int = 1): # vectorized heuristic
    # select table for active stage (Stage 1 or Stage 2)
    active_table6 = worker_s2 if stage == 2 else worker_s1

    t6 = board_log2[PATTERNS_6]
    idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
    idx6 += SHAPE_OFFSETS
    val6 = active_table6[idx6].sum()

    return float(val6)

def play_greedy_move(board):  # 100% pure greedy policy
    best_score = -float('inf')
    best_action = None
    stage = get_stage(board)
    for action in [0, 1, 2, 3]:
        afterstate, reward = simulate_fast_move(board, action)
        if afterstate != board:  # check for legal move (no -10 reward)
            # was maximizing afterstate value. had no incentive to merge
            afterstate_log2 = board_to_log2(afterstate)
            after_stage = get_stage(afterstate)
            value = reward + value_heuristic_worker(afterstate_log2, stage=after_stage)  # include merge reward in value calculation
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

def update_value_function_worker(board_before_log2, board_after_log2, reward: float, raw_before: tuple, raw_after: tuple, is_terminal: bool = False, alpha: float = ALPHA_END):
    """TD(0) update using full state value V(s')"""
    stage_before = get_stage(raw_before)
    if stage_before == 1:
        return # FREEZE STAGE 1 weights
    v_old = value_heuristic_worker(board_before_log2, stage_before)

    if is_terminal:
        v_next = 0.0
    else:
        stage_after = get_stage(raw_after)
        v_next = value_heuristic_worker(board_after_log2, stage=stage_after)

    td_error = reward + (GAMMA * v_next) - v_old
    delta = (alpha / 32) * td_error # calculate gradient updates

    # update 6-tuples only for active stage
    active_table6 = worker_s2 if stage_before == 2 else worker_s1
    t6 = board_before_log2[PATTERNS_6]
    idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
    idx6 += SHAPE_OFFSETS
    np.add.at(active_table6, idx6, delta)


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
                after_stage = get_stage(afterstate_raw)
                value = reward + value_heuristic_worker(board_to_log2(afterstate_raw), stage=after_stage)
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
                after_stage = get_stage(afterstate_raw)
                value = reward + value_heuristic_worker(board_to_log2(afterstate_raw), stage=after_stage)
            else:
                value = reward + expectimax_chance_node(afterstate_raw, depth)

            if value > best_score:
                best_score = value
                best_action = action

    return best_action


def train_with_expectimax(num_episodes: int = 100, depth: int = 2, alpha: float=0.05):
    """
    Plays episodes using expectimax search for action selection 
    and updates the N-Tuple value functions online during search.
    """
    print(f"Starting expectimax Training")
    
    env = FastSGAI_2048()
    scores = []

    for episode in range(1, num_episodes + 1):
        env.reset()
        prev_afterstate_log2 = None
        prev_log2 = None
        prev_raw = None
        prev_reward = 0.0

        while not env.game_over:
            board_before_raw = env.board_tuple
            action = play_expectimax_move(board_before_raw, depth=depth)

            curr_afterstate_raw, reward = simulate_fast_move(board_before_raw, action)
            curr_afterstate_log2 = board_to_log2(curr_afterstate_raw)

            if prev_afterstate_log2 is not None:
                update_value_function_worker(
                    board_before_log2=prev_log2, 
                    board_after_log2=curr_afterstate_log2, 
                    reward=reward, 
                    raw_before=prev_raw, 
                    raw_after=curr_afterstate_raw, 
                    is_terminal=False, 
                    alpha=alpha
                )

            env.step(action)
            prev_log2 = curr_afterstate_log2
            prev_raw = curr_afterstate_raw
            prev_reward = reward

        if prev_log2 is not None:
            update_value_function_worker(
                board_before_log2=prev_log2, 
                board_after_log2=None, 
                reward=prev_reward, 
                raw_before=prev_raw, 
                raw_after=None, 
                is_terminal=True, 
                alpha=alpha
            )

        final_score = env.total_score
        max_tile = max(env.board_tuple)
        scores.append(final_score)

        if episode:
            recent_avg = np.mean(scores[-10:])
            print(f"Episode {episode:4d}/{num_episodes}\n"
                  f"Score: {final_score:7d}\n"
                  f"Avg (last 10): {recent_avg:7.1f}\n"
                  f"Max Tile: {max_tile:5d}\n\n")

    return scores

def worker_train_batch(args):
    """
    worker task: plays a bunch of episodes independently and returns updated local tables and episode scores.
    """
    worker_id, num_episodes, start_ep, total_episodes, log_queue = args
    env = FastSGAI_2048()
    local_scores = []
    best_local_score = 0

    num_workers_est = total_episodes // num_episodes
    eps_decay_local = EPS_DECAY_EPISODES // num_workers_est
    alpha_decay_local = ALPHA_DECAY_EPISODES // num_workers_est
    
    carousel_pool = []
    pool_target = 100000 // num_workers_est
    pool_file = f"carousel_pool_{worker_id}.json"
    if os.path.exists(pool_file):
        try:
            with open(pool_file, "r") as f:
                loaded = json.load(f)
                carousel_pool = [(tuple(b), s) for b, s in loaded]
        except Exception:
            pass

    for ep in range(num_episodes):
        current_ep = start_ep + ep
        
        eps_progress = min(1.0, ep / eps_decay_local) if eps_decay_local > 0 else 1.0
        epsilon = EPS_START + eps_progress * (EPS_END - EPS_START)

        alpha_progress = min(1.0, ep / alpha_decay_local) if alpha_decay_local > 0 else 1.0
        alpha = ALPHA_START + alpha_progress * (ALPHA_END - ALPHA_START)

        if worker_id == 0:
            recent_avg = np.mean(local_scores[-100:]) if len(local_scores) >= 100 else (np.mean(local_scores) if local_scores else 0)
            if ep % 100 == 0:
                print(f"Worker 0 | Episode {current_ep:5d}/{total_episodes} | Recent Avg: {recent_avg:7.1f} | eps: {epsilon:.4f} | Pool: {len(carousel_pool) * num_workers_est}/100000", flush=True)
                if log_queue is not None:
                    log_queue.put({"ep": current_ep, "avg_score": recent_avg, "eps": epsilon, "alpha": alpha, "score": env.total_score if local_scores else 0, "max_tile": max(env.board_tuple) if env.game_over else 0})

        # Periodic Checkpoint Saving
        if ep > 0 and SAVE_INTERVAL > 0 and ep % SAVE_INTERVAL == 0:
            if worker_id == 0:
                save_model()
            with open(pool_file, "w") as f:
                json.dump(carousel_pool, f)

        env.reset()
        
        # Start from pool if we have enough boards (simulates offline generation)
        if len(carousel_pool) >= pool_target:
            env.board_tuple, env.total_score = random.choice(carousel_pool)
            
        prev_log2 = None
        prev_raw = None
        prev_reward = 0.0
        current_episode_boards = [env.board_tuple]

        while not env.game_over:
            raw_board = env.board_tuple
            action = e_greedy_select_move_worker(raw_board, epsilon=epsilon)

            curr_raw, reward = simulate_fast_move(raw_board, action)
            curr_log2 = board_to_log2(curr_raw)

            if prev_log2 is not None:
                update_value_function_worker(
                    prev_log2, curr_log2, reward, 
                    raw_before=prev_raw, raw_after=curr_raw, 
                    is_terminal=False, alpha=alpha
                )

            env.step(action)
            current_episode_boards.append(env.board_tuple)
            prev_log2 = curr_log2
            prev_raw = curr_raw
            prev_reward = reward
            
            curr_max = max(env.board_tuple)
            prev_max = max(raw_board) if raw_board else curr_max
            if curr_max >= 4096 and curr_max > prev_max and len(carousel_pool) < pool_target:
                carousel_pool.append((env.board_tuple, env.total_score))

        # terminal update
        if prev_log2 is not None:
            update_value_function_worker(
                prev_log2, None, 0.0, 
                raw_before=prev_raw, raw_after=None, 
                is_terminal=True, alpha=alpha
            )

        local_scores.append(env.total_score)
        
        if env.total_score > best_local_score:
            best_local_score = env.total_score
            if log_queue is not None:
                log_queue.put({"type": "best_game", "score": env.total_score, "boards": current_episode_boards})

    return local_scores



def main():
    load_model()
    num_workers_est = min(32, mp.cpu_count()) # automatically use all available cpu cores
    total_episodes = 5_000_000
    num_episodes = total_episodes // num_workers_est
    all_scores = []
    
    m = mp.Manager()
    log_queue = m.Queue()
    args_list = [(i, num_episodes, i * num_episodes, total_episodes, log_queue) for i in range(num_workers_est)]
    
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter("runs/2048_mstd_epsilon")
    except ImportError:
        print("TensorBoard not available.")

    print("Starting parallel training")
    print(f"Total Episodes: {total_episodes:,} across {num_workers_est} CPU workers ({num_episodes:,} episodes each)\n")

    history_x = []
    history_y = []

    try:
        with mp.Pool(num_workers_est, initializer=init_worker, initargs=(shared_s1, shared_s2)) as pool:
            result_async = pool.map_async(worker_train_batch, args_list)
            global_best_score = 0
            
            while not result_async.ready():
                while not log_queue.empty():
                    data = log_queue.get()
                    if data.get("type") == "best_game":
                        if data["score"] > global_best_score:
                            global_best_score = data["score"]
                            with open("best_game_sequence.json", "w") as f:
                                json.dump({"score": data["score"], "boards": data["boards"]}, f)
                    elif writer:
                        writer.add_scalar("Score/Episode", data.get("score", 0), data["ep"])
                        writer.add_scalar("Score/Recent_Avg_100", data["avg_score"], data["ep"])
                        writer.add_scalar("Hyperparameters/Epsilon", data["eps"], data["ep"])
                        writer.add_scalar("Hyperparameters/Alpha", data["alpha"], data["ep"])
                        if data.get("max_tile", 0) > 0:
                            writer.add_scalar("Max_Tile/Episode", data["max_tile"], data["ep"])
                        history_x.append(data["ep"])
                        history_y.append(data["avg_score"])
                result_async.wait(0.1)
                
            while not log_queue.empty():
                data = log_queue.get()
                if data.get("type") == "best_game":
                    if data["score"] > global_best_score:
                        global_best_score = data["score"]
                        with open("best_game_sequence.json", "w") as f:
                            json.dump({"score": data["score"], "boards": data["boards"]}, f)
                elif writer:
                    writer.add_scalar("Score/Recent_Avg_100", data["avg_score"], data["ep"])
                    history_x.append(data["ep"])
                    history_y.append(data["avg_score"])
                    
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
        
        if history_x and history_y:
            sorted_xy = sorted(zip(history_x, history_y))
            x = [item[0] for item in sorted_xy]
            y = [item[1] for item in sorted_xy]
            
            plt.figure(figsize=(10, 6))
            plt.plot(x, y, color="blue", linewidth=1, label="Recent 100-Episode Avg", alpha=0.8)
            plt.xlabel("Global Episode")
            plt.ylabel("Score")
            plt.title("Score vs. Global Episode")
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.show()

if __name__ == "__main__":
    main()
    #train_with_expectimax(50, 2)
    save_model()