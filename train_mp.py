import random
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import multiprocessing as mp
import ctypes
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
from utils.game_utils import simulate_fast_move, board_to_log2
from envs.FastSGAI_2048 import FastSGAI_2048
from constants import base_4_shapes, base_6_shapes

# hyperparams
EPS_START = 0.05
EPS_END = 0.001
EPS_DECAY_EPISODES = 20000

ALPHA_START = 0.1
ALPHA_END = 0.005
ALPHA_DECAY_EPISODES = 20000

SAVE_INTERVAL = 1000        # set to 0 to disable

GAMMA = 1.0
MODEL_FILE = "multiprocessing-1m-corrected.npz"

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

all_4_patterns = []
for base in base_4_shapes:
    all_4_patterns.extend(get_rotations_and_flips(base))

all_6_patterns = []
for base in base_6_shapes:
    all_6_patterns.extend(get_rotations_and_flips(base))

PATTERNS_4 = np.array(all_4_patterns, dtype=np.int32)
PATTERNS_6 = np.array(all_6_patterns, dtype=np.int32)

# create shared memory arrays in RAM
shared_t4 = mp.RawArray(ctypes.c_float, 65536)
shared_s1 = mp.RawArray(ctypes.c_float, 16777216)
shared_s2 = mp.RawArray(ctypes.c_float, 16777216)
# wrap as np arrays
TABLE_4 = np.frombuffer(shared_t4, dtype=np.float32)
TABLE_6_STAGE_1 = np.frombuffer(shared_s1, dtype=np.float32)
TABLE_6_STAGE_2 = np.frombuffer(shared_s2, dtype=np.float32)
# worker init function
worker_t4 = None
worker_s1 = None
worker_s2 = None

def init_worker(sh_t4, sh_s1, sh_s2):
    global worker_t4, worker_s1, worker_s2
    worker_t4 = np.frombuffer(sh_t4, dtype=np.float32)
    worker_s1 = np.frombuffer(sh_s1, dtype=np.float32)
    worker_s2 = np.frombuffer(sh_s2, dtype=np.float32)

TOTAL_TUPLE_EVALS = len(PATTERNS_4) + len(PATTERNS_6)

def save_model(filepath=MODEL_FILE):
    """Saves MS-TD tables to a compressed NumPy file."""
    np.savez_compressed(
        filepath, 
        table4=np.array(TABLE_4), 
        table6_s1=np.array(TABLE_6_STAGE_1), 
        table6_s2=np.array(TABLE_6_STAGE_2)
    )
    print(f"MS-TD model weights saved to {filepath}")


def load_model(filepath=MODEL_FILE):  # load into shared memory, not local arrays
    """Loads MS-TD tables from file. fully backwards compatible"""
    global TABLE_4, TABLE_6_STAGE_1, TABLE_6_STAGE_2
    if os.path.exists(filepath):
        with np.load(filepath) as data:
            TABLE_4[:] = data["table4"]
            if "table6_s1" in data:
                TABLE_6_STAGE_1[:] = data["table6_s1"]
                TABLE_6_STAGE_2[:] = data["table6_s2"]
                print(f"Loaded mstd from {filepath}")
            elif "table6" in data:
                TABLE_6_STAGE_1[:] = data["table6"]
                TABLE_6_STAGE_2[:] = data["table6"]
                print(f"converted to mstd from {filepath}")
        return True
    print(f"No existing weights found at {filepath}")
    return False

def get_stage(board_tuple: tuple) -> int:
    """returns 1 or 2"""
    return 1 # hardcode to 1 for now

def value_heuristic_worker(board_log2, stage: int = 1): # vectorized heuristic
    t4 = board_log2[PATTERNS_4]
    idx4 = (t4[:, 0] << 12) | (t4[:, 1] << 8) | (t4[:, 2] << 4) | t4[:, 3]
    val4 = worker_t4[idx4].sum()
    # select table for active stage (Stage 1 or Stage 2)
    active_table6 = worker_s2 if stage == 2 else worker_s1

    t6 = board_log2[PATTERNS_6]
    idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
    val6 = active_table6[idx6].sum()

    # high tile bonus
    #tile_bonus = float(np.sum(board_log2 ** 2)) * 0.1
    return float(val4 + val6)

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

def update_value_function_worker(board_before_log2, board_after_log2, reward: float, raw_before: tuple, raw_after: tuple, is_terminal: bool = False, alpha: float = ALPHA_END): # devious function header holy
    """TD(0) update using full state value V(s')"""
    stage_before = get_stage(raw_before)
    v_old = value_heuristic_worker(board_before_log2, stage_before)

    if is_terminal:
        v_next = 0.0
    else:
        stage_after = get_stage(raw_after)
        v_next = value_heuristic_worker(board_after_log2, stage=stage_after)

    td_error = reward + (GAMMA * v_next) - v_old
    delta = (alpha / TOTAL_TUPLE_EVALS) * td_error # calculate gradient updates

    # update 4-tuples
    t4 = board_before_log2[PATTERNS_4]
    idx4 = (t4[:, 0] << 12) | (t4[:, 1] << 8) | (t4[:, 2] << 4) | t4[:, 3]
    np.add.at(worker_t4, idx4, delta)

    # update 6-tuples only for active stage
    active_table6 = worker_s2 if stage_before == 2 else worker_s1
    t6 = board_before_log2[PATTERNS_6]
    idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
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

        # if we reached max depth, evalueate leaf nodes with n-tuple
        if depth == 1:
            val_2 = value_heuristic_worker(board_to_log2(board_2_tuple))
            val_4 = value_heuristic_worker(board_to_log2(board_4_tuple))
        else:
            # otherwise recurse deeper into next player turn (MAX node)
            val_2 = expectimax_max_node(board_2_tuple, depth - 1)
            val_4 = expectimax_max_node(board_4_tuple, depth - 1)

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
    """Selects the optimal action using N-ply Expectimax Search"""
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


def train_with_expectimax(num_episodes: int = 100, depth: int = 2, alpha: float=0.05):
    """
    Plays episodes using Expectimax search for action selection 
    and updates the N-Tuple value functions online during search.
    """
    print(f"Starting Expectimax Training")
    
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
    worker_id, num_episodes, start_ep, total_episodes = args
    env = FastSGAI_2048()
    local_scores = []

    writer = SummaryWriter("runs/2048_mstd_single_stage") if (worker_id == 0 and HAS_TENSORBOARD) else None

    num_workers_est = total_episodes // num_episodes
    eps_decay_local = EPS_DECAY_EPISODES // num_workers_est
    alpha_decay_local = ALPHA_DECAY_EPISODES // num_workers_est

    for ep in range(num_episodes):
        current_ep = start_ep + ep
        
        eps_progress = min(1.0, ep / eps_decay_local) if eps_decay_local > 0 else 1.0
        epsilon = EPS_START + eps_progress * (EPS_END - EPS_START)

        alpha_progress = min(1.0, ep / alpha_decay_local) if alpha_decay_local > 0 else 1.0
        alpha = ALPHA_START + alpha_progress * (ALPHA_END - ALPHA_START)

        if worker_id == 0:
            recent_avg = np.mean(local_scores[-100:]) if len(local_scores) >= 100 else (np.mean(local_scores) if local_scores else 0)
            if writer:
                writer.add_scalar("Score/Episode", env.total_score if local_scores else 0, current_ep)
                writer.add_scalar("Score/Recent_Avg_100", recent_avg, current_ep)
                writer.add_scalar("Hyperparameters/Epsilon", epsilon, current_ep)
                writer.add_scalar("Hyperparameters/Alpha", alpha, current_ep)
            if ep % 100 == 0:
                print(f"Worker 0 | Episode {current_ep:5d}/{total_episodes} | Recent Avg: {recent_avg:7.1f} | eps: {epsilon:.4f}")
                if writer:
                    writer.flush()

        # Periodic Checkpoint Saving
        if worker_id == 0 and ep > 0 and SAVE_INTERVAL > 0 and ep % SAVE_INTERVAL == 0:
            save_model()

        env.reset()
        prev_log2 = None
        prev_raw = None
        prev_reward = 0.0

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
            prev_log2 = curr_log2
            prev_raw = curr_raw
            prev_reward = reward

        # terminal update
        if prev_log2 is not None:
            update_value_function_worker(
                prev_log2, None, 0.0, 
                raw_before=prev_raw, raw_after=None, 
                is_terminal=True, alpha=alpha
            )

        local_scores.append(env.total_score)
        if worker_id == 0 and writer:
            writer.add_scalar("Max_Tile/Episode", max(env.board_tuple), current_ep)

    if worker_id == 0 and writer:
        writer.close()

    return local_scores



def main():
    load_model()
    num_workers = mp.cpu_count() # automatically use all available cpu cores
    total_episodes = 1_000_000
    episodes_per_worker = total_episodes // num_workers
    all_scores = []

    print("Starting parallel training")
    print(f"Total Episodes: {total_episodes:,} across {num_workers} CPU workers ({episodes_per_worker:,} episodes each)\n")

    tasks = [(i, episodes_per_worker, i* episodes_per_worker, total_episodes)
            for i in range(num_workers)]

    try:
        with mp.Pool(num_workers, initializer=init_worker, initargs=(shared_t4, shared_s1, shared_s2)) as pool:
            results = pool.map(worker_train_batch, tasks)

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

    except Exception as e:
        print(e)

    finally:
        save_model()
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