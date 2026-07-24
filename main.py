import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.game_utils import simulate_fast_move, board_to_log2, tuple_to_index
from envs.FastSGAI_2048 import FastSGAI_2048

ALPHA = 0.15
GAMMA = 0.95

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

base_shapes = [
    (0, 1, 2, 3),          # 4-line
    (0, 1, 4, 5),          # 2×2 square
    (0, 1, 2, 4, 5, 6),    # 2×3 rectangle
    (0, 1, 2, 4, 8, 12),   # L-shapes
]

NTUPLE_GROUPS = []
for base in base_shapes:
    syms = get_rotations_and_flips(base)
    size = 16777216 if len(base) == 6 else 65536
    shared_array = np.zeros(size, dtype=np.float32)
    NTUPLE_GROUPS.append((shared_array, syms))

TOTAL_TUPLE_EVALS = sum(len(syms) for _, syms in NTUPLE_GROUPS)

def value_heuristic(board):  # updated value heuristic
    total_val = 0.0
    for shared_array, sym_indices_list in NTUPLE_GROUPS: # for dict, list of symmetric indices in zipped lists
        for idxs in sym_indices_list:
            key = tuple(board[i] for i in idxs)
            idx = tuple_to_index(key)
            total_val += shared_array[idx]
    return total_val

def play_greedy_move(board):  # 100% pure greedy policy
    best_score = -float('inf')
    best_action = None
    for action in [0, 1, 2, 3]:
        afterstate, reward = simulate_fast_move(board, action)
        if afterstate != board:  # check for legal move (no -10 reward)
            # was maximizing afterstate value. had no incentive to merge
            afterstate_log2 = board_to_log2(afterstate)
            value = reward + value_heuristic(afterstate_log2)  # include merge reward in value calculation
            if value > best_score:
                best_score = value
                best_action = action
    return best_action if best_action is not None else 0  # 0 is falsy, use is not None

def e_greedy_select_move(board, epsilon=0.1): # update to only make legal moves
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

def update_value_function(board_before_log2: tuple, board_after_log2: tuple, reward: float, is_terminal: bool = False): # new corrected value function
    """TD(0) update using full state value V(s')"""
    v_old = value_heuristic(board_before_log2) 
    v_next = 0.0 if is_terminal else value_heuristic(board_after_log2) # correct value for entire board state

    td_error = reward + (GAMMA * v_next) - v_old
    delta_per_tuple = (ALPHA / TOTAL_TUPLE_EVALS) * td_error # calculate gradient updates
    
    for shared_array, sym_indices_list in NTUPLE_GROUPS: # iterate over tuple indices and LUTs
        for idxs in sym_indices_list:
            key = tuple(board_before_log2[i] for i in idxs)
            idx = tuple_to_index(key)
            shared_array[idx] += delta_per_tuple

def main():
    env = FastSGAI_2048()
    obs, _ = env.reset()
    prev_afterstate_log2 = None
    scores = []
    try:
        for episode in range(2_000):
            if episode % 100 == 0:
                print(f"Episode {episode}")
            while not env.game_over:
                board_before_log2 = board_to_log2(env.board_tuple)
                action = e_greedy_select_move(env.board_tuple, epsilon=0.1)

                # take action to produce current afterstate and immediate reward
                curr_afterstate, reward = simulate_fast_move(env.board_tuple, action)
                curr_afterstate_log2 = board_to_log2(curr_afterstate)
                
                # update using afterstate
                if prev_afterstate_log2 is not None:
                    update_value_function(prev_afterstate_log2, curr_afterstate_log2, reward, is_terminal=False)
                # this spawns a stochastic tile
                env.step(action)

                # cache current afterstate for the next iteration
                prev_afterstate_log2 = curr_afterstate_log2

            # terminal update for final afterstate before game over
            if prev_afterstate_log2 is not None:
                update_value_function(prev_afterstate_log2, None, 0.0, is_terminal=True)

            scores.append(env.total_score)
            env.reset()
    except Exception as e:
        print(e)

    finally:
        x = range(len(scores))
        y = np.array(scores)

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