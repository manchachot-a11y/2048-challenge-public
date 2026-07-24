import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.game_utils import simulate_fast_move, board_to_log2
from envs.FastSGAI_2048 import FastSGAI_2048
from constants import base_4_shapes, base_6_shapes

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

all_4_patterns = []
for base in base_4_shapes:
    all_4_patterns.extend(get_rotations_and_flips(base))

all_6_patterns = []
for base in base_6_shapes:
    all_6_patterns.extend(get_rotations_and_flips(base))

PATTERNS_4 = np.array(all_4_patterns, dtype=np.int32)
PATTERNS_6 = np.array(all_6_patterns, dtype=np.int32)

TABLE_4 = np.zeros(65536, dtype=np.float32)
TABLE_6 = np.zeros(16777216, dtype=np.float32)

TOTAL_TUPLE_EVALS = len(PATTERNS_4) + len(PATTERNS_6)

def value_heuristic(board_log2):  # vectorized heuristic
    t4 = board_log2[PATTERNS_4]
    idx4 = (t4[:, 0] << 12) | (t4[:, 1] << 8) | (t4[:, 2] << 4) | t4[:, 3]
    val4 = TABLE_4[idx4].sum()

    t6 = board_log2[PATTERNS_6]
    idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
    val6 = TABLE_6[idx6].sum()

    return float(val4 + val6)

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

def update_value_function(board_before_log2, board_after_log2, reward: float, is_terminal: bool = False): # new corrected value function
    """TD(0) update using full state value V(s')"""
    v_old = value_heuristic(board_before_log2) 
    v_next = 0.0 if is_terminal else value_heuristic(board_after_log2) # correct value for entire board state

    td_error = reward + (GAMMA * v_next) - v_old
    delta = (ALPHA / TOTAL_TUPLE_EVALS) * td_error # calculate gradient updates

    # update 4-tuples
    t4 = board_before_log2[PATTERNS_4]
    idx4 = (t4[:, 0] << 12) | (t4[:, 1] << 8) | (t4[:, 2] << 4) | t4[:, 3]
    np.add.at(TABLE_4, idx4, delta)

    # update 6-tuples
    t6 = board_before_log2[PATTERNS_6]
    idx6 = (t6[:, 0] << 20) | (t6[:, 1] << 16) | (t6[:, 2] << 12) | (t6[:, 3] << 8) | (t6[:, 4] << 4) | t6[:, 5]
    np.add.at(TABLE_6, idx6, delta)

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