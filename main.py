import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.game_utils import simulate_fast_move
from envs.FastSGAI_2048 import FastSGAI_2048

ALPHA = 0.01
GAMMA = 0.95

# initialize n-tuple dicts
top_row = {}
top_row_indices = (0, 1, 2, 3)

left_col = {}
left_col_indices = (0, 4, 8, 12)

center = {}
center_indices = (5, 6, 9, 10)

# create ntuples iterable
NTUPLES = [
    (top_row, top_row_indices),
    (left_col, left_col_indices),
    (center, center_indices),
]

def lookup_ntuple_value(board: tuple, indices: tuple, ntuple_dict: dict):
    return ntuple_dict.get(tuple(board[i] for i in indices), 0)

def value_heuristic(board):    # simple value heuristic
    top_row_value = lookup_ntuple_value(board, top_row_indices, top_row)
    left_col_value = lookup_ntuple_value(board, left_col_indices, left_col)
    center_value = lookup_ntuple_value(board, center_indices, center)
    return top_row_value + left_col_value + center_value

def play_greedy_move(board):  # 100% pure greedy policy
    best_score = -float('inf')
    best_action = None
    for action in [0, 1, 2, 3]:
        afterstate, reward = simulate_fast_move(board, action)
        if afterstate != board:  # check for legal move (no -10 reward)
            value = value_heuristic(afterstate)
            if value > best_score:
                best_score = value
                best_action = action
    return best_action if best_action else 0

def e_greedy_select_move(board, epsilon=0.1):
    if random.random() < epsilon:
        return random.choice([0, 1, 2, 3])
    else:
        return play_greedy_move(board)

def update_ntuple(
        ntuple_dict: dict[tuple, float],
        indices: tuple[int, ...],
        board_before: tuple,
        board_after: tuple,
        reward: float,
        alpha: float=0.1,
        gamma: float=0.95
) -> None:
    # grab old pattern stakey and value estimations
    pattern_key = tuple(board_before[i] for i in indices)
    v_old = ntuple_dict.get(pattern_key, 0)
    v_new = lookup_ntuple_value(board_after, indices, ntuple_dict)
    # calculate loss and correct based on learning rate (alpha)
    td_error = reward + (gamma * v_new) - v_old
    ntuple_dict[pattern_key] = v_old + (alpha * td_error)

def main():
    env = FastSGAI_2048()
    obs, _ = env.reset()
    prev_afterstate = None
    prev_reward = 0
    scores = []
    for episode in range(10000):
        if episode % 100 == 0:
            print(f"Episode {episode}")
        while not env.game_over:
            board_before = env.board_tuple
            action = e_greedy_select_move(board_before, epsilon=0.1)

            # take action to produce current afterstate and immediate reward
            curr_afterstate, reward = simulate_fast_move(board_before, action)

            board_after, reward = simulate_fast_move(board_before, action)  # get afterstate
            
            # update using afterstate
            if prev_afterstate is not None:
                for ntuple_dict, indices in NTUPLES:
                    update_ntuple(
                        ntuple_dict,
                        indices,
                        prev_afterstate,
                        curr_afterstate,
                        reward,
                        ALPHA,
                        GAMMA
                    )
            # this spawns a stochastic tile
            env.step(action)

            # cache current afterstate for the next iteration
            prev_afterstate = curr_afterstate
            prev_reward = reward

        # terminal update for final afterstate before game over
        if prev_afterstate is not None:
            for ntuple_dict, indices in NTUPLES:
                update_ntuple(
                    ntuple_dict, indices, prev_afterstate, prev_afterstate, prev_reward, ALPHA, 0.0
                )
        scores.append(env.total_score)
        env.reset()
        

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