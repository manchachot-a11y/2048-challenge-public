import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.game_utils import simulate_fast_move
from envs.FastSGAI_2048 import FastSGAI_2048

ALPHA = 0.02
GAMMA = 0.95

NTUPLE_INDICES = [
    # 4 rows
    (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15),
    # 4 columns
    (0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
    # 4 2x2 squares
    (0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15),
]
NTUPLE_DICTS = [{} for _ in NTUPLE_INDICES]

def lookup_ntuple_value(board: tuple, indices: tuple, ntuple_dict: dict):
    return ntuple_dict.get(tuple(board[i] for i in indices), 0)

def value_heuristic(board):    # simple value heuristic
    total_val = 0.0
    for d, idxs in zip(NTUPLE_DICTS, NTUPLE_INDICES): # for dict, indices in zipped lists
        key = tuple(board[i] for i in idxs)
        total_val += d.get(key, 0.0)
    return total_val

def play_greedy_move(board):  # 100% pure greedy policy
    best_score = -float('inf')
    best_action = None
    for action in [0, 1, 2, 3]:
        afterstate, reward = simulate_fast_move(board, action)
        if afterstate != board:  # check for legal move (no -10 reward)
            # was maximizing afterstate value. had no incentive to merge
            value = reward + value_heuristic(afterstate)  # include merge reward in value calculation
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

def update_value_function(board_before: tuple, board_after: tuple, reward: float, is_terminal: bool = False): # new corrected value function
    """TD(0) update using full state value V(s')"""
    v_old = value_heuristic(board_before) 
    v_next = 0.0 if is_terminal else value_heuristic(board_after) # correct value for entire board state

    td_error = reward + (GAMMA * v_next) - v_old
    delta_per_tuple = (ALPHA / len(NTUPLE_INDICES)) * td_error # calculate gradient updates

    for d, idxs in zip(NTUPLE_DICTS, NTUPLE_INDICES): # iterate over tuple indices and LUTs
        key = tuple(board_before[i] for i in idxs)
        d[key] = d.get(key, 0.0) + delta_per_tuple 

def main():
    env = FastSGAI_2048()
    obs, _ = env.reset()
    prev_afterstate = None
    scores = []
    for episode in range(2000):
        if episode % 100 == 0:
            print(f"Episode {episode}")
        while not env.game_over:
            board_before = env.board_tuple
            action = e_greedy_select_move(board_before, epsilon=0.1)

            # take action to produce current afterstate and immediate reward
            curr_afterstate, reward = simulate_fast_move(board_before, action)
            
            # update using afterstate
            if prev_afterstate is not None:
                update_value_function(prev_afterstate, curr_afterstate, reward, is_terminal=False)
            # this spawns a stochastic tile
            env.step(action)

            # cache current afterstate for the next iteration
            prev_afterstate = curr_afterstate

        # terminal update for final afterstate before game over
        if prev_afterstate is not None:
           update_value_function(prev_afterstate, None, 0.0, is_terminal=True)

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