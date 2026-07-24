from utils.game_utils import simulate_fast_move
from envs.FastSGAI_2048 import FastSGAI_2048

def value_heuristic(board):    # simple value heuristic
    empty_cells = board.count(0)   # count empty board cells
    return empty_cells       # more empty cells is better, indicates merges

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

def main():
    env = FastSGAI_2048()
    obs, _ = env.reset()
    while not env.game_over:
        action = play_greedy_move(env.board_tuple)
        obs, reward, done, _, info = env.step(action)
    print(f"Final score: {env.total_score}")

if __name__ == "__main__":
    main()