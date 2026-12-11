import numpy as np
import time
import argparse
from tqdm import tqdm
import train_mp
from train_mp import load_model
from constants import NUM_STAGES, NUM_WEIGHTS
from utils.numba_2048 import play_expectimax_move, get_stage_idx, execute_move, add_random_tile
from numba import njit

@njit(cache=True)
def play_game(board, worker_values, depth):
    score = 0
    moves = 0
    
    while True:
        # random tile spawns first following init afterstate
        board = add_random_tile(board)
        
        # model chooses
        stage_idx = get_stage_idx(board)
        action = play_expectimax_move(board, worker_values, depth, stage_idx)
        new_board, reward = execute_move(board, action)
        
        if new_board == board:
            break
            
        score += reward
        board = new_board
        moves += 1
        
    max_t = 0
    for i in range(16):
        t = (board >> (i * 4)) & 0xF
        if t > max_t:
            max_t = t
            
    return score, moves, max_t

def run_eval(file_path, depth, model_path):
    train_mp.TABLE_VALUES = np.zeros((NUM_STAGES, NUM_WEIGHTS), dtype=np.float64)
    train_mp.TABLE_ACCUM  = np.full((NUM_STAGES, NUM_WEIGHTS), np.finfo(np.float64).tiny, dtype=np.float64)
    train_mp.TABLE_UPDVU  = np.full((NUM_STAGES, NUM_WEIGHTS), np.finfo(np.float64).tiny, dtype=np.float64)
    
    if not load_model(model_path):
        print(f"Could not load trained model weights from {model_path}.")
        return

    worker_values = train_mp.TABLE_VALUES
    
    print(f"Loading afterstates from {file_path}")
    data = np.load(file_path, allow_pickle=True)
    seeds = data['seeds']
    afterstates = data['afterstates']
    initial_scores = data['scores']
    
    num_games = len(afterstates)
    print(f"Evaluating {num_games} from high-value initial states with expectimax depth {depth}")
    
    final_scores = []
    final_max_tiles = []
    
    # dry run to compile
    play_game(np.uint64(0), worker_values, 1)
    
    for ep in range(num_games):
        seed = seeds[ep]
        np.random.seed(seed)
        
        start_board = afterstates[ep]
        start_score = initial_scores[ep]
        start_time = time.time()
        
        added_score, moves_played, max_t = play_game(start_board, worker_values, depth)
        
        total_score = start_score + added_score
        max_tile = 2**max_t if max_t > 0 else 0
        
        final_scores.append(total_score)
        final_max_tiles.append(max_tile)
        
        duration = time.time() - start_time
        print(f"Game {ep+1}/{num_games} | Final Score: {total_score:7d} | Max Tile: {max_tile:5d} | Added Moves: {moves_played:4d} | Eval Time: {duration:.1f}s")
        
    print("\nEval Results")
    print(f"Average Final Score: {np.mean(final_scores):.1f}")
    print(f"Max Final Score: {np.max(final_scores)}")
    print(f"Max Final Tile: {np.max(final_max_tiles)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True, help="npz file containing collected afterstates")
    parser.add_argument("--depth", type=int, default=2, help="Expectimax depth")
    parser.add_argument("--model", type=str, default="models/compiled/2048_ntuple_weights.npz", help="Path to model weights")
    args = parser.parse_args()
    
    run_eval(args.file, args.depth, args.model)
