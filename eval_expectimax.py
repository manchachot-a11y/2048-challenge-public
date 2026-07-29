import numpy as np
import time
import train_mp
from train_mp import load_model
from constants import base_6_shapes, NUM_STAGES
from utils.numba_2048 import play_expectimax_move, play_greedy_move, get_stage_idx, execute_move, add_random_tile

def evaluate_model(num_games=10, depth=0):
    NUM_WEIGHTS = len(base_6_shapes) * 16777216
    
    train_mp.TABLE_VALUES = np.zeros((NUM_STAGES, NUM_WEIGHTS), dtype=np.float64)
    train_mp.TABLE_ACCUM  = np.full((NUM_STAGES, NUM_WEIGHTS), np.finfo(np.float64).tiny, dtype=np.float64)
    train_mp.TABLE_UPDVU  = np.full((NUM_STAGES, NUM_WEIGHTS), np.finfo(np.float64).tiny, dtype=np.float64)
    
    train_mp.worker_values = train_mp.TABLE_VALUES
    train_mp.worker_accum  = train_mp.TABLE_ACCUM
    train_mp.worker_updvu  = train_mp.TABLE_UPDVU
    
    if not load_model():
        print("Could not load trained model weights")
        return
        
    mode_str = "0-ply Greedy (Afterstate)" if depth == 0 else f"{depth}-ply Expectimax"
    print(f"Starting Evaluation: {num_games} games using {mode_str} Search")
    scores = []
    max_tiles = []
    
    for ep in range(1, num_games + 1):
        board = np.uint64(0)
        board = add_random_tile(board)
        board = add_random_tile(board)
        
        start_time = time.time()
        moves = 0
        total_score = 0
        
        while True:
            board_u64 = np.uint64(board)
            stage_idx = get_stage_idx(board_u64)
            if depth == 0:
                action = play_greedy_move(board_u64, train_mp.worker_values, stage_idx=stage_idx)
            else:
                action = play_expectimax_move(board_u64, train_mp.worker_values, depth=depth, stage_idx=stage_idx)
                
            afterstate, reward = execute_move(board_u64, action)
            if afterstate == board:
                break
                
            total_score += reward
            board = add_random_tile(np.uint64(afterstate))
            moves += 1
            if moves % 2000 == 0:
                max_t = max([(board >> (i*4)) & 0xF for i in range(16)])
                print(f"  [Game {ep}] Moves: {moves:4d} | Score: {total_score:7d} | Max Tile: {2**max_t:5d}", flush=True)
                
        duration = time.time() - start_time
        max_t = max([(board >> (i*4)) & 0xF for i in range(16)])
        max_tile = 2**max_t if max_t > 0 else 0
        
        scores.append(total_score)
        max_tiles.append(max_tile)
        print(f"Game {ep}/{num_games} | Score: {total_score:7d} | Max Tile: {max_tile:5d} | Moves: {moves:4d} | Time: {duration:.1f}s", flush=True)
        
    print("\nEval Results")
    print(f"Average Score: {np.mean(scores):.1f}")
    print(f"Max Score: {np.max(scores)}")
    print(f"Max Tile Reached: {np.max(max_tiles)}")

if __name__ == "__main__":
    evaluate_model(num_games=10, depth=2)