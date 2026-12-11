import numpy as np
import time
import argparse
import train_mp
from train_mp import load_model
from constants import base_6_shapes, NUM_STAGES, NUM_WEIGHTS
from utils.numba_2048 import play_greedy_move, get_stage_idx, execute_move, add_random_tile
from numba import njit
from tqdm import tqdm

@njit(cache=True)
def run_collection_game(worker_values, seed, target_tile_log2):
    np.random.seed(seed)
    
    board = np.uint64(0)
    board = add_random_tile(board)
    board = add_random_tile(board)
    
    max_steps = 30000
    actions = np.zeros(max_steps, dtype=np.uint8)
    
    score = 0
    step_idx = 0
    reached_target = False
    afterstate = np.uint64(0)
    
    while step_idx < max_steps:
        stage_idx = get_stage_idx(board)
        action = play_greedy_move(board, worker_values, stage_idx)
        
        new_afterstate, reward = execute_move(board, action)
        if new_afterstate == board:
            break 
            
        actions[step_idx] = action
        score += reward
        step_idx += 1
        
        board = add_random_tile(new_afterstate)
        
        max_t = 0
        for i in range(16):
            t = (board >> (i * 4)) & 0xF
            if t > max_t:
                max_t = t
                
        if max_t >= target_tile_log2:
            reached_target = True
            afterstate = new_afterstate
            break
            
    return reached_target, afterstate, score, actions[:step_idx], step_idx, board

def collect_states(target_tile, num_states, model_path):
    train_mp.TABLE_VALUES = np.zeros((NUM_STAGES, NUM_WEIGHTS), dtype=np.float64)
    train_mp.TABLE_ACCUM  = np.full((NUM_STAGES, NUM_WEIGHTS), np.finfo(np.float64).tiny, dtype=np.float64)
    train_mp.TABLE_UPDVU  = np.full((NUM_STAGES, NUM_WEIGHTS), np.finfo(np.float64).tiny, dtype=np.float64)
    
    if not load_model(model_path):
        print(f"Could not load trained model weights from {model_path}. Need weights to reach high tiles!")
        return

    worker_values = train_mp.TABLE_VALUES
    
    target_log2 = int(np.log2(target_tile))
    print(f"Starting collection of {num_states} games reaching tile {target_tile} (log2={target_log2})")
    
    collected_data = {
        'seeds': [],
        'afterstates': [],
        'scores': [],
        'actions': []
    }
    
    games_played = 0
    start_time = time.time()
    
    pbar = tqdm(total=num_states, desc="Collecting states")
    
    # precompile the JIT function
    run_collection_game(worker_values, 0, target_log2)
    
    while len(collected_data['seeds']) < num_states:
        seed = np.random.randint(0, 2**31 - 1)
        reached, afterstate, score, actions, step_idx, board = run_collection_game(worker_values, seed, target_log2)
        games_played += 1
        
        if reached:
            collected_data['seeds'].append(seed)
            collected_data['afterstates'].append(afterstate)
            collected_data['scores'].append(score)
            collected_data['actions'].append(actions.copy())
            pbar.update(1)
            
    pbar.close()
    
    duration = time.time() - start_time
    print(f"\nCollection complete in {duration:.1f}s")
    print(f"Total games played: {games_played}")
    print(f"Success rate: {num_states / games_played * 100:.2f}%")
    
    # save states
    # convert actions to obj array and save in npz
    actions_obj_array = np.empty(num_states, dtype=object)
    for i, a in enumerate(collected_data['actions']):
        actions_obj_array[i] = a
        
    out_file = f"afterstates_{target_tile}.npz"
    np.savez_compressed(
        out_file, 
        seeds=np.array(collected_data['seeds'], dtype=np.int32),
        afterstates=np.array(collected_data['afterstates'], dtype=np.uint64),
        scores=np.array(collected_data['scores'], dtype=np.uint32),
        actions=actions_obj_array
    )
    print(f"Saved to {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile", type=int, default=16384, help="Target tile to collect states for")
    parser.add_argument("--count", type=int, default=1000, help="Number of states to collect")
    parser.add_argument("--model", type=str, default="models/compiled/2048_ntuple_weights.npz", help="Path to model weights")
    args = parser.parse_args()
    
    collect_states(args.tile, args.count, args.model)
