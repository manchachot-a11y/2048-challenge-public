import numpy as np
import time
from envs.FastSGAI_2048 import FastSGAI_2048
import train_mp
from train_mp import load_model, play_expectimax_move, MODEL_FILE

def evaluate_model(num_games=10, depth=3):
    train_mp.shared_s1 = train_mp.mp.RawArray(train_mp.ctypes.c_double, 4 * 16777216)
    train_mp.shared_s2 = train_mp.mp.RawArray(train_mp.ctypes.c_double, 4 * 16777216)
    train_mp.TABLE_6_STAGE_1 = np.frombuffer(train_mp.shared_s1, dtype=np.float64)
    train_mp.TABLE_6_STAGE_2 = np.frombuffer(train_mp.shared_s2, dtype=np.float64)

    if not load_model():
        print("Could not load trained model weights")
        return

    # initialize global table references for the main thread
    train_mp.worker_s1 = train_mp.TABLE_6_STAGE_1
    train_mp.worker_s2 = train_mp.TABLE_6_STAGE_2

    print(f"Starting Evaluation: {num_games} games using {depth}-ply Expectimax Search")
    env = FastSGAI_2048()
    scores = []
    max_tiles = []

    for ep in range(1, num_games + 1):
        env.reset()
        start_time = time.time()
        moves = 0
        
        while not env.game_over:
            # use expectimax to explicitly simulate all spawns and chain reactions
            action = play_expectimax_move(env.board_tuple, depth=depth)
            env.step(action)
            moves += 1
            if moves % 1000 == 0:
                print(f"  [Game {ep}] Moves: {moves:4d} | Score: {env.total_score:7d} | Max Tile: {max(env.board_tuple):5d}", flush=True)

        duration = time.time() - start_time
        final_score = env.total_score
        max_tile = max(env.board_tuple)
        scores.append(final_score)
        max_tiles.append(max_tile)

        print(f"Game {ep}/{num_games} | Score: {final_score:7d} | Max Tile: {max_tile:5d} | Moves: {moves:4d} | Time: {duration:.1f}s", flush=True)

    print("\nEval Results")
    print(f"Average Score: {np.mean(scores):.1f}")
    print(f"Max Score: {np.max(scores)}")
    print(f"Max Tile Reached: {np.max(max_tiles)}")

if __name__ == "__main__":
    evaluate_model(num_games=10, depth=2)
