import numpy as np
from numba import njit, float64, uint64, int64
from constants import PATTERNS_6, MSTD_THRESHOLDS, TILE_DOWNGRADE_THRESHOLD, pattern_to_shape

# build n-tuple network offset table to fit fit tables in worker_values without overlap
SHAPE_OFFSETS = np.array([s * 16777216 for s in pattern_to_shape], dtype=np.int64)

# create 64 bit luts
ROW_LEFT_TABLE = np.zeros(65536, dtype=np.uint64)
ROW_RIGHT_TABLE = np.zeros(65536, dtype=np.uint64)
COL_UP_TABLE = np.zeros(65536, dtype=np.uint64)
COL_DOWN_TABLE = np.zeros(65536, dtype=np.uint64)
# score return luts
SCORE_LEFT_TABLE = np.zeros(65536, dtype=np.uint32)
SCORE_RIGHT_TABLE = np.zeros(65536, dtype=np.uint32)
SCORE_UP_TABLE = np.zeros(65536, dtype=np.uint32)
SCORE_DOWN_TABLE = np.zeros(65536, dtype=np.uint32)

def _cascade_left(row_tuple: tuple[int, int, int, int]):
    board = list(row_tuple)
    score = 0
    for main in range(1, 4):
        if board[main] == 0:
            continue
        for inner in range(main - 1, -1, -1):
            if board[inner] == 0:
                board[inner] = board[inner + 1]
                board[inner + 1] = 0
            elif board[inner] == board[inner + 1]:
                board[inner] += 1  # log2 merge
                score += (1 << board[inner])
                board[inner + 1] = 0
            else:
                break
    return tuple(board), score

def _init_luts():
    for i in range(65536):
        t0 = (i >> 0) & 0xF
        t1 = (i >> 4) & 0xF
        t2 = (i >> 8) & 0xF
        t3 = (i >> 12) & 0xF
        
        # L
        r_left, s_left = _cascade_left((t0, t1, t2, t3))
        ROW_LEFT_TABLE[i] = (r_left[0]) | (r_left[1] << 4) | (r_left[2] << 8) | (r_left[3] << 12)
        SCORE_LEFT_TABLE[i] = s_left
        
        # R
        r_right, s_right = _cascade_left((t3, t2, t1, t0))
        r_right = r_right[::-1]
        ROW_RIGHT_TABLE[i] = (r_right[0]) | (r_right[1] << 4) | (r_right[2] << 8) | (r_right[3] << 12)
        SCORE_RIGHT_TABLE[i] = s_right
        
        # U
        r_up, s_up = _cascade_left((t0, t1, t2, t3))
        COL_UP_TABLE[i] = (r_up[0]) | (r_up[1] << 16) | (r_up[2] << 32) | (r_up[3] << 48)
        SCORE_UP_TABLE[i] = s_up
        
        # D
        r_down, s_down = _cascade_left((t3, t2, t1, t0))
        r_down = r_down[::-1]
        COL_DOWN_TABLE[i] = (r_down[0]) | (r_down[1] << 16) | (r_down[2] << 32) | (r_down[3] << 48)
        SCORE_DOWN_TABLE[i] = s_down

_init_luts()

@njit(cache=True)
def execute_move(board, action):
    """
    Executes a move on a 64-bit integer board
    Returns (new_board, reward). If invalid, new_board == board and reward == 0.
    """
    new_board = np.uint64(0)
    reward = np.uint32(0)
    
    if action == 2:  # LEFT
        r0 = (board >> 0) & 0xFFFF
        r1 = (board >> 16) & 0xFFFF
        r2 = (board >> 32) & 0xFFFF
        r3 = (board >> 48) & 0xFFFF
        new_board = ROW_LEFT_TABLE[r0] | (ROW_LEFT_TABLE[r1] << 16) | (ROW_LEFT_TABLE[r2] << 32) | (ROW_LEFT_TABLE[r3] << 48)
        reward = SCORE_LEFT_TABLE[r0] + SCORE_LEFT_TABLE[r1] + SCORE_LEFT_TABLE[r2] + SCORE_LEFT_TABLE[r3]
        
    elif action == 3:  # RIGHT
        r0 = (board >> 0) & 0xFFFF
        r1 = (board >> 16) & 0xFFFF
        r2 = (board >> 32) & 0xFFFF
        r3 = (board >> 48) & 0xFFFF
        new_board = ROW_RIGHT_TABLE[r0] | (ROW_RIGHT_TABLE[r1] << 16) | (ROW_RIGHT_TABLE[r2] << 32) | (ROW_RIGHT_TABLE[r3] << 48)
        reward = SCORE_RIGHT_TABLE[r0] + SCORE_RIGHT_TABLE[r1] + SCORE_RIGHT_TABLE[r2] + SCORE_RIGHT_TABLE[r3]
        
    elif action == 0:  # UP
        c0 = ((board >> 0) & 0xF) | ((board >> 12) & 0xF0) | ((board >> 24) & 0xF00) | ((board >> 36) & 0xF000)
        c1 = ((board >> 4) & 0xF) | ((board >> 16) & 0xF0) | ((board >> 28) & 0xF00) | ((board >> 40) & 0xF000)
        c2 = ((board >> 8) & 0xF) | ((board >> 20) & 0xF0) | ((board >> 32) & 0xF00) | ((board >> 44) & 0xF000)
        c3 = ((board >> 12) & 0xF) | ((board >> 24) & 0xF0) | ((board >> 36) & 0xF00) | ((board >> 48) & 0xF000)
        new_board = COL_UP_TABLE[c0] | (COL_UP_TABLE[c1] << 4) | (COL_UP_TABLE[c2] << 8) | (COL_UP_TABLE[c3] << 12)
        reward = SCORE_UP_TABLE[c0] + SCORE_UP_TABLE[c1] + SCORE_UP_TABLE[c2] + SCORE_UP_TABLE[c3]
        
    elif action == 1:  # DOWN
        c0 = ((board >> 0) & 0xF) | ((board >> 12) & 0xF0) | ((board >> 24) & 0xF00) | ((board >> 36) & 0xF000)
        c1 = ((board >> 4) & 0xF) | ((board >> 16) & 0xF0) | ((board >> 28) & 0xF00) | ((board >> 40) & 0xF000)
        c2 = ((board >> 8) & 0xF) | ((board >> 20) & 0xF0) | ((board >> 32) & 0xF00) | ((board >> 44) & 0xF000)
        c3 = ((board >> 12) & 0xF) | ((board >> 24) & 0xF0) | ((board >> 36) & 0xF00) | ((board >> 48) & 0xF000)
        new_board = COL_DOWN_TABLE[c0] | (COL_DOWN_TABLE[c1] << 4) | (COL_DOWN_TABLE[c2] << 8) | (COL_DOWN_TABLE[c3] << 12)
        reward = SCORE_DOWN_TABLE[c0] + SCORE_DOWN_TABLE[c1] + SCORE_DOWN_TABLE[c2] + SCORE_DOWN_TABLE[c3]
        
    return new_board, reward

@njit(cache=True)
def get_empty_tiles(board):
    empty = np.zeros(16, dtype=np.int32)
    count = 0
    for i in range(16):
        if ((board >> (i * 4)) & 0xF) == 0:
            empty[count] = i
            count += 1
    return empty[:count]

@njit(cache=True)
def add_random_tile(board):
    empty = get_empty_tiles(board)
    if len(empty) == 0:
        return board
    
    idx = empty[np.random.randint(0, len(empty))]
    val = 1 if np.random.random() < 0.5 else 2
    return board | (np.uint64(val) << (idx * 4))

@njit(cache=True)
def get_value(board, worker_values, stage_idx):
    # tile downgrading
    max_tile = 0
    for i in range(16):
        t = (board >> (i * 4)) & 0xF
        if t > max_tile:
            max_tile = t
            
    if max_tile >= TILE_DOWNGRADE_THRESHOLD:
        downgraded_board = np.uint64(0)
        for i in range(16):
            t = (board >> (i * 4)) & 0xF
            if t > 0:
                downgraded_board |= (np.uint64(t - 1) << (i * 4))
        board = downgraded_board

    val = 0.0
    for i in range(len(PATTERNS_6)):
        p0 = PATTERNS_6[i, 0]
        p1 = PATTERNS_6[i, 1]
        p2 = PATTERNS_6[i, 2]
        p3 = PATTERNS_6[i, 3]
        p4 = PATTERNS_6[i, 4]
        p5 = PATTERNS_6[i, 5]
        
        t0 = (board >> (p0 * 4)) & 0xF
        t1 = (board >> (p1 * 4)) & 0xF
        t2 = (board >> (p2 * 4)) & 0xF
        t3 = (board >> (p3 * 4)) & 0xF
        t4 = (board >> (p4 * 4)) & 0xF
        t5 = (board >> (p5 * 4)) & 0xF
        
        idx = (t0 << 20) | (t1 << 16) | (t2 << 12) | (t3 << 8) | (t4 << 4) | t5
        idx += SHAPE_OFFSETS[i]
        
        val += worker_values[stage_idx, idx]
    return val

@njit(cache=True)
def play_greedy_move(board, worker_values, stage_idx):
    best_score = -np.inf
    best_action = 0
    for action in range(4):
        afterstate, reward = execute_move(board, action)
        if afterstate != board:
            value = reward + get_value(afterstate, worker_values, stage_idx)
            if value > best_score:
                best_score = value
                best_action = action
    return best_action

@njit(cache=True)
def update_weights(history_boards, history_rewards, history_stages, worker_values, worker_accum, worker_updvu, LAMBDA, use_tc):
    z = 0.0
    r = 0.0
    v = 0.0
    
    n_steps = len(history_boards)
    TOTAL_TUPLE_EVALS = len(PATTERNS_6)
    
    for i in range(n_steps - 1, -1, -1):
        z = r + (LAMBDA * z + (1.0 - LAMBDA) * v)
        board = history_boards[i]
        reward = history_rewards[i]
        stage_idx = history_stages[i]
        r = reward
        
        v_old = get_value(board, worker_values, stage_idx)
        
        if use_tc:
            error = (z - v_old) / TOTAL_TUPLE_EVALS
            abs_error = np.abs(error)
            for j in range(TOTAL_TUPLE_EVALS):
                p0 = PATTERNS_6[j, 0]
                p1 = PATTERNS_6[j, 1]
                p2 = PATTERNS_6[j, 2]
                p3 = PATTERNS_6[j, 3]
                p4 = PATTERNS_6[j, 4]
                p5 = PATTERNS_6[j, 5]
                t0 = (board >> (p0 * 4)) & 0xF
                t1 = (board >> (p1 * 4)) & 0xF
                t2 = (board >> (p2 * 4)) & 0xF
                t3 = (board >> (p3 * 4)) & 0xF
                t4 = (board >> (p4 * 4)) & 0xF
                t5 = (board >> (p5 * 4)) & 0xF
                idx = (t0 << 20) | (t1 << 16) | (t2 << 12) | (t3 << 8) | (t4 << 4) | t5
                idx += SHAPE_OFFSETS[j]
                
                a = worker_accum[stage_idx, idx]
                u = worker_updvu[stage_idx, idx]
                tc_rate = np.abs(a) / u if u != 0 else 1.0
                
                worker_values[stage_idx, idx] += error * tc_rate
                worker_accum[stage_idx, idx] += error
                worker_updvu[stage_idx, idx] += abs_error
        else:
            delta = (0.1 / TOTAL_TUPLE_EVALS) * (z - v_old)
            for j in range(TOTAL_TUPLE_EVALS):
                p0 = PATTERNS_6[j, 0]
                p1 = PATTERNS_6[j, 1]
                p2 = PATTERNS_6[j, 2]
                p3 = PATTERNS_6[j, 3]
                p4 = PATTERNS_6[j, 4]
                p5 = PATTERNS_6[j, 5]
                t0 = (board >> (p0 * 4)) & 0xF
                t1 = (board >> (p1 * 4)) & 0xF
                t2 = (board >> (p2 * 4)) & 0xF
                t3 = (board >> (p3 * 4)) & 0xF
                t4 = (board >> (p4 * 4)) & 0xF
                t5 = (board >> (p5 * 4)) & 0xF
                idx = (t0 << 20) | (t1 << 16) | (t2 << 12) | (t3 << 8) | (t4 << 4) | t5
                idx += SHAPE_OFFSETS[j]
                
                worker_values[stage_idx, idx] += delta
                
        v = get_value(board, worker_values, stage_idx)

@njit(float64(uint64, float64[:, ::1], int64, int64), cache=True)
def expectimax_afterstate_depth(board, worker_values, depth, stage_idx):
    """
    General depth Expectimax search over afterstate TD networks.
    board is an AFTERSTATE.
    get_value is ONLY evaluated on afterstates at depth == 0.
    """
    if depth == 0:
        return get_value(board, worker_values, stage_idx)
    
    empty_indices = []
    for i in range(16):
        if ((board >> (i * 4)) & 0xF) == 0:
            empty_indices.append(i)
            
    if len(empty_indices) == 0:
        return get_value(board, worker_values, stage_idx)
        
    expected_val = 0.0
    for idx in empty_indices:
        # spawn 2 (90%)
        s2 = board | (np.uint64(1) << (idx * 4))
        best_s2 = -np.inf
        has_s2 = False
        for a2 in range(4):
            after2, r2 = execute_move(s2, a2)
            if after2 != s2:
                has_s2 = True
                v2 = r2 + expectimax_afterstate_depth(after2, worker_values, depth - 1, stage_idx)
                if v2 > best_s2: best_s2 = v2
        if not has_s2: best_s2 = 0.0
        expected_val += 0.9 * best_s2
        
        # spawn 4 (10%)
        s4 = board | (np.uint64(2) << (idx * 4))
        best_s4 = -np.inf
        has_s4 = False
        for a2 in range(4):
            after2, r2 = execute_move(s4, a2)
            if after2 != s4:
                has_s4 = True
                v2 = r2 + expectimax_afterstate_depth(after2, worker_values, depth - 1, stage_idx)
                if v2 > best_s4: best_s4 = v2
        if not has_s4: best_s4 = 0.0
        expected_val += 0.1 * best_s4
        
    return expected_val / len(empty_indices)

@njit(cache=True)
def play_expectimax_move(board, worker_values, depth, stage_idx):
    best_score = -np.inf
    best_action = 0
    for action in range(4):
        afterstate, reward = execute_move(board, action)
        if afterstate != board:
            value = reward + expectimax_afterstate_depth(afterstate, worker_values, depth - 1, stage_idx)
            if value > best_score:
                best_score = value
                best_action = action
    return best_action

@njit(cache=True)
def get_stage_idx(board):
    max_tile = 0
    for i in range(16):
        t = (board >> (i * 4)) & 0xF
        if t > max_tile:
            max_tile = t
    stage = 0
    if max_tile >= MSTD_THRESHOLDS[0]:
        stage = 1
    return stage


@njit(cache=True)
def run_training_episodes(num_episodes, worker_values, worker_accum, worker_updvu, LAMBDA, use_tc):
    local_scores = np.zeros(num_episodes, dtype=np.uint32)
    max_steps = 20000
    
    # Pre-allocate arrays for history
    history_boards = np.zeros(max_steps, dtype=np.uint64)
    history_rewards = np.zeros(max_steps, dtype=np.float64)
    history_stages = np.zeros(max_steps, dtype=np.int32)
    
    # NEW: Track best episode history
    best_chunk_score = 0
    best_boards = np.zeros(max_steps, dtype=np.uint64)
    best_len = 0
    
    for ep in range(num_episodes):
        # Init board with 2 random tiles
        board = np.uint64(0)
        board = add_random_tile(board)
        board = add_random_tile(board)
        
        total_score = 0
        step_idx = 0
        
        while True:
            stage_idx = get_stage_idx(board)
            action = play_greedy_move(board, worker_values, stage_idx)
            afterstate, reward = execute_move(board, action)
            
            # Stop if no move or max steps reached
            if afterstate == board or step_idx >= max_steps:
                break  
                
            history_boards[step_idx] = afterstate
            history_rewards[step_idx] = reward
            history_stages[step_idx] = stage_idx
            step_idx += 1
            
            board = add_random_tile(afterstate)
            total_score += reward
            
        update_weights(history_boards[:step_idx], history_rewards[:step_idx], history_stages[:step_idx],
                       worker_values, worker_accum, worker_updvu, LAMBDA, use_tc)
        
        local_scores[ep] = total_score
        
        # save if best chunk
        if total_score > best_chunk_score:
            best_chunk_score = total_score
            best_boards[:step_idx] = history_boards[:step_idx]
            best_len = step_idx
            
    # return both the scores and the best history
    return local_scores, best_boards[:best_len]
