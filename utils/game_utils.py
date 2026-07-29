from envs.FastSGAI_2048 import get_left_slide, rebuild_from_cols
import numpy as np
from constants import LOG2_DICT

LOG2_ARRAY = np.zeros(65537, dtype=np.int32)
for val, log_val in LOG2_DICT.items():
    if val <= 65536:
        LOG2_ARRAY[val] = log_val

def simulate_fast_move(board_tuple, action):
    """
    Executes a slide on the 1d tuple and returns (new_board_tuple, reward)
    This method does not spawn a random tile.
    0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
    """
    if action == 2: # LEFT
        r1, s1 = get_left_slide(board_tuple[0:4])
        r2, s2 = get_left_slide(board_tuple[4:8])
        r3, s3 = get_left_slide(board_tuple[8:12])
        r4, s4 = get_left_slide(board_tuple[12:16])
        return r1 + r2 + r3 + r4, s1 + s2 + s3 + s4
        
    elif action == 3: # RIGHT
        r1, s1 = get_left_slide(board_tuple[0:4][::-1]); r1 = r1[::-1]
        r2, s2 = get_left_slide(board_tuple[4:8][::-1]); r2 = r2[::-1]
        r3, s3 = get_left_slide(board_tuple[8:12][::-1]); r3 = r3[::-1]
        r4, s4 = get_left_slide(board_tuple[12:16][::-1]); r4 = r4[::-1]
        return r1 + r2 + r3 + r4, s1 + s2 + s3 + s4
        
    elif action == 0: # UP
        c1, s1 = get_left_slide(board_tuple[0::4])
        c2, s2 = get_left_slide(board_tuple[1::4])
        c3, s3 = get_left_slide(board_tuple[2::4])
        c4, s4 = get_left_slide(board_tuple[3::4])
        return rebuild_from_cols(c1, c2, c3, c4), s1 + s2 + s3 + s4
        
    elif action == 1: # DOWN
        c1, s1 = get_left_slide(board_tuple[0::4][::-1]); c1 = c1[::-1]
        c2, s2 = get_left_slide(board_tuple[1::4][::-1]); c2 = c2[::-1]
        c3, s3 = get_left_slide(board_tuple[2::4][::-1]); c3 = c3[::-1]
        c4, s4 = get_left_slide(board_tuple[3::4][::-1]); c4 = c4[::-1]
        return rebuild_from_cols(c1, c2, c3, c4), s1 + s2 + s3 + s4

def board_to_log2(board):
    return LOG2_ARRAY[list(board)]


def board_to_uint64(board_tuple):
    res = np.uint64(0)
    for i in range(16):
        val = board_tuple[i]
        log2_val = LOG2_ARRAY[val]
        res |= (np.uint64(log2_val) << (i * 4))
    return res

def tuple_to_index(t):
    if len(t) == 6:
        return (t[0] << 20) | (t[1] << 16) | (t[2] << 12) | (t[3] << 8) | (t[4] << 4) | t[5]
    else:  # 4-tuple
        return (t[0] << 12) | (t[1] << 8) | (t[2] << 4) | t[3]