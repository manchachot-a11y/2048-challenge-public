LOG2_DICT = {0: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7, 256: 8, 512: 9, 1024: 10, 2048: 11, 4096: 12, 8192: 13, 16384: 14, 32768: 15}

base_6_shapes = [
    (0, 1, 2, 4, 5, 6),    
    (4, 5, 6, 8, 9, 10),  
    (0, 1, 2, 3, 4, 5),    
    (2, 3, 4, 5, 6, 9),    
    (0, 1, 2, 5, 9, 10),   
    (3, 4, 5, 6, 7, 8),    
    (1, 3, 4, 5, 6, 7),   
    (0, 1, 4, 8, 9, 10),   
]

import numpy as np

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

all_6_patterns = []
pattern_to_shape = []  # tracks which base shape index each pattern belongs to
MSTD_THRESHOLDS = (14,)  # log2 for 16384 (Stage 0 if max < 16384, Stage 1 if max >= 16384)
TILE_DOWNGRADE_THRESHOLD = 15  # log2 for 32768
NUM_STAGES = len(MSTD_THRESHOLDS) + 1
for shape_idx, base in enumerate(base_6_shapes):
    syms = get_rotations_and_flips(base)
    for s in syms:
        all_6_patterns.append(s)
        pattern_to_shape.append(shape_idx)

PATTERNS_6 = np.array(all_6_patterns, dtype=np.int64)
NUM_WEIGHTS = len(base_6_shapes) * 16777216