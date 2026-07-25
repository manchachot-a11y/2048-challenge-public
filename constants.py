LOG2_DICT = {0: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5, 64: 6, 128: 7, 256: 8, 512: 9, 1024: 10, 2048: 11, 4096: 12, 8192: 13, 16384: 14, 32768: 15}

base_6_shapes = [
    (0, 1, 2, 4, 5, 6),    # 2x3 rectangle on edge
    (4, 5, 6, 8, 9, 10),   # 2x3 rectangle in middle
    (0, 1, 2, 3, 4, 5),    # Knife shape on edge
    (4, 5, 6, 7, 8, 9),    # Knife shape in middle
]