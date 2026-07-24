import logging
import random
from enum import Enum
from typing import Dict, Tuple

import gymnasium
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pygame
from gymnasium import spaces

from utils.logger import logger

logger.setLevel(logging.INFO)

class Act2048(Enum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

LEFT_LUT = {}

def cascade_row_left(row: Tuple[int, int, int, int]) -> Tuple[Tuple[int, int, int, int], int]:
    board = list(row)
    score = 0

    for main in range(1, 4):
        if board[main] == 0:
            continue

        for inner in range(main - 1, -1, -1):
            if board[inner] == 0:
                board[inner] = board[inner + 1]
                board[inner + 1] = 0

            elif board[inner] == board[inner + 1]:
                board[inner] *= 2
                score += board[inner]
                board[inner + 1] = 0

            else:
                continue

    return tuple(board), score

def get_left_slide(row: Tuple[int, int, int, int]) -> Tuple[Tuple[int, int, int, int], int]:
    """Memorized lookup for row calculations."""
    if row not in LEFT_LUT:
        LEFT_LUT[row] = cascade_row_left(row)
    return LEFT_LUT[row]

def rebuild_from_cols(c1, c2, c3, c4) -> Tuple:
    """Reconstructs row-major 1D board tuple from column slices (each col is 4-element tuple)."""
    result = []
    for row_idx in range(4):
        result.extend([c1[row_idx], c2[row_idx], c3[row_idx], c4[row_idx]])
    return tuple(result)

class FastSGAI_2048(gymnasium.Env):
    metadata = {"render_modes": ["human", "rl-headless"], "render_fps": 4}

    def __init__(self, render_mode=None, num_rows: int = 4, num_cols: int = 4):
        self.num_rows = num_rows
        self.num_cols = num_cols
        
        # internal state is 1d tuple
        self.board_tuple = (0,) * 16
        
        self.total_score = 0
        self.game_over = False
        self.highest_tile = 0
        self.no_move_penalty = -10
        
        self.action_space = spaces.Discrete(len(Act2048))
        self.observation_space = spaces.Box(
            low=0, high=2**30, shape=(num_rows, num_cols), dtype=int
        )

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        
        # rendering references
        self.window_size = (400, 500)
        self.window = None
        self.clock = None
        self.font_ = None
        
        self.reset()

    def _get_obs(self):
        # convert back to 2d numpy array
        return np.array(self.board_tuple).reshape(self.num_rows, self.num_cols)

    def _get_info(self, action: str) -> Dict:
        return {
            "action": action,
            "total score": self.total_score,
            "highest tile": self.highest_tile,
            "game over": self.game_over,
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board_tuple = (0,) * 16
        self._add_new()
        self._add_new()
        
        self.total_score = 0
        self.game_over = False
        self.highest_tile = max(self.board_tuple)
        
        if self.render_mode == "human":
            self.render()
            
        return self._get_obs(), self._get_info("first_turn")

    def _add_new(self):
        """Matches original's random-consumption pattern (including failed attempts)."""
        new_val = random.choice([2, 4])
        idx = random.randint(0, 15)  # mimic random.choice(range(16))
        
        if self.board_tuple[idx] == 0:
            temp = list(self.board_tuple)
            temp[idx] = new_val
            self.board_tuple = tuple(temp)
        else:
            self._add_new()

    def step(self, action: int) -> Tuple:
        action_enum = Act2048(action)
        board_before = self.board_tuple
        step_score = 0
        
        if action_enum == Act2048.LEFT:
            r1, s1 = get_left_slide(self.board_tuple[0:4])
            r2, s2 = get_left_slide(self.board_tuple[4:8])
            r3, s3 = get_left_slide(self.board_tuple[8:12])
            r4, s4 = get_left_slide(self.board_tuple[12:16])
            self.board_tuple = r1 + r2 + r3 + r4
            step_score = s1 + s2 + s3 + s4
            
        elif action_enum == Act2048.RIGHT:
            r1, s1 = get_left_slide(self.board_tuple[0:4][::-1]); r1 = r1[::-1]
            r2, s2 = get_left_slide(self.board_tuple[4:8][::-1]); r2 = r2[::-1]
            r3, s3 = get_left_slide(self.board_tuple[8:12][::-1]); r3 = r3[::-1]
            r4, s4 = get_left_slide(self.board_tuple[12:16][::-1]); r4 = r4[::-1]
            self.board_tuple = r1 + r2 + r3 + r4
            step_score = s1 + s2 + s3 + s4
            
        elif action_enum == Act2048.UP:
            c1, s1 = get_left_slide(self.board_tuple[0::4])
            c2, s2 = get_left_slide(self.board_tuple[1::4])
            c3, s3 = get_left_slide(self.board_tuple[2::4])
            c4, s4 = get_left_slide(self.board_tuple[3::4])
            self.board_tuple = rebuild_from_cols(c1, c2, c3, c4)
            step_score = s1 + s2 + s3 + s4
            
        elif action_enum == Act2048.DOWN:
            c1, s1 = get_left_slide(self.board_tuple[0::4][::-1]); c1 = c1[::-1]
            c2, s2 = get_left_slide(self.board_tuple[1::4][::-1]); c2 = c2[::-1]
            c3, s3 = get_left_slide(self.board_tuple[2::4][::-1]); c3 = c3[::-1]
            c4, s4 = get_left_slide(self.board_tuple[3::4][::-1]); c4 = c4[::-1]
            self.board_tuple = rebuild_from_cols(c1, c2, c3, c4)
            step_score = s1 + s2 + s3 + s4

        board_changed = (board_before != self.board_tuple)
        has_empty = 0 in self.board_tuple

        if has_empty:
            self._add_new()
        
        if board_changed:
            reward = step_score
        else:
            reward = self.no_move_penalty
            
        self.total_score += reward
        self._is_game_over()
        self.highest_tile = max(self.board_tuple)
        
        if self.render_mode == "human":
            self.render()
            
        return self._get_obs(), reward, self.game_over, False, self._get_info(action_enum.name)

    def _is_game_over(self):
        if 0 in self.board_tuple:
            self.game_over = False
            return
            
        # fast horizontal check
        for i in range(0, 16, 4):
            if (self.board_tuple[i] == self.board_tuple[i+1] or 
                self.board_tuple[i+1] == self.board_tuple[i+2] or 
                self.board_tuple[i+2] == self.board_tuple[i+3]):
                self.game_over = False
                return
                
        # fast vertical check
        for i in range(12):
            if self.board_tuple[i] == self.board_tuple[i+4]:
                self.game_over = False
                return
                
        self.game_over = True

    def render(self):
        if self.render_mode == "human":
            self._render_frame()

    def _render_frame(self, return_rgb: bool = False):
        if self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(self.window_size)
            pygame.display.set_caption("2048-Avalanche")
            self.font_ = pygame.font.SysFont("Verdana", 35, bold=True)
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        # Set up color map
        cmap_ = plt.get_cmap("YlOrBr")
        norm_scale_ = mpl.colors.Normalize(vmin=0, vmax=4096, clip=True)

        # Draw initial board
        pygame.draw.rect(self.window, (200, 170, 150), [0, 0, 400, 400], 0, 5)
        pygame.draw.rect(self.window, (0, 0, 0), [0, 400, 400, 100], 0, 5)
        score_text = self.font_.render(
            f"Total Score: {self.total_score}", 1, (240, 240, 0)
        )
        self.window.blit(score_text, (10, 410))

        for idx, value in enumerate(self.board_tuple):
            row = idx // self.num_cols
            col = idx % self.num_cols
            if value > 16:
                text_color = (255, 255, 255)
            else:
                text_color = (110, 110, 110)
            value_color = cmap_(norm_scale_(value))
            pygame.draw.rect(
                self.window, value_color, [col * 95 + 20, row * 95 + 20, 75, 75], 0, 5
            )
            value_text = self.font_.render(str(value), True, text_color)
            text_rect = value_text.get_rect(center=(col * 95 + 55, row * 95 + 55))
            self.window.blit(value_text, text_rect)
            pygame.draw.rect(
                self.window, "black", [col * 95 + 20, row * 95 + 20, 75, 75], 2, 5
            )

        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])

        if return_rgb:
            rgb_frame_dump = np.transpose(
                np.array(pygame.surfarray.pixels3d(self.window)), axes=(1, 0, 2)
            )
            return rgb_frame_dump

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
