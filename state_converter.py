import torch
import numpy as np
from ..grid import Hex
from .move_encoder import encode_move, TOTAL_MOVE_SPACE

def abalone_grid_to_tensor(grid, current_player, grid_radius=4):
    """
    Converts the AbaloneGrid into a 3×9×9 tensor:
    - Channel 0: current player's marbles
    - Channel 1: opponent's marbles
    - Channel 2: 1 for occupied, -1 for empty, 0 for invalid
    """
    size = 9  # fixed 9x9 tensor
    tensor = np.zeros((3, size, size), dtype=np.float32)

    # Get marble positions through query interface
    current_marbles = grid.query.marbles(current_player)
    opponent_marbles = grid.query.marbles(not current_player)

    for x in range(-grid_radius, grid_radius + 1):
        for z in range(-grid_radius, grid_radius + 1):
            y = -x - z
            if abs(y) > grid_radius:
                continue  # skip invalid hex

            i = x + grid_radius  # convert to 0-indexed
            j = z + grid_radius

            hex_pos = Hex(x, z)
            
            # Check if position is valid on the board
            if hex_pos in grid.query.board():
                # Mark as empty by default
                tensor[2, i, j] = -1
                
                # Check for marbles
                if hex_pos in current_marbles:
                    tensor[0, i, j] = 1
                    tensor[2, i, j] = 1
                elif hex_pos in opponent_marbles:
                    tensor[1, i, j] = 1
                    tensor[2, i, j] = 1

    return torch.from_numpy(tensor)

def get_legal_moves_mask(grid, current_player):
    """
    Creates a binary mask for legal moves
    """
    mask = np.zeros(TOTAL_MOVE_SPACE, dtype=np.float32)
    
    # Get all legal moves
    legal_moves = list(grid.moves(current_player))
    
    # Set corresponding indices to 1
    for move in legal_moves:
        block, direction = move
        move_index = encode_move(block, direction)
        if move_index >= 0:  # Only valid moves
            mask[move_index] = 1
            
    return torch.from_numpy(mask)