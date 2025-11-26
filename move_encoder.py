import itertools 
from ..grid import Hex, HexBlock
import abalone.config as config 

# Directions (dx, dz) 
DIRECTIONS = [(1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1)] 

# Precompute legal positions in mini/standard Abalone board 
GRID_RADIUS = 4 
ALL_HEXES = [Hex(x, z) for x in range(-GRID_RADIUS, GRID_RADIUS + 1) 
                        for z in range(-GRID_RADIUS, GRID_RADIUS + 1) 
                        if -x - z >= -GRID_RADIUS and -x - z <= GRID_RADIUS] 

# Holds encoding: (HexBlock, direction) → index 
move_to_index = {} 
index_to_move = {} 

def generate_all_moves(): 
    idx = 0 
    for group_size in [1, 2, 3]: 
        for combo in itertools.combinations(ALL_HEXES, group_size): 
            try: 
                block = HexBlock(combo) 
                if not block.is_valid(): 
                    continue 
                for direction in DIRECTIONS: 
                    move_to_index[(block, direction)] = idx 
                    index_to_move[idx] = (block, direction) 
                    idx += 1 
            except: 
                continue 

generate_all_moves() 
TOTAL_MOVE_SPACE = len(move_to_index) 

def encode_move(block, direction): 
    return move_to_index.get((block, direction), -1)  # -1 = invalid 

def decode_move(index): 
    return index_to_move.get(index, None)  # None = invalid