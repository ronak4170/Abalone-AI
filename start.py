import os
import time
import math
import random as rnd
import json
from pyfiglet import Figlet

from abalone.grid import AbaloneGrid
import abalone.config as config
import abalone.ai.AI as ai
import abalone.ai.TT as tt
import abalone.ai.mcts as mcts
from timeit import default_timer as timer

# Add this import at the top with other imports
from abalone.grid import IllegalMove, Hex, HexBlock

def get_human_move(grid):
    while True:
        try:
            print("\nYour turn! Choose your move:")
            print("\nCoordinate Grid:")
            print("           (0,-4) (1,-4) (2,-4) (3,-4) (4,-4)")
            print("       (-1,-3) (0,-3) (1,-3) (2,-3) (3,-3) (4,-3)")
            print("   (-2,-2) (-1,-2) (0,-2) (1,-2) (2,-2) (3,-2) (4,-2)")
            print("(-3,-1) (-2,-1) (-1,-1) (0,-1) (1,-1) (2,-1) (3,-1) (4,-1)")
            print("(-4,0) (-3,0) (-2,0) (-1,0) (0,0) (1,0) (2,0) (3,0) (4,0)")
            print("   (-4,1) (-3,1) (-2,1) (-1,1) (0,1) (1,1) (2,1) (3,1)")
            print("       (-4,2) (-3,2) (-2,2) (-1,2) (0,2) (1,2) (2,2)")
            print("           (-4,3) (-3,3) (-2,3) (-1,3) (0,3) (1,3)")
            print("               (-4,4) (-3,4) (-2,4) (-1,4) (0,4)")
            
            print("\nCurrent board state:")
            print(grid.display)
            
            print("\nHow many marbles do you want to move? (1-3): ")
            num_marbles = int(input())
            
            if num_marbles < 1 or num_marbles > 3:
                print("Invalid number of marbles! Please choose 1-3")
                continue
            
            # Collect positions for all marbles
            positions = []
            for i in range(num_marbles):
                while True:
                    try:
                        print(f"\nEnter coordinates for marble {i+1}:")
                        print("Enter x coordinate:")
                        x = int(input("x: "))
                        print("Enter z coordinate:")
                        z = int(input("z: "))
                        
                        hex_pos = Hex(x, z)
                        
                        # Check if position is on the board
                        if hex_pos not in grid:
                            print("Position is not on the board!")
                            continue
                            
                        # Check if position has a white marble
                        if grid[hex_pos] != grid.WHITE:
                            print("Position must have your marble (W)!")
                            continue
                            
                        # Check if marbles are adjacent
                        if positions and not any(hex_pos.is_adjacent(p) for p in positions):
                            print("Marbles must be adjacent to each other!")
                            continue
                            
                        positions.append(hex_pos)
                        break
                        
                    except ValueError:
                        print("Invalid input! Please enter numbers only")
                        continue
            
            print("\nChoose direction:")
            print("1: Up-Right   (↗)  (1,-1)")
            print("2: Right      (→)  (1,0)")
            print("3: Down-Right (↘)  (0,1)")
            print("4: Down-Left  (↙)  (-1,1)")
            print("5: Left       (←)  (-1,0)")
            print("6: Up-Left    (↖)  (0,-1)")
            
            dir_choice = int(input("Direction (1-6): "))
            
            # Map direction choice to actual direction
            directions = {
                1: (1, -1),   # Up-Right
                2: (1, 0),    # Right
                3: (0, 1),   # Down-Right
                4: (-1, 1),   # Down-Left
                5: (-1, 0),   # Left
                6: (0, -1)     # Up-Left 
            }
            
            if dir_choice not in directions:
                print("Invalid direction! Please choose 1-6")
                continue
                
            direction = directions[dir_choice]
            
            # Create the move with multiple marbles
            block = HexBlock(tuple(positions))
            
            # Validate the move
            if not block.is_valid():
                print("Invalid marble arrangement! Marbles must be in a straight line")
                continue
                
            # Try the move
            grid_copy = grid.deep_copy()
            try:
                grid_copy.move(block, direction)
                return block, direction
            except IllegalMove as e:
                print(f"Invalid move: {str(e)}. Please try again")
            
        except ValueError:
            print("Invalid input! Please enter numbers only")
        except Exception as e:
            print(f"Error: {str(e)}. Please try again")

custom_fig = Figlet(font='big')
print(custom_fig.renderText('Abalone Engine'))

# Initialize the grid with the 'mini' opening
initial_position = config.initialize('mini')
grid = AbaloneGrid(initial_position)

print("Welcome to Abalone! You will play as White (W) against the AI (B)\n")
print("Select AI algorithm for Black:\n")
print("(1) MiniMax")
print("(2) Alpha-Beta")
print("(3) PVS")
print("(4) Alpha-Beta - TT/MO Optimized")
print("(5) PVS - TT/MO Optimized")
print("(6) Monte-Carlo Tree Search")

alg = input("\nSelect a number (1-6): ").strip()
depth = 3  # You can adjust this for AI difficulty

print("\nGame starting! You play as White (W)\n")
print(grid.display)

while True:
    # Human turn (White)
    print("\nYour turn (White):")
    block, direction = get_human_move(grid)
    grid.move(block, direction)
    
    print("\nYour move:")
    print(grid.display)
    
    # Check if human wins
    if grid.query.check_win(grid.WHITE):
        print("\nCongratulations! You win!")
        break
        
    # Add this function at the beginning of the file, after the imports
    def get_valid_ai_move(grid, alg, depth=3):
        while True:
            try:
                if alg == "1":
                    _, move = ai.minimax(grid, depth, grid.BLACK)
                elif alg == "2":
                    _, move = ai.alphabeta(grid, depth, grid.BLACK, -math.inf, math.inf)
                elif alg == "3":
                    _, move = ai.pvs(grid, grid.BLACK, -math.inf, math.inf, depth)
                elif alg == "4":
                    tt.initialize_keys()
                    _, move = tt.alphabeta(grid, depth, grid.BLACK, -math.inf, math.inf)
                elif alg == "5":
                    tt.initialize_keys()
                    _, move = tt.pvs(grid, grid.BLACK, -math.inf, math.inf, depth)
                elif alg == "6":
                    move = mcts.UCT(grid, 1000, grid.BLACK)
                
                if move is None:
                    # If no move is found, try random move
                    moves = list(grid.moves(grid.BLACK, rnd=True))
                    if not moves:
                        return None  # No moves available
                    move = moves[rnd.randint(0, len(moves) - 1)]
                return move
            except Exception as e:
                print(f"Error finding move: {e}. Trying again...")
                continue
    
     
    
    print("\nAI thinking...")
    move = get_valid_ai_move(grid, alg, depth)
            
    if move is None:
                print("Game over - No valid moves available")
                break
                
    grid.move(move[0], move[1])

    print("\nAI move:")
    print(grid.display)
    print(f"AI moved: {move}")
    
    # Check if AI wins
    if grid.query.check_win(grid.BLACK):
        print("\nGame Over! AI wins!")
        break