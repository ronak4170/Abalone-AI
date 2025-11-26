import os
import math
import pygame
import random as rnd
from pyfiglet import Figlet

from abalone.grid import AbaloneGrid, IllegalMove, Hex, HexBlock
import abalone.config as config
import abalone.ai.AI as ai
import abalone.ai.TT as tt
import abalone.ai.mcts as mcts

# Initialize Pygame
pygame.init()

# Constants
WINDOW_SIZE = (800, 600)
HEX_RADIUS = 30
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
BG_COLOR = (200, 200, 200)

class AbaloneGUI:
    def __init__(self):
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption('Abalone')
        self.clock = pygame.time.Clock()
        
        # Initialize the game grid
        initial_position = config.initialize('mini')
        self.grid = AbaloneGrid(initial_position)
        
        # Game state variables
        self.selected_marbles = set()  # Change from single marble to set of marbles
        self.dragging = False
        self.valid_moves = set()
        self.game_over = False
        self.winner = None
        
        # AI setup
        self.ai_algorithm = "2"  # Default to Alpha-Beta
        self.ai_depth = 2
    
    def hex_to_pixel(self, hex):
        x = WINDOW_SIZE[0]/2 + (HEX_RADIUS * 1.5 * hex.x)
        y = WINDOW_SIZE[1]/2 + (HEX_RADIUS * math.sqrt(3) * (hex.z + hex.x/2))
        return (int(x), int(y))
    
    def pixel_to_hex(self, pos):
        x = (pos[0] - WINDOW_SIZE[0]/2) / (HEX_RADIUS * 1.5)
        z = (pos[1] - WINDOW_SIZE[1]/2) / (HEX_RADIUS * math.sqrt(3)) - x/2
        return Hex(round(x), round(z))
    
    def draw_hex(self, hex, color, highlight=False):
        center = self.hex_to_pixel(hex)
        points = []
        for i in range(6):
            angle = math.pi/3 * i
            x = center[0] + HEX_RADIUS * math.cos(angle)
            y = center[1] + HEX_RADIUS * math.sin(angle)
            points.append((int(x), int(y)))
        
        pygame.draw.polygon(self.screen, color, points)
        if highlight:
            pygame.draw.polygon(self.screen, YELLOW, points, 3)
        else:
            pygame.draw.polygon(self.screen, BLACK, points, 2)
    
    def get_valid_moves(self, marbles):
        valid_moves = set()
        if not marbles:
            return valid_moves
    
        # Sort marbles to ensure consistent block formation
        sorted_marbles = sorted(marbles, key=lambda h: (h.x, h.z))
        block = HexBlock(sorted_marbles)
        if not block.is_valid():
            return valid_moves
    
        # Check all six directions
        for dx, dz in [(1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1)]:
            direction = (dx, dz)
            try:
                # Sort marbles based on direction
                sorted_block = block.sorted(direction)
                
                # Get the front marble based on direction
                if dx == -1:  # Left direction
                    front_marble = min(sorted_block, key=lambda h: h.x)
                elif dx == 1:  # Right direction
                    front_marble = max(sorted_block, key=lambda h: h.x)
                elif dz == 1:  # Down direction
                    front_marble = max(sorted_block, key=lambda h: h.z)
                elif dz == -1:  # Up direction
                    front_marble = min(sorted_block, key=lambda h: h.z)
                else:
                    front_marble = sorted_block[-1]
                
                target = Hex(front_marble.x + dx, front_marble.z + dz)
                
                if target in self.grid:
                    # Empty space - valid move
                    if self.grid[target] is None:
                        valid_moves.add(target)
                        continue
    
                    # Check for pushing opponent's pieces
                    if self.grid[target] == (not self.grid.WHITE):  # Fixed enemy check
                        # Get our strength in this direction
                        our_strength = len(sorted_block)
                        
                        # Count opponent's pieces in line
                        opponent_pieces = []
                        next_hex = target
                        while (next_hex in self.grid and 
                               self.grid[next_hex] == (not self.grid.WHITE)):  # Fixed enemy check
                            opponent_pieces.append(next_hex)
                            next_hex = Hex(next_hex.x + dx, next_hex.z + dz)
                        
                        # Check if we can push (we have more pieces than opponent)
                        if our_strength > len(opponent_pieces):
                            # The space after the last opponent piece must be empty or off the board
                            push_target = Hex(opponent_pieces[-1].x + dx, opponent_pieces[-1].z + dz)
                            if push_target not in self.grid or self.grid[push_target] is None:
                                valid_moves.add(target)
    
            except (ValueError, IndexError):
                continue
    
        return valid_moves

    def handle_click(self, pos):
        clicked_hex = self.pixel_to_hex(pos)
        
        if clicked_hex not in self.grid:
            return
        
        # If clicking a white marble
        if self.grid[clicked_hex] == self.grid.WHITE:
            # If already selected, deselect it
            if clicked_hex in self.selected_marbles:
                self.selected_marbles.remove(clicked_hex)
            # If less than 3 marbles are selected, try to add it
            elif len(self.selected_marbles) < 3:
                # Try to add the marble to selection
                self.selected_marbles.add(clicked_hex)
                
                # Only validate block if more than one marble is selected
                if len(self.selected_marbles) > 1:
                    try:
                        # Sort marbles to ensure consistent block formation
                        sorted_marbles = sorted(self.selected_marbles, key=lambda h: (h.x, h.z))
                        # Check if marbles form a valid line (adjacent and in line)
                        block = HexBlock(sorted_marbles)
                        if not block.is_valid():
                            self.selected_marbles.remove(clicked_hex)
                    except (IllegalMove, ValueError):
                        self.selected_marbles.remove(clicked_hex)
            
            # Update valid moves for current selection
            self.valid_moves = self.get_valid_moves(self.selected_marbles)
            self.dragging = bool(self.selected_marbles)
        
        # If clicking a valid move location with selected marbles
        elif self.selected_marbles and clicked_hex in self.valid_moves:
            try:
                # Create a block with all selected marbles
                block = HexBlock(sorted(self.selected_marbles, key=lambda h: (h.x, h.z)))
                
                # Calculate direction based on the clicked target position
                # For downward movement, use the last marble instead of the first
                if clicked_hex.z > next(iter(self.selected_marbles)).z:  # Moving downward
                    base_marble = max(self.selected_marbles, key=lambda h: h.z)
                else:  # Moving in other directions
                    base_marble = min(self.selected_marbles, key=lambda h: (h.x, h.z))
                
                direction = base_marble.direction(clicked_hex)
                
                # Make the move with all selected marbles
                self.grid.move(block, direction)
                
                # Reset selection
                self.selected_marbles.clear()
                self.valid_moves.clear()
                self.dragging = False
                
                # Check for win
                if self.grid.query.check_win(self.grid.WHITE):
                    self.game_over = True
                    self.winner = "Human"
                    return
                
                # AI turn
                print("AI thinking...")
                if self.ai_algorithm == "1":
                    _, move = ai.minimax(self.grid, self.ai_depth, self.grid.BLACK)
                elif self.ai_algorithm == "2":
                    _, move = ai.alphabeta(self.grid, self.ai_depth, self.grid.BLACK, -math.inf, math.inf)
                elif self.ai_algorithm == "3":
                    _, move = ai.pvs(self.grid, self.grid.BLACK, -math.inf, math.inf, self.ai_depth)
                elif self.ai_algorithm == "4":
                    tt.initialize_keys()
                    _, move = tt.alphabeta(self.grid, self.ai_depth, self.grid.BLACK, -math.inf, math.inf)
                elif self.ai_algorithm == "5":
                    tt.initialize_keys()
                    tt.current_search_depth = 0  # Reset depth tracking
                    tt.max_depth_reached = self.ai_depth  # Set maximum depth
                    print(f"\nStarting PVS search with depth {self.ai_depth}")
                    _, move = tt.pvs(self.grid, self.grid.BLACK, -math.inf, math.inf, self.ai_depth)
                    print("\nSearch complete")  # New line after depth tracking
                else:  # algorithm 6
                    move = mcts.UCT(self.grid, 1000, self.grid.BLACK)
                
                if move:
                    self.grid.move(move[0], move[1])
                    if self.grid.query.check_win(self.grid.BLACK):
                        self.game_over = True
                        self.winner = "AI"
                
            except IllegalMove as e:
                print(f"Invalid move: {str(e)}")
                self.selected_marbles.clear()
                self.valid_moves.clear()
                self.dragging = False

    def draw_board(self):
        self.screen.fill(BG_COLOR)
        
        # Draw all hexes
        for hex in self.grid:
            color = GRAY
            highlight = False
            
            if self.grid[hex] == self.grid.WHITE:
                color = WHITE
                if hex in self.selected_marbles:
                    highlight = True
            elif self.grid[hex] == self.grid.BLACK:
                color = BLACK
            
            if hex in self.valid_moves:
                color = YELLOW
            
            self.draw_hex(hex, color, highlight)
        
        pygame.display.flip()
    
    def run(self):
        # Show AI algorithm selection
        print("Select AI algorithm:")
        print("(1) MiniMax")
        print("(2) Alpha-Beta")
        print("(3) PVS")
        print("(4) Alpha-Beta - TT/MO Optimized")
        print("(5) PVS - TT/MO Optimized")
        print("(6) Monte-Carlo Tree Search")
        self.ai_algorithm = input("Select algorithm (1-6): ").strip()
        
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and not self.game_over:
                    self.handle_click(event.pos)
                elif event.type == pygame.MOUSEBUTTONUP:
                    self.dragging = False
            
            self.draw_board()
            
            if self.game_over:
                font = pygame.font.Font(None, 74)
                text = font.render(f"{self.winner} Wins!", True, BLUE)
                text_rect = text.get_rect(center=(WINDOW_SIZE[0]/2, 50))
                self.screen.blit(text, text_rect)
                pygame.display.flip()
            
            self.clock.tick(60)
        
        pygame.quit()

if __name__ == '__main__':
    game = AbaloneGUI()
    game.run()