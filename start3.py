import os
import math
import pygame
import time
from pyfiglet import Figlet

from abalone.grid import AbaloneGrid, Hex
import abalone.config as config
import abalone.ai.AI as ai
import abalone.ai.TT as tt
import abalone.ai.mcts as mcts

# Pygame init
pygame.init()

# Constants
WINDOW_SIZE = (800, 600)
HEX_RADIUS = 30
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)
YELLOW = (255, 255, 0)
BG_COLOR = (200, 200, 200)


class AbaloneAIVsAIGUI:
    def __init__(self, white_alg, white_depth, black_alg, black_depth):
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption('Abalone AI vs AI')
        self.clock = pygame.time.Clock()

        initial_position = config.initialize('mini')
        self.grid = AbaloneGrid(initial_position)

        self.game_over = False
        self.winner = None
        self.current_score = 0


        self.white_alg = white_alg
        self.white_depth = white_depth
        self.black_alg = black_alg
        self.black_depth = black_depth

    def hex_to_pixel(self, hex):
        x = WINDOW_SIZE[0]/2 + (HEX_RADIUS * 1.5 * hex.x)
        y = WINDOW_SIZE[1]/2 + (HEX_RADIUS * math.sqrt(3) * (hex.z + hex.x/2))
        return int(x), int(y)

    def draw_hex(self, hex, color):
        center = self.hex_to_pixel(hex)
        points = []
        for i in range(6):
            angle = math.pi/3 * i
            x = center[0] + HEX_RADIUS * math.cos(angle)
            y = center[1] + HEX_RADIUS * math.sin(angle)
            points.append((int(x), int(y)))

        pygame.draw.polygon(self.screen, color, points)
        pygame.draw.polygon(self.screen, BLACK, points, 2)

    def draw_board(self):
        self.screen.fill(BG_COLOR)
        for hex in self.grid:
            color = GRAY
            if self.grid[hex] == self.grid.WHITE:
                color = WHITE
            elif self.grid[hex] == self.grid.BLACK:
                color = BLACK
            self.draw_hex(hex, color)

        # Display evaluation score
        font = pygame.font.Font(None, 36)
        turn_text = "White" if self.current_turn == self.grid.WHITE else "Black"
        score_text = font.render(f"{turn_text} Eval Score: {self.current_score:.2f}", True, BLACK)
        self.screen.blit(score_text, (10, 10))


    def run_game(self):
        turn = self.grid.WHITE
        move_counter = 0  

        while not self.game_over and move_counter < 50:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            self.current_turn = turn


            self.draw_board()
            pygame.display.flip() 
            pygame.display.set_caption(f"Abalone AI vs AI - Turn: {'White' if turn else 'Black'}")

            if turn == self.grid.WHITE:
                score, move = self.get_ai_move(self.white_alg, self.white_depth, self.grid.WHITE)
            else:
                score, move = self.get_ai_move(self.black_alg, self.black_depth, self.grid.BLACK)

            self.current_score = score  # <--- Update for both players here

            if move:
                self.grid.move(move[0], move[1])
                if self.grid.query.check_win(turn):
                    self.game_over = True
                    self.winner = "White" if turn else "Black"
                    print(f"{self.winner} wins!")
            else:
                print("No valid moves!")

            self.draw_board()
            self.clock.tick(1)  # One move per second
            turn = not turn
            move_counter += 1


        if not self.game_over:
                print("Maximum number of moves reached. Game ends in a draw.")

            # Game Over
        font = pygame.font.Font(None, 74)
        text = font.render(f"{self.winner} Wins!" if self.winner else "Draw", True, (0, 128, 255))
        text_rect = text.get_rect(center=(WINDOW_SIZE[0]/2, 50))
        self.screen.blit(text, text_rect)
        pygame.display.flip()

            # Wait to exit
        time.sleep(5)
        pygame.quit()

    def get_ai_move(self, alg, depth, player):
     if alg == "1":
        score, move = ai.minimax(self.grid, depth, player)
     elif alg == "2":
        score, move = ai.alphabeta(self.grid, depth, player, -math.inf, math.inf)
     elif alg == "3":
        score, move = ai.pvs(self.grid, player, -math.inf, math.inf, depth)
     elif alg == "4":
        tt.initialize_keys()
        score, move = tt.alphabeta(self.grid, depth, player, -math.inf, math.inf)
     elif alg == "5":
        tt.initialize_keys()
        tt.current_search_depth = 0
        tt.max_depth_reached = depth
        score, move = tt.pvs(self.grid, player, -math.inf, math.inf, depth)
     elif alg == "6":
        move = mcts.UCT(self.grid, 1000, player)
        score = 0  # MCTS doesn’t give score, you can skip or assign dummy
     else:
        move, score = None, None
     return score, move



if __name__ == '__main__':
    custom_fig = Figlet(font='big')
    print(custom_fig.renderText('Abalone AI vs AI'))

    print("Select algorithm for White:")
    print("(1) MiniMax\n(2) Alpha-Beta\n(3) PVS\n(4) Alpha-Beta + TT\n(5) PVS + TT\n(6) MCTS")
    white_alg = input("White AI algorithm (1-6): ").strip()
    white_depth = int(input("White AI depth: ").strip())

    print("\nSelect algorithm for Black:")
    print("(1) MiniMax\n(2) Alpha-Beta\n(3) PVS\n(4) Alpha-Beta + TT\n(5) PVS + TT\n(6) MCTS")
    black_alg = input("Black AI algorithm (1-6): ").strip()
    black_depth = int(input("Black AI depth: ").strip())

    game = AbaloneAIVsAIGUI(white_alg, white_depth, black_alg, black_depth)
    game.run_game()
