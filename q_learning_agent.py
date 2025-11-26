import numpy as np
import random
from collections import defaultdict

class QLearningAgent:
    def __init__(self, learning_rate=0.1, discount_factor=0.95, epsilon=0.1):
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.grid_size = 3

    def get_state_key(self, board):
        # Convert board state to a string representation for the Q-table
        state = []
        for x in range(-self.grid_size + 1, self.grid_size):
            for z in range(-self.grid_size + 1, self.grid_size):
                if (x, z) in board:
                    state.append(str(board[(x, z)]))
                else:
                    state.append('None')
        return ','.join(state)

    def choose_action(self, board, available_moves):
        if random.random() < self.epsilon:  # Exploration
            return random.choice(available_moves) if available_moves else None
        
        # Exploitation
        state = self.get_state_key(board)
        q_values = {move: self.q_table[state][str(move)] for move in available_moves}
        return max(q_values.items(), key=lambda x: x[1])[0] if q_values else None

    def learn(self, state, action, reward, next_state):
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        
        # Get max Q-value for next state
        next_q = max(self.q_table[next_state_key].values()) if self.q_table[next_state_key] else 0
        
        # Current Q-value
        current_q = self.q_table[state_key][str(action)]
        
        # Q-learning update formula
        self.q_table[state_key][str(action)] = current_q + \
            self.lr * (reward + self.gamma * next_q - current_q)

    def get_reward(self, board, is_win):
        if is_win:
            return 100
        
        # Count remaining marbles
        own_marbles = sum(1 for v in board.values() if v == True)
        opponent_marbles = sum(1 for v in board.values() if v == False)
        
        # Basic reward based on marble difference
        return own_marbles - opponent_marbles

    def save_policy(self, filename):
        # Save Q-table to file
        with open(filename, 'w') as f:
            for state in self.q_table:
                for action, value in self.q_table[state].items():
                    f.write(f"{state}|{action}|{value}\n")

    def load_policy(self, filename):
        # Load Q-table from file
        try:
            with open(filename, 'r') as f:
                for line in f:
                    state, action, value = line.strip().split('|')
                    self.q_table[state][action] = float(value)
        except FileNotFoundError:
            print("No existing policy file found. Starting with empty Q-table.")