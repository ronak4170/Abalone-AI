import torch
import random
import numpy as np
from ..grid import AbaloneGrid
from ..config import initialize
from .pvs_with_net import pvs
from .move_encoder import encode_move
from .state_converter import abalone_grid_to_tensor

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def self_play_game(model, replay_buffer, max_depth=2, temp=1.0):
    board = AbaloneGrid(initialize("mini"))
    states = []
    policies = []
    current_players = []
    
    turn = True  # True = White, False = Black

    while not board.query.check_win(True) and not board.query.check_win(False):
        state_tensor = abalone_grid_to_tensor(board, turn)
        
        legal_moves = list(board.moves(turn))
        if not legal_moves:
            break  # No legal moves = loss

        scores = []
        move_encodings = []

        for move in legal_moves:
            child = board.deep_copy()
            child.move(*move)
            val, _ = pvs(child, not turn, -float('inf'), float('inf'), max_depth, model)
            scores.append(val)
            move_encodings.append(encode_move(move[0], move[1]))

        # Turn scores into policy target
        scores = np.array(scores, dtype=np.float32)
        probs = softmax(scores / temp)

        policy_vector = np.zeros(len(move_encodings) + 1)  # pad if needed
        for idx, prob in zip(move_encodings, probs):
            if idx != -1:
                policy_vector[idx] = prob

        # Save data
        states.append(state_tensor)
        policies.append(torch.tensor(policy_vector, dtype=torch.float32))
        current_players.append(turn)

        # Choose move based on probs
        move_idx = np.random.choice(len(legal_moves), p=probs)
        board.move(*legal_moves[move_idx])
        turn = not turn

    # Game result: 1 if WHITE won, 0 if BLACK won
    winner = True if board.query.check_win(True) else False

    for s, p, player in zip(states, policies, current_players):
        result = 1.0 if player == winner else 0.0
        replay_buffer.add(s, p, result)

    return winner