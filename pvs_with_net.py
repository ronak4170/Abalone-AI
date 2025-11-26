import torch
from .state_converter import abalone_grid_to_tensor

def pvs(board, turn, alpha, beta, depth, model):
    """Principal Variation Search with neural network evaluation"""
    if depth == 0:
        # Use neural network evaluation
        state_tensor = abalone_grid_to_tensor(board, turn)
        state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension
        with torch.no_grad():
            _, value = model(state_tensor)
            return value.item(), None

    if board.query.check_win(True):
        return float('inf'), None
    if board.query.check_win(False):
        return -float('inf'), None

    legal_moves = list(board.moves(turn))
    if not legal_moves:
        return -float('inf'), None

    best_move = None
    best_value = -float('inf')
    first_move = True

    for move in legal_moves:
        child = board.deep_copy()
        child.move(*move)

        if first_move:
            value, _ = pvs(child, not turn, -beta, -alpha, depth - 1, model)
            value = -value
            first_move = False
        else:
            value, _ = pvs(child, not turn, -alpha - 1, -alpha, depth - 1, model)
            value = -value
            if alpha < value < beta:
                value, _ = pvs(child, not turn, -beta, -value, depth - 1, model)
                value = -value

        if value > best_value:
            best_value = value
            best_move = move

        alpha = max(alpha, value)
        if alpha >= beta:
            break

    return best_value, best_move