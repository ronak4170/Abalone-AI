import math
from collections import deque

node_count = 0

############################# MIN-MAX ##################################
# Depth-limited Minimax search
def minimax(board, depth, maximizer):
    if board.query.check_win(not maximizer):
        return -math.inf if maximizer else math.inf, -1
    elif depth == 0:
        return heuristic(board), -1

    if maximizer:
        score = -math.inf
        def shouldReplace(x): return x > score
    else:
        score = math.inf
        def shouldReplace(x): return x < score

    move = -1

    successors = board.moves(maximizer)

    for successor in successors:
        global node_count
        node_count = node_count + 1

        action = successor
        state = board.deep_copy()
        state.move(*action)

        temp = minimax(state, depth - 1, not maximizer)[0]
        if shouldReplace(temp):
            score = temp
            move = action

    return score, move

############################# ALPHA-BETA ##################################
# Depth-limited alphabeta search
def alphabeta(board, depth, maximizer, alpha, beta):
    if board.query.check_win(maximizer):
        return math.inf if maximizer else -math.inf, -1
    elif depth == 0:
        return heuristic(board), -1

    if maximizer:
        score = -math.inf
        def shouldReplace(x): return x > score
    else:
        score = math.inf
        def shouldReplace(x): return x < score

    move = -1

    successors = list(board.moves(maximizer))

    for successor in successors:
        global node_count
        node_count = node_count + 1

        action = successor
        state = board.deep_copy()
        state.move(*action)

        temp = alphabeta(state, depth - 1, not maximizer, alpha, beta)[0]
        
        if shouldReplace(temp):
            score = temp
            move = action
        if maximizer:
            alpha = max(alpha, temp)
        else:
            beta = min(beta, temp)
        if alpha >= beta:
            break

    return score, move

############################# PVS (Move Ordering) ############################
# Depth-limited principal variation search
# Global repetition counter
repetition_counter = {}

def is_repetition(zobrist_key):
    return repetition_counter.get(zobrist_key, 0) >= 3

def pvs(grid, depth, alpha, beta, maximizing_player, tt, zobrist_hasher, original_depth):
    zobrist_key = zobrist_hasher.hash(grid)

    # Update repetition counter
    repetition_counter[zobrist_key] = repetition_counter.get(zobrist_key, 0) + 1

    if is_repetition(zobrist_key):
        print(f"[REPEAT] Depth: {depth} | Repetition detected for key: {zobrist_key} | Applying -500 penalty", flush=True)
        repetition_counter[zobrist_key] -= 1  # Undo count after returning
        # Return penalty, negative if maximizing player to discourage repetition
        return (-500 if maximizing_player else 500)

    # Transposition table lookup
    entry = tt.lookup(zobrist_key)
    if entry and entry.depth >= depth:
        print(f"[TT HIT] Depth {depth} | Returning stored value: {entry.value}", flush=True)
        repetition_counter[zobrist_key] -= 1  # Clean up repetition count
        return entry.value

    print(f"[PVS] Depth: {depth} | Alpha: {alpha} | Beta: {beta} | Player: {'Max' if maximizing_player else 'Min'}", flush=True)

    if depth == 0 or grid.game_over():
        eval_score = evaluate(grid, maximizing_player)
        print(f"[EVAL] Leaf node reached. Depth: {depth} | Evaluation: {eval_score}", flush=True)
        repetition_counter[zobrist_key] -= 1
        return eval_score

    legal_moves = grid.get_legal_moves()
    if not legal_moves:
        print(f"[NO MOVES] Depth: {depth} | No legal moves available.", flush=True)
        repetition_counter[zobrist_key] -= 1
        return evaluate(grid, maximizing_player)

    best_value = float('-inf') if maximizing_player else float('inf')
    first = True

    for move in legal_moves:
        new_grid = grid.copy()
        new_grid.make_move(move)
        print(f"[MOVE] Depth: {depth} | Trying move: {move}", flush=True)

        if first:
            val = pvs(new_grid, depth - 1, alpha, beta, not maximizing_player, tt, zobrist_hasher, original_depth)
        else:
            val = pvs(new_grid, depth - 1, alpha, alpha + 1, not maximizing_player, tt, zobrist_hasher, original_depth)
            if alpha < val < beta:
                print(f"[RESEARCH] Depth: {depth} | Re-searching move: {move} with full window", flush=True)
                val = pvs(new_grid, depth - 1, val, beta, not maximizing_player, tt, zobrist_hasher, original_depth)

        print(f"[VALUE] Depth: {depth} | Move: {move} | Value: {val}", flush=True)

        if maximizing_player:
            if val > best_value:
                best_value = val
            if best_value > alpha:
                alpha = best_value
        else:
            if val < best_value:
                best_value = val
            if best_value < beta:
                beta = best_value

        if alpha >= beta:
            print(f"[PRUNE] Depth: {depth} | Alpha-Beta cutoff. Alpha: {alpha} | Beta: {beta}", flush=True)
            break

        first = False

    # Store in TT
    print(f"[TT STORE] Depth: {depth} | Storing value: {best_value}", flush=True)
    tt.store(zobrist_key, depth, best_value)

    repetition_counter[zobrist_key] -= 1  # Clean up repetition count
    return best_value

####################################### HEURISTIC ##########################################
def heuristic(board,maximizer):
    """Improved heuristic function for better board evaluation."""
    # For TT.py, we evaluate from BLACK's perspective (maximizer is False)
    return improved_heuristic(board, maximizer)

def evaluate(board, player):
    # Use your existing improved_heuristic which returns score from maximizer perspective (True == White)
    base_score = improved_heuristic(board, True)  # always from White's perspective
    
    # Return positive score if player is White (True), else invert for Black (False)
    return base_score if player == board.WHITE else -base_score


def improved_heuristic(board, is_maximizer):
    my_color = is_maximizer
    opp_color = not is_maximizer

    # Core material and position scores
    my_marbles = board.query.marbles(my_color, True)
    opp_marbles = board.query.marbles(opp_color, True)
    material_score = 500 * (my_marbles - opp_marbles)

    my_center_dist = board.query.center_proximity(my_color)
    opp_center_dist = board.query.center_proximity(opp_color)
    center_score = 200 * (opp_center_dist - my_center_dist)  # Increased weight for center control

    # Enhanced group evaluation
    my_groups = list(board.query.populations(my_color))
    opp_groups = list(board.query.populations(opp_color))
    
    # Strong edge avoidance and aggressive positioning
    edge_penalty = 0
    attack_bonus = 0
    for group in my_groups:
        for pos in group:
            # Severe penalty for edge proximity
            dist_from_edge = min(4 - abs(pos.x), 4 - abs(pos.z), 4 - abs(pos.y))
            if dist_from_edge <= 1:
                edge_penalty -= 90  # Increased edge penalty
            elif dist_from_edge == 2:
                edge_penalty -= 50  # Penalty for near-edge positions

            # Bonus for being close to opponent marbles
            for opp_group in opp_groups:
                for opp_pos in opp_group:
                    dist_to_opp = abs(pos.x - opp_pos.x) + abs(pos.z - opp_pos.z)
                    if dist_to_opp <= 2:
                        attack_bonus += 100 * (3 - dist_to_opp)  # Higher bonus for closer positions

    # Strategic formation evaluation
    formation_score = 0
    for group in my_groups:
        size = len(group)
        if size >= 2:
            # Calculate group's distance from center
            avg_x = sum(pos.x for pos in group) / size
            avg_z = sum(pos.z for pos in group) / size
            dist_from_center = abs(avg_x) + abs(avg_z)
            
            # Reward for strong formations away from edges
            if dist_from_center < 3:
                formation_score += 250 * size  # Bigger bonus for larger groups in good positions

            # Extra bonus for groups of 3 (optimal pushing size)
            if size == 3:
                formation_score += 400

    # Pushing potential evaluation
    push_potential = 0
    for my_group in my_groups:
        if len(my_group) >= 2:
            for opp_group in opp_groups:
                if len(my_group) > len(opp_group):
                    # Find closest positions between groups
                    min_dist = float('inf')
                    for my_pos in my_group:
                        for opp_pos in opp_group:
                            dist = abs(my_pos.x - opp_pos.x) + abs(my_pos.z - opp_pos.z)
                            min_dist = min(min_dist, dist)
                    
                    if min_dist <= 2:
                        # Higher bonus for advantageous pushing positions
                        push_potential += 200 * (len(my_group) - len(opp_group))

    # Combine all scores with adjusted weights
    total_score = (
        
        edge_penalty +      # Strong penalty for edge proximity
        attack_bonus +      # Reward for aggressive positioning
        formation_score +   # Reward for strong formations
        push_potential      # Reward for pushing opportunities
    )
    my_group_sizes = [len(pop) for pop in board.query.populations(my_color)]
    opp_group_sizes = [len(pop) for pop in board.query.populations(opp_color)]
    my_strong_groups = sum(1 for size in my_group_sizes if size >= 2)
    opp_strong_groups = sum(1 for size in opp_group_sizes if size >= 2)
    group_strength_score = 15 * (my_strong_groups - opp_strong_groups)

    # Defensive Formation: evaluate marble protection
    my_protected = sum(1 for pop in board.query.populations(my_color) if len(pop) >= 2)
    opp_protected = sum(1 for pop in board.query.populations(opp_color) if len(pop) >= 2)
    protection_score = 80 * (my_protected - opp_protected)

    # Territory Control: control of key board regions
    my_mean_pos = board.query.mean_position(my_color)
    opp_mean_pos = board.query.mean_position(opp_color)
    territory_score = 120 * (my_mean_pos.distance(Hex(0,0)) - opp_mean_pos.distance(Hex(0,0)))

    # Chase smaller groups: bonus for being close to opponent's smallest group
    chase_score = 600 * board.query.chase(my_color)

    # Combine all scores
    return (
        total_score+
        material_score +
        center_score +
        formation_score +
        group_strength_score +
        protection_score +
        territory_score +
        chase_score
    )
    
