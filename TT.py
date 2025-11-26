'''
Transposition table algorithms
'''
import random
import math
import csv
from ..grid import Hex  # Add this import line

################################# TRANSPOSITION TABLE #################################
node_count = 0
zobrist = [[[0]*9]*9]*2
table = {}

def initialize_keys():
    '''
    Generate Zobrist hash keys
    '''
    for p in range(0,2):
        for x in range(-4, 5):
            for z in range(-4, 5):
                zobrist[p][x + 4][z + 4] = random.getrandbits(64)- 2**63

def get_key(board):
    '''
    Get the state at the key
    '''
    key = 0
    # Get black and white marbles through the query interface
    black_marbles = board.query.marbles(board.BLACK)
    white_marbles = board.query.marbles(board.WHITE)
    
    # Process black marbles (player 0)
    for coord in black_marbles:
        x = coord[0]
        z = coord[1]
        key ^= zobrist[0][x + 4][z + 4]
    
    # Process white marbles (player 1)
    for coord in white_marbles:
        x = coord[0]
        z = coord[1]
        key ^= zobrist[1][x + 4][z + 4]
    
    return key

def output():
    '''
    Output file
    '''
    open('transposition_table.txt', 'w').close()
    w = csv.writer(open("transposition_table.txt", "w"))
    for key, val in table.items():
        w.writerow([key, val])

########################################################################################

############################# ALPHA-BETA + MOVE ORDER ##################################
# Depth-limited alphabeta search
def alphabeta(board, depth, maximizer, alpha, beta):
    tt_entry = {'move': None, 'value': None, 'flag': None, 'depth': None}
    key = get_key(board.deep_copy(True))
    
    # lookup
    if key in table and table[key]['depth'] >= depth:
        tt_entry = table[key]
        move, flag, value = tt_entry['move'], tt_entry['flag'], tt_entry['value']

        if flag == 'lower':
            return max(alpha, value), move
        elif flag == 'upper':
            return min(beta, value), move
    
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
    successors = sorted(successors, key=lambda x: len(x[0]), reverse=True)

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
    
    # store
    tt_entry['value'] = score
    tt_entry['move'] = move
    if score <= alpha:
        tt_entry['flag'] = 'upper'
    elif score >= beta:
        tt_entry['flag'] = 'lower'
    
    tt_entry['depth'] = depth

    table[key] = tt_entry
    return score, move

################################ PVS + MOVE ORDER ##################################
# Depth-limited principal variation search
# Add at the start of the file, after imports
current_search_depth = 0
max_depth_reached = 0
repetition_counter = {}

def is_repetition(zobrist_key):
    return repetition_counter.get(zobrist_key, 0) >= 3

def pvs(board, maximizer, alpha, beta, depth):
    global node_count, current_search_depth, max_depth_reached
    
    # Update depth tracking
    current_search_depth = max_depth_reached - depth + 1
    max_depth_reached = max(max_depth_reached, current_search_depth)
    
    # Print current depth status
    print(f"\rSearching depth {current_search_depth}/{max_depth_reached}", end="", flush=True)
    
    # Get stored position if available
    key = get_key(board)
    
    # Repetition detection
    repetition_counter[key] = repetition_counter.get(key, 0) + 1
    if is_repetition(key):
        print(f"[REPEAT] Depth: {depth} | Repetition detected for key: {key} | Applying -500 penalty", flush=True)
        repetition_counter[key] -= 1
        return (-500 if maximizer else 500), -1

    tt_entry = table.get(key)
    if tt_entry and tt_entry['depth'] >= depth:
        if tt_entry['flag'] == 'exact':
            repetition_counter[key] -= 1
            return tt_entry['value'], tt_entry['move']
        elif tt_entry['flag'] == 'lower':
            alpha = max(alpha, tt_entry['value'])
        elif tt_entry['flag'] == 'upper':
            beta = min(beta, tt_entry['value'])
        if alpha >= beta:
            repetition_counter[key] -= 1
            return tt_entry['value'], tt_entry['move']

    if board.query.check_win(maximizer):
        repetition_counter[key] -= 1
        return (10000 if maximizer else -10000), -1  # Increased win/loss value
    elif depth == 0:
        val = improved_heuristic(board, maximizer)
        repetition_counter[key] -= 1
        return val, -1  # Use improved_heuristic directly
    
    if maximizer:
        score = -math.inf
        def shouldReplace(x): return x > score
    else:
        score = math.inf
        def shouldReplace(x): return x < score
    
    move = -1
    
    # Sort moves by potential value (prioritize captures and center moves)
    successors = list(board.moves(maximizer))
    def move_value(move):
        block, direction = move
        return (len(block) * 10 +  # Prefer larger groups
                sum(abs(h.x) + abs(h.z) for h in block))  # Prefer center positions
    successors = sorted(successors, key=move_value, reverse=True)

    for idx, successor in enumerate(successors):
        node_count = node_count + 1  # This line will now work correctly

        action = successor
        child = board.deep_copy()
        child.move(*action)

        if idx == 0:
            temp = -pvs(child, not maximizer, -beta, -alpha, depth - 1)[0]
        else:
            temp = -pvs(child, not maximizer, -alpha - 1, -alpha, depth - 1)[0]
            if temp > alpha and temp < beta:
                temp = -pvs(child, not maximizer, -beta, -temp, depth - 1)[0]
        
        if shouldReplace(temp):
            score = temp
            move = action
        alpha = max(alpha, score)
        if alpha >= beta:
            break

    # Store position in transposition table
    tt_entry = {}
    tt_entry['value'] = score
    tt_entry['move'] = move
    tt_entry['depth'] = depth
    
    # Corrected flag assignment:
    if score >= beta:
        tt_entry['flag'] = 'lower'  # Beta cutoff — lower bound
    elif score <= alpha:
        tt_entry['flag'] = 'upper'  # Alpha cutoff — upper bound
    else:
        tt_entry['flag'] = 'exact'
    
    table[key] = tt_entry

    repetition_counter[key] -= 1  # Clean up repetition count before returning
    return score, move


####################################### HEURISTIC ##########################################
def heuristic(board,maximizer):
    """Improved heuristic function for better board evaluation."""
    # For TT.py, we evaluate from BLACK's perspective (maximizer is False)
    return improved_heuristic(board, maximizer)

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
                edge_penalty -= 80  # Penalty for near-edge positions

            # Bonus for being close to opponent marbles
            for opp_group in opp_groups:
                for opp_pos in opp_group:
                    dist_to_opp = abs(pos.x - opp_pos.x) + abs(pos.z - opp_pos.z)
                    if dist_to_opp <= 2:
                        attack_bonus += 200 * (3 - dist_to_opp)  # Higher bonus for closer positions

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
                formation_score += 25 * size  # Bigger bonus for larger groups in good positions

            # Extra bonus for groups of 3 (optimal pushing size)
            if size == 3:
                formation_score += 40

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
    protection_score = 8 * (my_protected - opp_protected)

    # Territory Control: control of key board regions
    my_mean_pos = board.query.mean_position(my_color)
    opp_mean_pos = board.query.mean_position(opp_color)
    territory_score = 120 * (my_mean_pos.distance(Hex(0,0)) - opp_mean_pos.distance(Hex(0,0)))

    # Chase smaller groups: bonus for being close to opponent's smallest group
    chase_score = 6 * board.query.chase(my_color)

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