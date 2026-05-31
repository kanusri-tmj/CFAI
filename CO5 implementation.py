# ============================================================
#   CO5 — Probabilistic Reasoning Under Uncertainty
#   PROJECT 19: Intelligent Tic-Tac-Toe Gaming Agent
#   Topics: Probability Review · Bayes Rule
#           Bayesian Networks (Structure, CPT)
#           Variable Elimination (Worked Examples)
#           Belief Propagation Intuition
#           Rejection Sampling · Likelihood Weighting
#           Markov Chains & HMM (Tracking Opponent State)
#           Sensor Fusion Reasoning
#           Uncertainty-Aware Decisions (Expected Utility)
# ============================================================

import random
import math
from typing import List, Dict, Tuple, Optional

# ============================================================
# PRETTY PRINT HELPERS
# ============================================================

CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
MAGENTA = "\033[95m"
BOLD    = "\033[1m"
RESET   = "\033[0m"
WHITE   = "\033[97m"
BLUE    = "\033[94m"
DIM     = "\033[2m"

def section(title: str) -> None:
    width = 58
    print(f"\n{CYAN}{'═' * width}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{CYAN}{'═' * width}{RESET}")

def info(label: str, value: str) -> None:
    print(f"  {YELLOW}▸ {RESET}{WHITE}{label:<36}{RESET}{GREEN}{value}{RESET}")

def prob_bar(label: str, p: float, width: int = 30) -> None:
    filled = int(p * width)
    bar = f"{GREEN}{'█' * filled}{DIM}{'░' * (width - filled)}{RESET}"
    print(f"  {CYAN}{label:<22}{RESET} {bar} {YELLOW}{p:.3f}{RESET}")

def display_board(board: List[str]) -> None:
    print(f"  {CYAN}  ╔═══╦═══╦═══╗{RESET}")
    for row in range(3):
        cells = []
        for col in range(3):
            v = board[row*3+col]
            cells.append(f"{RED} X {RESET}" if v=="X"
                         else f"{BLUE} O {RESET}" if v=="O"
                         else f"{DIM} {row*3+col} {RESET}")
        print(f"  {CYAN}  ║{RESET}{cells[0]}{CYAN}║{RESET}{cells[1]}{CYAN}║{RESET}{cells[2]}{CYAN}║{RESET}")
        if row < 2:
            print(f"  {CYAN}  ╠═══╬═══╬═══╣{RESET}")
    print(f"  {CYAN}  ╚═══╩═══╩═══╝{RESET}\n")

# ============================================================
# WIN / BOARD HELPERS
# ============================================================

WIN_PATTERNS: List[Tuple[int,int,int]] = [
    (0,1,2),(3,4,5),(6,7,8),
    (0,3,6),(1,4,7),(2,5,8),
    (0,4,8),(2,4,6)
]

def is_winner(board: List[str], p: str) -> bool:
    return any(board[a]==board[b]==board[c]==p for a,b,c in WIN_PATTERNS)

def get_empty(board: List[str]) -> List[int]:
    return [i for i,v in enumerate(board) if v==" "]

# ============================================================
# BAYES RULE
# ============================================================

def bayes_theorem(prior: float, likelihood: float, evidence: float) -> float:
    """P(H|E) = P(E|H) * P(H) / P(E)"""
    if evidence == 0:
        return 0.0
    return (likelihood * prior) / evidence

def display_bayes_rule(board: List[str], player: str) -> Dict[int, float]:
    section("BAYES RULE — P(Best Move | Board State)")
    print(f"  {WHITE}Formula: P(H|E) = P(E|H) × P(H) / P(E){RESET}")
    print(f"  {WHITE}H = 'Cell i is best move'    E = 'Current board observation'{RESET}\n")

    empty_cells = get_empty(board)

    # Prior: center > corner > edge
    cell_type = {
        4: ("Center",  0.40),
        0: ("Corner",  0.15), 2: ("Corner",  0.15),
        6: ("Corner",  0.15), 8: ("Corner",  0.15),
        1: ("Edge",    0.08), 3: ("Edge",    0.08),
        5: ("Edge",    0.08), 7: ("Edge",    0.08),
    }

    posteriors: Dict[int, float] = {}

    for cell in empty_cells:
        ctype, prior = cell_type.get(cell, ("Edge", 0.08))

        # Likelihood: how often does playing here lead to a win line opportunity?
        test = board[:]
        test[cell] = player
        win_lines = sum(
            1 for a,b,c in WIN_PATTERNS
            if cell in (a,b,c) and test[a] != ("O" if player=="X" else "X")
               and test[b] != ("O" if player=="X" else "X")
               and test[c] != ("O" if player=="X" else "X")
        )
        likelihood = min(1.0, win_lines / 8.0)

        evidence = 0.35   # P(observing this board) — normalisation constant

        posterior = bayes_theorem(prior, likelihood, evidence)
        posteriors[cell] = posterior

        print(f"  {CYAN}  Cell {cell} ({ctype:<7}){RESET}  "
              f"Prior={YELLOW}{prior:.2f}{RESET}  "
              f"Likelihood={MAGENTA}{likelihood:.2f}{RESET}  "
              f"Posterior={GREEN}{posterior:.3f}{RESET}")

    best = max(posteriors, key=lambda c: posteriors[c])
    print(f"\n  {BOLD}Bayesian Best Move: Cell {YELLOW}{best}{RESET}  "
          f"(P={GREEN}{posteriors[best]:.3f}{RESET})")
    return posteriors

# ============================================================
# BAYESIAN NETWORK
# ============================================================

def display_bayesian_network() -> None:
    section("BAYESIAN NETWORK — Structure & CPT")
    print(f"  {WHITE}Nodes (Random Variables):{RESET}\n")

    nodes = [
        ("Opponent Skill",  "Root",   "Low(0.4) / High(0.6)"),
        ("Opponent Move",   "Child",  "Depends on Skill + Board"),
        ("Board Danger",    "Child",  "Depends on Opponent Move"),
        ("Agent Response",  "Leaf",   "Depends on Board Danger"),
    ]
    for name, role, cpt in nodes:
        print(f"  {CYAN}  ◆ {BOLD}{name:<20}{RESET}{CYAN}  [{role}]{RESET}  CPT: {DIM}{cpt}{RESET}")

    print(f"\n  {WHITE}Network structure (edges = conditional dependencies):{RESET}")
    print(f"  {YELLOW}  Opponent Skill{RESET}")
    print(f"  {YELLOW}       ↓{RESET}")
    print(f"  {YELLOW}  Opponent Move  ←  Board State{RESET}")
    print(f"  {YELLOW}       ↓{RESET}")
    print(f"  {YELLOW}  Board Danger{RESET}")
    print(f"  {YELLOW}       ↓{RESET}")
    print(f"  {YELLOW}  Agent Response{RESET}")

    print(f"\n  {WHITE}CPT: P(Opponent Move = Threatening | Skill=High) = {GREEN}0.75{RESET}")
    print(f"  {WHITE}CPT: P(Opponent Move = Threatening | Skill=Low)  = {GREEN}0.30{RESET}")
    print(f"  {WHITE}CPT: P(Board Danger | Threatening)               = {GREEN}0.80{RESET}")
    print(f"  {WHITE}CPT: P(Board Danger | Not Threatening)           = {GREEN}0.15{RESET}")

# ============================================================
# VARIABLE ELIMINATION
# ============================================================

def variable_elimination() -> None:
    section("VARIABLE ELIMINATION — Worked Example")
    print(f"  {WHITE}Query: P(Agent wins | Board Danger observed){RESET}")
    print(f"  {WHITE}Hidden variable to eliminate: Opponent Skill{RESET}\n")

    # P(Skill)
    p_skill_high = 0.6
    p_skill_low  = 0.4

    # P(Threatening | Skill)
    p_threat_high = 0.75
    p_threat_low  = 0.30

    # P(Danger | Threatening)
    p_danger_threat    = 0.80
    p_danger_no_threat = 0.15

    # P(Win | Danger)
    p_win_danger    = 0.40
    p_win_no_danger = 0.85

    print(f"  {YELLOW}Step 1: Sum out Opponent Skill (eliminate){RESET}")
    p_threat = (p_skill_high * p_threat_high +
                p_skill_low  * p_threat_low)
    print(f"  {WHITE}  P(Threatening) = {p_skill_high}×{p_threat_high} + {p_skill_low}×{p_threat_low} = {GREEN}{p_threat:.3f}{RESET}")

    print(f"\n  {YELLOW}Step 2: Compute P(Danger){RESET}")
    p_danger = (p_threat * p_danger_threat +
                (1-p_threat) * p_danger_no_threat)
    print(f"  {WHITE}  P(Danger) = {p_threat:.3f}×{p_danger_threat} + {1-p_threat:.3f}×{p_danger_no_threat} = {GREEN}{p_danger:.3f}{RESET}")

    print(f"\n  {YELLOW}Step 3: Compute P(Win | Danger observed=True){RESET}")
    # P(Win, Danger) / P(Danger)
    p_win_and_danger = p_win_danger * p_danger
    p_win_given_danger = p_win_and_danger / p_danger if p_danger > 0 else 0
    print(f"  {WHITE}  P(Win|Danger) = P(Win,Danger)/P(Danger) = {p_win_and_danger:.3f}/{p_danger:.3f} = {GREEN}{p_win_given_danger:.3f}{RESET}")

    print(f"\n  {BOLD}Result: Agent wins with probability {GREEN}{p_win_given_danger:.3f}{RESET} when board is dangerous.")

# ============================================================
# BELIEF PROPAGATION
# ============================================================

def belief_propagation(board: List[str]) -> None:
    section("BELIEF PROPAGATION — Intuition")
    print(f"  {WHITE}Messages propagate along edges of the Bayesian Network.{RESET}")
    print(f"  {WHITE}Each node updates its belief based on incoming messages.{RESET}\n")

    # Simulate messages for each cell
    opponent = "O"
    for a,b,c in WIN_PATTERNS:
        line = [board[a], board[b], board[c]]
        o_count = line.count(opponent)
        if o_count == 2 and " " in line:
            threat_cell = [a,b,c][line.index(" ")]
            belief = 0.95
            prob_bar(f"Threat at cell {threat_cell}", belief)
        elif o_count == 1:
            for cell in (a,b,c):
                if board[cell] == " ":
                    belief = 0.30
                    prob_bar(f"Potential at cell {cell}", belief)
                    break

    print(f"\n  {GREEN}✔  High-belief cells should be prioritised for blocking.{RESET}")

# ============================================================
# REJECTION SAMPLING
# ============================================================

def rejection_sampling(board: List[str], player: str,
                        n_samples: int = 5000) -> Dict[int, float]:
    section("REJECTION SAMPLING — Monte Carlo Move Estimation")
    print(f"  {WHITE}Sample random games; accept only those matching board state.{RESET}")
    print(f"  {WHITE}Samples: {n_samples}{RESET}\n")

    empty_cells = get_empty(board)
    win_counts: Dict[int, int] = {c: 0 for c in empty_cells}
    accepted = 0

    for _ in range(n_samples):
        # Pick a random first move for current player
        if not empty_cells:
            break
        first_move = random.choice(empty_cells)
        sim = board[:]
        sim[first_move] = player

        # Simulate rest randomly
        remaining = [i for i,v in enumerate(sim) if v==" "]
        random.shuffle(remaining)
        cur = "O" if player == "X" else "X"
        for cell in remaining:
            sim[cell] = cur
            cur = "O" if cur == "X" else "X"
            if is_winner(sim, "X") or is_winner(sim, "O"):
                break

        # Accept: check player wins
        if is_winner(sim, player):
            win_counts[first_move] += 1
            accepted += 1

    win_probs: Dict[int, float] = {}
    for cell in empty_cells:
        p = win_counts[cell] / max(n_samples / len(empty_cells), 1)
        win_probs[cell] = min(1.0, p)
        prob_bar(f"Cell {cell} win prob", win_probs[cell])

    best = max(win_probs, key=lambda c: win_probs[c]) if win_probs else -1
    print(f"\n  {BOLD}Rejection Sampling Best Move: Cell {YELLOW}{best}{RESET}")
    print(f"  {DIM}Total winning samples accepted: {accepted}{RESET}")
    return win_probs

# ============================================================
# LIKELIHOOD WEIGHTING
# ============================================================

def likelihood_weighting(board: List[str], player: str,
                          n_samples: int = 3000) -> None:
    section("LIKELIHOOD WEIGHTING — Weighted Sampling")
    print(f"  {WHITE}Fix observed variables; weight samples by P(evidence).{RESET}")
    print(f"  {WHITE}Samples: {n_samples}{RESET}\n")

    empty_cells = get_empty(board)
    weighted: Dict[int, float] = {c: 0.0 for c in empty_cells}
    total_weight = 0.0

    for _ in range(n_samples):
        if not empty_cells:
            break
        first_move = random.choice(empty_cells)
        sim = board[:]
        sim[first_move] = player

        # Weight = probability of observing current board
        weight = 1.0
        for i, v in enumerate(board):
            if v != " ":
                weight *= 0.9     # each occupied cell: high P(observed)

        if is_winner(sim, player):
            weighted[first_move] += weight
        total_weight += weight

    print(f"  {WHITE}Weighted win estimates per cell:{RESET}\n")
    for cell in empty_cells:
        p = weighted[cell] / max(total_weight, 1e-9)
        prob_bar(f"Cell {cell}", p)

    best = max(weighted, key=lambda c: weighted[c]) if weighted else -1
    print(f"\n  {BOLD}Likelihood Weighting Best Move: Cell {YELLOW}{best}{RESET}")

# ============================================================
# MARKOV CHAIN — Opponent State Tracking
# ============================================================

def markov_chain_opponent() -> None:
    section("MARKOV CHAIN — Opponent Behaviour Model")
    print(f"  {WHITE}States: Aggressive | Defensive | Random{RESET}")
    print(f"  {WHITE}Transition probabilities (row = current, col = next):{RESET}\n")

    states = ["Aggressive", "Defensive", "Random"]
    # Transition matrix T[i][j] = P(next=j | current=i)
    T = [
        [0.50, 0.30, 0.20],   # Aggressive → ...
        [0.20, 0.60, 0.20],   # Defensive  → ...
        [0.33, 0.33, 0.34],   # Random     → ...
    ]

    header = f"  {'':15}" + "".join(f"{s:>12}" for s in states)
    print(f"{BOLD}{WHITE}{header}{RESET}")
    print(f"  {DIM}{'─'*51}{RESET}")
    for i, row_state in enumerate(states):
        row_str = f"  {CYAN}{row_state:<15}{RESET}"
        for j, p in enumerate(T[i]):
            color = GREEN if p > 0.4 else YELLOW if p > 0.25 else DIM
            row_str += f"{color}{p:>12.2f}{RESET}"
        print(row_str)

    # Simulate 6 steps
    print(f"\n  {YELLOW}Simulation (starting: Aggressive):{RESET}")
    current_idx = 0
    for step in range(1, 7):
        weights = T[current_idx]
        next_idx = random.choices(range(3), weights=weights)[0]
        arrow = f"{CYAN}→{RESET}"
        print(f"  {DIM}  Step {step}{RESET}  "
              f"{MAGENTA}{states[current_idx]:<12}{RESET} {arrow} "
              f"{GREEN}{states[next_idx]}{RESET}")
        current_idx = next_idx

# ============================================================
# HMM — Hidden Markov Model for Opponent Intent
# ============================================================

def hmm_opponent_tracking(board: List[str]) -> None:
    section("HMM — Hidden Markov Model (Opponent Intent Tracking)")
    print(f"  {WHITE}Hidden States : Winning-threat | Neutral | Losing{RESET}")
    print(f"  {WHITE}Observations  : Corner played | Center played | Edge played{RESET}\n")

    # Emission probabilities P(obs | hidden_state)
    emission = {
        "Winning-threat": {"Corner": 0.50, "Center": 0.35, "Edge": 0.15},
        "Neutral":        {"Corner": 0.30, "Center": 0.40, "Edge": 0.30},
        "Losing":         {"Corner": 0.20, "Center": 0.20, "Edge": 0.60},
    }

    # Prior P(state)
    state_prior = {"Winning-threat": 0.30, "Neutral": 0.50, "Losing": 0.20}

    # Transition P(next | current)
    transition = {
        "Winning-threat": {"Winning-threat": 0.60, "Neutral": 0.30, "Losing": 0.10},
        "Neutral":        {"Winning-threat": 0.25, "Neutral": 0.50, "Losing": 0.25},
        "Losing":         {"Winning-threat": 0.10, "Neutral": 0.30, "Losing": 0.60},
    }

    # Determine last observation from board
    opp_moves = [i for i,v in enumerate(board) if v=="O"]
    if opp_moves:
        last_move = opp_moves[-1]
        obs = ("Center" if last_move == 4
               else "Corner" if last_move in (0,2,6,8)
               else "Edge")
    else:
        obs = "Neutral"
        print(f"  {DIM}No opponent moves yet — using uniform prior.{RESET}\n")

    if obs in ("Center", "Corner", "Edge"):
        print(f"  {WHITE}Last opponent observation: {GREEN}{obs}{RESET}\n")

        # Forward algorithm (Viterbi-like for 1 step)
        print(f"  {YELLOW}Posterior P(Hidden State | Obs={obs}):{RESET}\n")
        posteriors: Dict[str, float] = {}
        total = 0.0
        for state, prior in state_prior.items():
            em = emission[state].get(obs, 0.0)
            score = prior * em
            posteriors[state] = score
            total += score

        for state, score in posteriors.items():
            normalised = score / max(total, 1e-9)
            posteriors[state] = normalised
            prob_bar(state, normalised)

        likely_state = max(posteriors, key=lambda s: posteriors[s])
        print(f"\n  {BOLD}Most Likely Opponent State: {YELLOW}{likely_state}{RESET}")

        # Decision based on state
        advice = {
            "Winning-threat": "BLOCK immediately — opponent has strong position!",
            "Neutral":        "Play optimal Minimax move.",
            "Losing":         "Opponent is struggling — push for WIN.",
        }
        print(f"  {GREEN}✔  Advice: {advice[likely_state]}{RESET}")

        # Predict next state
        print(f"\n  {YELLOW}Predicted next opponent state distribution:{RESET}")
        for nxt_state in transition[likely_state]:
            p = transition[likely_state][nxt_state]
            prob_bar(nxt_state, p)

# ============================================================
# SENSOR FUSION
# ============================================================

def sensor_fusion(board: List[str]) -> None:
    section("SENSOR FUSION — Combining Multiple Evidence Sources")
    print(f"  {WHITE}Agent fuses 3 evidence sources to estimate move quality:{RESET}")
    print(f"  {DIM}  1. Win-line sensor   2. Block-line sensor   3. Center bias{RESET}\n")

    empty_cells = get_empty(board)
    opponent = "O"
    player   = "X"

    for cell in empty_cells:
        test = board[:]
        test[cell] = player

        # Evidence 1: winning lines opened
        win_lines = sum(
            1 for a,b,c in WIN_PATTERNS
            if cell in (a,b,c)
            and test[a] != opponent
            and test[b] != opponent
            and test[c] != opponent
        )
        e1 = min(1.0, win_lines / 4.0)

        # Evidence 2: blocking opponent threats
        block_lines = sum(
            1 for a,b,c in WIN_PATTERNS
            if cell in (a,b,c)
            and [board[a],board[b],board[c]].count(opponent) == 1
        )
        e2 = min(1.0, block_lines / 4.0)

        # Evidence 3: center preference
        e3 = 0.9 if cell == 4 else (0.6 if cell in (0,2,6,8) else 0.3)

        # Fused score (weighted combination)
        fused = 0.4*e1 + 0.4*e2 + 0.2*e3

        print(f"  {CYAN}  Cell {cell}{RESET}  "
              f"WinSensor={YELLOW}{e1:.2f}{RESET}  "
              f"BlockSensor={MAGENTA}{e2:.2f}{RESET}  "
              f"CenterBias={BLUE}{e3:.2f}{RESET}  "
              f"→ Fused={GREEN}{fused:.3f}{RESET}")

    best = max(empty_cells,
               key=lambda c: (
                   0.4 * min(1.0, sum(1 for a,b,x in WIN_PATTERNS if c in (a,b,x)
                                      and board[a]!=opponent and board[b]!=opponent) / 4.0) +
                   0.4 * min(1.0, sum(1 for a,b,x in WIN_PATTERNS if c in (a,b,x)
                                      and [board[a],board[b],board[x]].count(opponent)==1) / 4.0) +
                   0.2 * (0.9 if c==4 else 0.6 if c in (0,2,6,8) else 0.3)
               )) if empty_cells else -1
    print(f"\n  {BOLD}Sensor Fusion Best Move: Cell {YELLOW}{best}{RESET}")

# ============================================================
# EXPECTED UTILITY — Uncertainty-Aware Decision
# ============================================================

def expected_utility_decision(board: List[str], player: str) -> None:
    section("EXPECTED UTILITY — Uncertainty-Aware Decision Making")
    print(f"  {WHITE}EU(action) = Σ P(outcome | action) × U(outcome){RESET}\n")

    empty_cells = get_empty(board)
    opponent = "O" if player == "X" else "X"

    outcomes = {
        "Win":  (+10, 0.0),   # (utility, placeholder probability)
        "Draw": (  0, 0.0),
        "Lose": (-10, 0.0),
    }

    print(f"  {BOLD}{'Cell':<8} {'P(Win)':>8} {'P(Draw)':>8} {'P(Lose)':>8}  {'EU':>8}{RESET}")
    print(f"  {DIM}{'─'*50}{RESET}")

    for cell in empty_cells:
        test = board[:]
        test[cell] = player

        # Estimate probabilities heuristically
        win_lines = sum(
            1 for a,b,c in WIN_PATTERNS
            if cell in (a,b,c)
            and [test[a],test[b],test[c]].count(player) >= 2
            and " " in [test[a],test[b],test[c]]
        )
        block_lines = sum(
            1 for a,b,c in WIN_PATTERNS
            if cell in (a,b,c)
            and [board[a],board[b],board[c]].count(opponent) == 2
        )

        p_win  = min(0.80, 0.10 + win_lines * 0.25)
        p_lose = max(0.05, 0.30 - block_lines * 0.10)
        p_draw = max(0.05, 1.0 - p_win - p_lose)

        # Normalise
        total = p_win + p_draw + p_lose
        p_win /= total; p_draw /= total; p_lose /= total

        eu = p_win * 10 + p_draw * 0 + p_lose * (-10)
        color = GREEN if eu > 0 else RED if eu < 0 else YELLOW
        print(f"  {CYAN}Cell {cell}{RESET}   "
              f"{YELLOW}{p_win:>8.3f}{RESET} "
              f"{WHITE}{p_draw:>8.3f}{RESET} "
              f"{RED}{p_lose:>8.3f}{RESET}  "
              f"{color}{eu:>+8.2f}{RESET}")

    if empty_cells:
        def eu_score(c: int) -> float:
            t = board[:]
            t[c] = player
            wl = sum(
                1 for a,b,x in WIN_PATTERNS
                if c in (a,b,x)
                and [t[a],t[b],t[x]].count(player) >= 2
                and " " in [t[a],t[b],t[x]]
            )
            bl = sum(
                1 for a,b,x in WIN_PATTERNS
                if c in (a,b,x)
                and [board[a],board[b],board[x]].count(opponent) == 2
            )
            p_win  = min(0.80, 0.10 + wl * 0.25)
            p_lose = max(0.05, 0.30 - bl * 0.10)
            p_draw = max(0.05, 1.0 - p_win - p_lose)
            total  = p_win + p_draw + p_lose
            return (p_win/total)*10 + (p_lose/total)*(-10)

        best_cell = max(empty_cells, key=eu_score)
        print(f"\n  {BOLD}EU-Based Best Move: Cell {YELLOW}{best_cell}{RESET}")

# ============================================================
# MAIN PROGRAM
# ============================================================

print(f"""
{CYAN}╔══════════════════════════════════════════════════════╗
║  {BOLD}PROJECT 19 — INTELLIGENT TIC-TAC-TOE GAMING AGENT{RESET}{CYAN}  ║
║        CO5 — Probabilistic Reasoning Under Uncertainty   ║
╚══════════════════════════════════════════════════════╝{RESET}
""")

board  = ["X", "O", " ",
          " ", "X", " ",
          "O", " ", " "]
player = "X"

section("CURRENT BOARD STATE")
display_board(board)

# Bayes Rule
posteriors = display_bayes_rule(board, player)

# Bayesian Network
display_bayesian_network()

# Variable Elimination
variable_elimination()

# Belief Propagation
belief_propagation(board)

# Rejection Sampling
win_probs = rejection_sampling(board, player, n_samples=4000)

# Likelihood Weighting
likelihood_weighting(board, player, n_samples=3000)

# Markov Chain
markov_chain_opponent()

# HMM
hmm_opponent_tracking(board)

# Sensor Fusion
sensor_fusion(board)

# Expected Utility
expected_utility_decision(board, player)

print(f"""
{GREEN}╔══════════════════════════════════════════════════════╗
║            CO5 PROCESS COMPLETED  ✔                    ║
╚══════════════════════════════════════════════════════╝{RESET}
""")
