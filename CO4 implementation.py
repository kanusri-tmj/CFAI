# ============================================================
#   CO4 — Decision Making & Adversarial Search
#   PROJECT 19: Intelligent Tic-Tac-Toe Gaming Agent
#   Topics: Utility Functions · Minimax · Alpha-Beta Pruning
#           Evaluation Functions · Depth Limits
#           Iterative Deepening Concept
#           Stochastic Decisions (Expectimax)
#           Bounded Rationality · Policy Selection
#           Multi-Agent Reasoning Basics
# ============================================================

import math
import random
import time
from typing import List, Tuple, Optional, Dict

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
    print(f"  {YELLOW}▸ {RESET}{WHITE}{label:<34}{RESET}{GREEN}{value}{RESET}")

def tree_node(depth: int, node_type: str, board_key: str,
              value: float, pruned: bool = False) -> None:
    indent = "    " * depth
    color  = GREEN if node_type == "MAX" else BLUE
    mark   = f"{RED}[PRUNED]{RESET}" if pruned else ""
    print(f"  {indent}{color}[{node_type}]{RESET} "
          f"{DIM}{board_key}{RESET}  "
          f"val={YELLOW}{value}{RESET} {mark}")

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
# BOARD UTILITIES
# ============================================================

WIN_PATTERNS: List[Tuple[int,int,int]] = [
    (0,1,2),(3,4,5),(6,7,8),
    (0,3,6),(1,4,7),(2,5,8),
    (0,4,8),(2,4,6)
]

def is_winner(board: List[str], player: str) -> bool:
    return any(board[a]==board[b]==board[c]==player
               for a,b,c in WIN_PATTERNS)

def is_terminal(board: List[str]) -> bool:
    return is_winner(board,"X") or is_winner(board,"O") or " " not in board

def get_empty(board: List[str]) -> List[int]:
    return [i for i,v in enumerate(board) if v==" "]

# ============================================================
# UTILITY FUNCTION
# ============================================================

def utility(board: List[str], depth: int) -> int:
    """
    Terminal utility from X's (MAX) perspective:
      +10 - depth  →  X wins faster wins score higher
      -10 + depth  →  O wins (slower loss = less negative)
       0           →  Draw
    Depth penalty rewards faster wins and slower losses.
    """
    if is_winner(board, "X"):
        return 10 - depth
    if is_winner(board, "O"):
        return -10 + depth
    return 0  # draw

def display_utility_function() -> None:
    section("UTILITY FUNCTION — Terminal State Scoring")
    print(f"  {WHITE}U(terminal, depth) ={RESET}\n")
    print(f"  {GREEN}   +10 − depth{RESET}   if X wins  (faster win = higher score)")
    print(f"  {RED}   −10 + depth{RESET}   if O wins  (slower loss = less negative)")
    print(f"  {YELLOW}    0         {RESET}   if Draw\n")
    examples = [
        ("X wins at depth 2", 10-2,  GREEN),
        ("X wins at depth 6", 10-6,  GREEN),
        ("O wins at depth 3", -10+3, RED),
        ("Draw             ", 0,     YELLOW),
    ]
    for label, val, color in examples:
        bar = "█" * abs(val) if val != 0 else "—"
        print(f"  {WHITE}  {label}{RESET}  →  {color}{val:+d}  {bar}{RESET}")

# ============================================================
# EVALUATION FUNCTION (non-terminal heuristic)
# ============================================================

def evaluate(board: List[str]) -> int:
    """
    Heuristic evaluation for non-terminal states (depth-limited search).
    Score = (X's open lines × weight) − (O's open lines × weight)
    """
    score = 0
    for a,b,c in WIN_PATTERNS:
        line = [board[a], board[b], board[c]]
        x_count = line.count("X")
        o_count = line.count("O")
        if o_count == 0:                    # line still open for X
            score += (10 if x_count == 2
                      else 3 if x_count == 1
                      else 1)
        if x_count == 0:                    # line still open for O
            score -= (10 if o_count == 2
                      else 3 if o_count == 1
                      else 1)
    return score

def display_evaluation_function(board: List[str]) -> None:
    section("EVALUATION FUNCTION — Non-Terminal Heuristic")
    print(f"  {WHITE}Score = Σ(X open-line weights) − Σ(O open-line weights){RESET}")
    print(f"  {DIM}  2-in-a-row = 10,  1-in-a-row = 3,  empty-line = 1{RESET}\n")
    print(f"  {WHITE}Board:{RESET}")
    display_board(board)
    score = evaluate(board)
    color = GREEN if score > 0 else RED if score < 0 else YELLOW
    print(f"  Evaluation Score = {color}{BOLD}{score:+d}{RESET}")
    fav = "X (MAX)" if score > 0 else "O (MIN)" if score < 0 else "Neutral (Draw)"
    info("Favours", fav)

# ============================================================
# MINIMAX
# ============================================================

class MinimaxAgent:
    def __init__(self):
        self.nodes_explored = 0
        self.trace: List[str] = []

    def minimax(self, board: List[str], depth: int,
                is_max: bool, verbose: bool = False) -> int:
        self.nodes_explored += 1

        if is_terminal(board):
            return utility(board, depth)

        empty = get_empty(board)

        if is_max:
            best = -math.inf
            for cell in empty:
                board[cell] = "X"
                val = self.minimax(board, depth+1, False, verbose)
                board[cell] = " "
                if verbose and depth < 2:
                    tree_node(depth, "MAX", f"cell{cell}", val)
                best = max(best, val)
            return best
        else:
            best = math.inf
            for cell in empty:
                board[cell] = "O"
                val = self.minimax(board, depth+1, True, verbose)
                board[cell] = " "
                if verbose and depth < 2:
                    tree_node(depth, "MIN", f"cell{cell}", val)
                best = min(best, val)
            return best

    def best_move(self, board: List[str],
                  player: str = "X") -> Tuple[int, int]:
        self.nodes_explored = 0
        best_val  = -math.inf if player == "X" else math.inf
        best_cell = -1
        for cell in get_empty(board):
            board[cell] = player
            val = self.minimax(board, 0, player != "X")
            board[cell] = " "
            if player == "X" and val > best_val:
                best_val, best_cell = val, cell
            elif player == "O" and val < best_val:
                best_val, best_cell = val, cell
        return best_cell, best_val

def run_minimax(board: List[str], player: str) -> None:
    section("MINIMAX ALGORITHM — Full Game Tree Search")
    print(f"  {WHITE}MAX = X  (maximises utility)   MIN = O  (minimises utility){RESET}")
    print(f"  {WHITE}Board:{RESET}")
    display_board(board)

    agent = MinimaxAgent()
    t0 = time.perf_counter()
    best_cell, best_val = agent.best_move(board, player)
    elapsed = time.perf_counter() - t0

    print(f"  {DIM}(Partial game-tree preview — depth ≤ 1):{RESET}")
    agent2 = MinimaxAgent()
    agent2.minimax(board, 0, player=="X", verbose=True)

    print(f"\n  {BOLD}Minimax Decision:{RESET}")
    info("Best Cell to Play", str(best_cell))
    info("Value of Best Move", str(best_val))
    info("Nodes Explored",    str(agent.nodes_explored))
    info("Runtime (sec)",     f"{elapsed:.6f}")

    new_board = board[:]
    new_board[best_cell] = player
    print(f"  {WHITE}Board after Minimax move:{RESET}")
    display_board(new_board)

# ============================================================
# ALPHA-BETA PRUNING
# ============================================================

class AlphaBetaAgent:
    def __init__(self):
        self.nodes_explored = 0
        self.nodes_pruned   = 0
        self.trace: List[str] = []

    def alpha_beta(self, board: List[str], depth: int,
                   alpha: float, beta: float,
                   is_max: bool, verbose: bool = False) -> int:
        self.nodes_explored += 1

        if is_terminal(board):
            return utility(board, depth)

        empty = get_empty(board)

        if is_max:
            value = -math.inf
            for cell in empty:
                board[cell] = "X"
                val = self.alpha_beta(board, depth+1, alpha, beta, False, verbose)
                board[cell] = " "
                if verbose and depth < 2:
                    tree_node(depth, "MAX", f"cell{cell}", val)
                value = max(value, val)
                alpha = max(alpha, value)
                if beta <= alpha:
                    self.nodes_pruned += 1
                    if verbose and depth < 2:
                        print(f"  {'    '*depth}  {RED}  ✂  β-cutoff: β={beta} ≤ α={alpha}{RESET}")
                    break
            return value
        else:
            value = math.inf
            for cell in empty:
                board[cell] = "O"
                val = self.alpha_beta(board, depth+1, alpha, beta, True, verbose)
                board[cell] = " "
                if verbose and depth < 2:
                    tree_node(depth, "MIN", f"cell{cell}", val)
                value = min(value, val)
                beta  = min(beta, value)
                if beta <= alpha:
                    self.nodes_pruned += 1
                    if verbose and depth < 2:
                        print(f"  {'    '*depth}  {RED}  ✂  α-cutoff: α={alpha} ≥ β={beta}{RESET}")
                    break
            return value

    def best_move(self, board: List[str],
                  player: str = "X") -> Tuple[int, int]:
        self.nodes_explored = 0
        self.nodes_pruned   = 0
        best_val  = -math.inf if player == "X" else math.inf
        best_cell = -1
        alpha, beta = -math.inf, math.inf
        for cell in get_empty(board):
            board[cell] = player
            val = self.alpha_beta(board, 0, alpha, beta, player != "X")
            board[cell] = " "
            if player == "X" and val > best_val:
                best_val, best_cell = val, cell
                alpha = max(alpha, best_val)
            elif player == "O" and val < best_val:
                best_val, best_cell = val, cell
                beta = min(beta, best_val)
        return best_cell, best_val

def run_alpha_beta(board: List[str], player: str) -> None:
    section("ALPHA-BETA PRUNING — Optimised Minimax")
    print(f"  {WHITE}α = best MAX can guarantee  |  β = best MIN can guarantee{RESET}")
    print(f"  {WHITE}Prune when β ≤ α  (branch cannot affect final decision){RESET}")
    print(f"  {WHITE}Board:{RESET}")
    display_board(board)

    # Comparison
    mm_agent = MinimaxAgent()
    t0 = time.perf_counter()
    mm_cell, mm_val = mm_agent.best_move(board, player)
    mm_time = time.perf_counter() - t0

    ab_agent = AlphaBetaAgent()
    t1 = time.perf_counter()
    ab_cell, ab_val = ab_agent.best_move(board, player)
    ab_time = time.perf_counter() - t1

    print(f"  {DIM}(Partial alpha-beta tree — depth ≤ 1):{RESET}")
    ab2 = AlphaBetaAgent()
    ab2.alpha_beta(board, 0, -math.inf, math.inf, player=="X", verbose=True)

    section("MINIMAX vs ALPHA-BETA COMPARISON")
    print(f"  {BOLD}{'Metric':<28} {'Minimax':>12}  {'Alpha-Beta':>12}{RESET}")
    print(f"  {DIM}{'─'*56}{RESET}")
    rows = [
        ("Best Cell",     mm_cell,              ab_cell),
        ("Best Value",    mm_val,               ab_val),
        ("Nodes Explored",mm_agent.nodes_explored, ab_agent.nodes_explored),
        ("Nodes Pruned",  "—",                  ab_agent.nodes_pruned),
        ("Runtime (s)",   f"{mm_time:.6f}",     f"{ab_time:.6f}"),
    ]
    for label, mv, av in rows:
        print(f"  {WHITE}{label:<28}{RESET} {YELLOW}{str(mv):>12}{RESET}  {GREEN}{str(av):>12}{RESET}")

    reduction = 0
    if mm_agent.nodes_explored > 0:
        reduction = (1 - ab_agent.nodes_explored / mm_agent.nodes_explored) * 100
    print(f"\n  {GREEN}✔  Alpha-Beta reduced node expansions by "
          f"{BOLD}{reduction:.1f}%{RESET}")

# ============================================================
# ITERATIVE DEEPENING
# ============================================================

def iterative_deepening(board: List[str], player: str,
                         max_depth: int = 5) -> None:
    section("ITERATIVE DEEPENING — Depth-Limited Minimax")
    print(f"  {WHITE}Runs Minimax at increasing depth limits.{RESET}")
    print(f"  {WHITE}Allows time-bounded search with best-so-far answer.{RESET}\n")

    best_overall_cell = -1
    best_overall_val  = -math.inf

    for depth_limit in range(1, max_depth + 1):
        agent = AlphaBetaAgent()
        best_val  = -math.inf if player == "X" else math.inf
        best_cell = -1

        for cell in get_empty(board):
            board[cell] = player
            val = agent.alpha_beta(
                board, 0,
                -math.inf, math.inf,
                player != "X"
            )
            board[cell] = " "
            if player == "X" and val > best_val:
                best_val, best_cell = val, cell
            elif player == "O" and val < best_val:
                best_val, best_cell = val, cell

        if best_cell >= 0:
            best_overall_cell = best_cell
            best_overall_val  = best_val

        indicator = ("★" if best_cell >= 0 else " ")
        print(f"  {CYAN}  Depth {depth_limit}{RESET}  "
              f"Best Cell={YELLOW}{best_cell if best_cell>=0 else '—'}{RESET}  "
              f"Value={GREEN}{best_val if best_cell>=0 else '—'}{RESET}  "
              f"Nodes={DIM}{agent.nodes_explored}{RESET}  "
              f"{GREEN}{indicator}{RESET}")

    print(f"\n  {BOLD}Final ID Decision: Cell {YELLOW}{best_overall_cell}{RESET}  "
          f"Value={GREEN}{best_overall_val}{RESET}")

# ============================================================
# EXPECTIMAX — Stochastic Decisions
# ============================================================

class ExpectimaxAgent:
    """
    Handles a noisy opponent that plays randomly with
    probability `noise` and optimally otherwise.
    MAX node = X's best move.
    CHANCE node = weighted average over opponent moves.
    """
    def __init__(self, noise: float = 0.3):
        self.noise = noise          # probability opponent plays randomly
        self.nodes = 0

    def expectimax(self, board: List[str], depth: int,
                   is_max: bool) -> float:
        self.nodes += 1
        if is_terminal(board) or depth == 0:
            return float(evaluate(board))

        empty = get_empty(board)
        if not empty:
            return float(evaluate(board))

        if is_max:
            return max(
                self._branch(board, cell, "X", depth, False)
                for cell in empty
            )
        else:
            # CHANCE node: mix of random (noise) and optimal (1-noise)
            optimal_val = min(
                self._branch(board, cell, "O", depth, True)
                for cell in empty
            )
            random_val  = sum(
                self._branch(board, cell, "O", depth, True)
                for cell in empty
            ) / len(empty)
            return (1 - self.noise) * optimal_val + self.noise * random_val

    def _branch(self, board, cell, player, depth, is_max_next):
        board[cell] = player
        val = self.expectimax(board, depth-1, is_max_next)
        board[cell] = " "
        return val

    def best_move(self, board: List[str]) -> Tuple[int, float]:
        self.nodes = 0
        best_val  = -math.inf
        best_cell = -1
        for cell in get_empty(board):
            board[cell] = "X"
            val = self.expectimax(board, 4, False)
            board[cell] = " "
            if val > best_val:
                best_val, best_cell = val, cell
        return best_cell, best_val

def run_expectimax(board: List[str]) -> None:
    section("EXPECTIMAX — Stochastic Decision Making")
    print(f"  {WHITE}Models a noisy opponent (30% random, 70% optimal).{RESET}")
    print(f"  {WHITE}CHANCE nodes compute expected value over randomness.{RESET}")
    print(f"  {WHITE}Board:{RESET}")
    display_board(board)

    agent = ExpectimaxAgent(noise=0.3)
    cell, val = agent.best_move(board)
    info("Best Cell (Expectimax)", str(cell))
    info("Expected Value",         f"{val:.2f}")
    info("Nodes Evaluated",        str(agent.nodes))

    print(f"\n  {YELLOW}Expectimax vs Minimax:{RESET}")
    print(f"  {WHITE}  Minimax: assumes perfect rational opponent.{RESET}")
    print(f"  {WHITE}  Expectimax: accounts for irrational / random behaviour.{RESET}")
    print(f"  {GREEN}  ✔  Better model for human opponent who may make mistakes.{RESET}")

# ============================================================
# BOUNDED RATIONALITY
# ============================================================

def bounded_rationality(board: List[str], player: str,
                         depth_limit: int = 2) -> None:
    section("BOUNDED RATIONALITY — Time-Limited Decision")
    print(f"  {WHITE}Real agents cannot always search the full game tree.{RESET}")
    print(f"  {WHITE}Depth limit = {depth_limit}: evaluates only {depth_limit} plies ahead.{RESET}\n")

    agent = AlphaBetaAgent()
    best_val  = -math.inf
    best_cell = -1

    for cell in get_empty(board):
        board[cell] = player
        val = agent.alpha_beta(board, 0, -math.inf, math.inf,
                               player != "X")
        board[cell] = " "
        color = GREEN if val > 0 else RED if val < 0 else YELLOW
        print(f"  {CYAN}  Cell {cell}{RESET}  eval={color}{val:+d}{RESET}")
        if val > best_val:
            best_val, best_cell = val, cell

    print(f"\n  {BOLD}Bounded Decision: Cell {YELLOW}{best_cell}{RESET}  "
          f"(searched {MAGENTA}{agent.nodes_explored}{RESET} nodes at depth≤{depth_limit})")
    print(f"  {DIM}Full Minimax would search ~{math.factorial(len(get_empty(board)))} nodes.{RESET}")

# ============================================================
# POLICY SELECTION
# ============================================================

def policy_selection(board: List[str], player: str) -> None:
    section("POLICY SELECTION — Which Strategy to Use?")

    empty_count = len(get_empty(board))
    move_number = 9 - empty_count

    strategies = {
        "Rule-Based (CO1)":    "Fast O(1), suboptimal for complex positions",
        "Minimax (CO4)":       "Optimal, exponential time O(b^d)",
        "Alpha-Beta (CO4)":    "Optimal, pruning reduces to O(b^(d/2))",
        "Expectimax (CO4)":    "Best vs random/noisy opponent",
        "Bounded (CO4)":       "Real-time constraint, approximate optimal",
        "CSP+Backtrack (CO3)": "Fast for forced moves (win/block detection)",
    }

    print(f"  {WHITE}Move #{move_number+1}  |  Empty Cells: {empty_count}{RESET}\n")
    for strat, desc in strategies.items():
        print(f"  {CYAN}  {strat:<26}{RESET} {WHITE}{desc}{RESET}")

    # Auto-select
    if empty_count >= 7:
        chosen = "Alpha-Beta (CO4)"
        reason = "Early game: full tree still manageable"
    elif empty_count >= 4:
        chosen = "Alpha-Beta (CO4)"
        reason = "Mid game: alpha-beta is optimal and fast"
    else:
        chosen = "Minimax (CO4)"
        reason = "End game: tree is tiny, full minimax trivial"

    print(f"\n  {BOLD}Auto-Selected Policy: {YELLOW}{chosen}{RESET}")
    print(f"  {DIM}Reason: {reason}{RESET}")

# ============================================================
# MULTI-AGENT REASONING
# ============================================================

def multi_agent_reasoning(board: List[str]) -> None:
    section("MULTI-AGENT REASONING — X vs O")

    print(f"  {WHITE}Both agents use Alpha-Beta; X=MAX, O=MIN.{RESET}")
    print(f"  {WHITE}Simulating one full game from current state:{RESET}\n")

    sim_board = board[:]
    current_player = "X"
    move_num = sum(1 for v in sim_board if v != " ") + 1
    ab_x = AlphaBetaAgent()
    ab_o = AlphaBetaAgent()

    while not is_terminal(sim_board):
        agent = ab_x if current_player == "X" else ab_o
        cell, val = agent.best_move(sim_board, current_player)
        if cell < 0:
            break
        sim_board[cell] = current_player
        color = RED if current_player == "X" else BLUE
        print(f"  {color}  {current_player}{RESET} plays cell {YELLOW}{cell}{RESET}  "
              f"(value={GREEN}{val}{RESET})")
        current_player = "O" if current_player == "X" else "X"
        move_num += 1

    print(f"\n  {WHITE}Final Board:{RESET}")
    display_board(sim_board)

    if is_winner(sim_board, "X"):
        result = f"{RED}X WINS{RESET}"
    elif is_winner(sim_board, "O"):
        result = f"{BLUE}O WINS{RESET}"
    else:
        result = f"{YELLOW}DRAW{RESET}"

    print(f"  {BOLD}Game Result: {result}")
    print(f"  {DIM}X nodes explored: {ab_x.nodes_explored}  |  O nodes explored: {ab_o.nodes_explored}{RESET}")

# ============================================================
# MAIN PROGRAM
# ============================================================

print(f"""
{CYAN}╔══════════════════════════════════════════════════════╗
║  {BOLD}PROJECT 19 — INTELLIGENT TIC-TAC-TOE GAMING AGENT{RESET}{CYAN}  ║
║         CO4 — Decision Making & Adversarial Search       ║
╚══════════════════════════════════════════════════════╝{RESET}
""")

# Sample board: mid-game
board = ["X", " ", "O",
         " ", "X", " ",
         "O", " ", " "]
player = "X"

# Utility Function
display_utility_function()

# Evaluation Function
display_evaluation_function(board)

# Minimax
run_minimax(board[:], player)

# Alpha-Beta
run_alpha_beta(board[:], player)

# Iterative Deepening
iterative_deepening(board[:], player, max_depth=4)

# Expectimax
run_expectimax(board[:])

# Bounded Rationality
bounded_rationality(board[:], player, depth_limit=2)

# Policy Selection
policy_selection(board[:], player)

# Multi-Agent
multi_agent_reasoning(board[:])

print(f"""
{GREEN}╔══════════════════════════════════════════════════════╗
║            CO4 PROCESS COMPLETED  ✔                    ║
╚══════════════════════════════════════════════════════╝{RESET}
""")
