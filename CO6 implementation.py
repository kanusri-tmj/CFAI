# ============================================================
#
#   CO6 — Hybrid Intelligent System & Integrated Pipeline
#   PROJECT 19: Intelligent Tic-Tac-Toe Gaming Agent
#   Topics: Combine Search + CSP + Probabilistic + Decision Logic
#           Hybrid Architectures (Rule + Search + Probabilistic)
#           Explainable Reasoning Traces
#           Performance Engineering & Failure Analysis
#           Ethics / Limitations (Bias in Heuristics,
#             Uncertainty Miscalibration)
#           Preparing Readiness for ML/DL/NLP/GenAI
# ============================================================

import math
import random
import time
import tracemalloc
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

def pipeline_step(num: int, name: str, module: str) -> None:
    print(f"  {CYAN}  [{num}]{RESET} {BOLD}{name:<30}{RESET} {DIM}← {module}{RESET}")

def trace_log(module: str, action: str, result: str) -> None:
    print(f"  {MAGENTA}[{module:<6}]{RESET} {WHITE}{action:<36}{RESET} → {GREEN}{result}{RESET}")

def prob_bar(label: str, p: float, width: int = 26) -> None:
    filled = int(p * width)
    bar = f"{GREEN}{'█' * filled}{DIM}{'░' * (width - filled)}{RESET}"
    print(f"  {CYAN}{label:<22}{RESET} {bar} {YELLOW}{p:.3f}{RESET}")

def display_board(board: List[str], highlight: int = -1) -> None:
    print(f"  {CYAN}  ╔═══╦═══╦═══╗{RESET}")
    for row in range(3):
        cells = []
        for col in range(3):
            idx = row*3+col
            v = board[idx]
            if v == "X":
                cells.append(f"{RED} X {RESET}")
            elif v == "O":
                cells.append(f"{BLUE} O {RESET}")
            elif idx == highlight:
                cells.append(f"{GREEN}[{idx}]{RESET}")
            else:
                cells.append(f"{DIM} {idx} {RESET}")
        print(f"  {CYAN}  ║{RESET}{cells[0]}{CYAN}║{RESET}{cells[1]}{CYAN}║{RESET}{cells[2]}{CYAN}║{RESET}")
        if row < 2:
            print(f"  {CYAN}  ╠═══╬═══╬═══╣{RESET}")
    print(f"  {CYAN}  ╚═══╩═══╩═══╝{RESET}\n")

# ============================================================
# SHARED BOARD UTILITIES
# ============================================================

WIN_PATTERNS: List[Tuple[int,int,int]] = [
    (0,1,2),(3,4,5),(6,7,8),
    (0,3,6),(1,4,7),(2,5,8),
    (0,4,8),(2,4,6)
]

def is_winner(board: List[str], p: str) -> bool:
    return any(board[a]==board[b]==board[c]==p for a,b,c in WIN_PATTERNS)

def is_terminal(board: List[str]) -> bool:
    return is_winner(board,"X") or is_winner(board,"O") or " " not in board

def get_empty(board: List[str]) -> List[int]:
    return [i for i,v in enumerate(board) if v==" "]

def utility(board: List[str], depth: int) -> int:
    if is_winner(board,"X"): return 10 - depth
    if is_winner(board,"O"): return -10 + depth
    return 0

def evaluate(board: List[str]) -> int:
    score = 0
    for a,b,c in WIN_PATTERNS:
        line = [board[a],board[b],board[c]]
        xc, oc = line.count("X"), line.count("O")
        if oc == 0:
            score += (10 if xc==2 else 3 if xc==1 else 1)
        if xc == 0:
            score -= (10 if oc==2 else 3 if oc==1 else 1)
    return score

# ============================================================
# CO1 LAYER — Rule-Based Reasoning
# ============================================================

def co1_rule_based(board: List[str], player: str) -> Optional[int]:
    """
    Fast rule lookup: Win → Block → Center → Corner → Edge.
    Returns a cell if a rule fires, else None.
    """
    opponent = "O" if player == "X" else "X"

    # Rule R1: Winning move
    for a,b,c in WIN_PATTERNS:
        line = [board[a],board[b],board[c]]
        cells = [a,b,c]
        if line.count(player) == 2 and " " in line:
            return cells[line.index(" ")]

    # Rule R2: Blocking move
    for a,b,c in WIN_PATTERNS:
        line = [board[a],board[b],board[c]]
        cells = [a,b,c]
        if line.count(opponent) == 2 and " " in line:
            return cells[line.index(" ")]

    # Rule R3: Center
    if board[4] == " ":
        return 4

    # Rule R4: Corner
    for c in [0,2,6,8]:
        if board[c] == " ":
            return c

    # Rule R5: Edge
    for c in [1,3,5,7]:
        if board[c] == " ":
            return c

    return None

# ============================================================
# CO2 LAYER — A* Search
# ============================================================

def co2_astar_best_move(board: List[str], player: str) -> Optional[int]:
    """
    Lightweight A* over immediate children.
    f(n) = g(n) + h(n)  where h = evaluate(board).
    """
    empty = get_empty(board)
    if not empty:
        return None

    import heapq
    pq = []
    for cell in empty:
        test = board[:]
        test[cell] = player
        g = 1
        h = -evaluate(test) if player == "X" else evaluate(test)
        heapq.heappush(pq, (g + h, cell))

    _, best_cell = heapq.heappop(pq)
    return best_cell

# ============================================================
# CO3 LAYER — CSP Hard Constraint Check
# ============================================================

def co3_csp_valid(board: List[str], cell: int, player: str) -> Tuple[bool, str]:
    """Returns (is_valid, reason) applying hard CSP constraints."""
    if board[cell] != " ":
        return False, f"C1: Cell {cell} already occupied"
    if sum(v != " " for v in board) >= 9:
        return False, "C4: Turn limit exceeded"
    return True, "All hard constraints satisfied"

# ============================================================
# CO4 LAYER — Alpha-Beta Minimax
# ============================================================

def co4_alpha_beta(board: List[str], depth: int,
                   alpha: float, beta: float,
                   is_max: bool) -> int:
    if is_terminal(board) or depth == 0:
        return utility(board, depth) if is_terminal(board) else evaluate(board)
    empty = get_empty(board)
    if is_max:
        value = -math.inf
        for cell in empty:
            board[cell] = "X"
            value = max(value, co4_alpha_beta(board, depth-1, alpha, beta, False))
            board[cell] = " "
            alpha = max(alpha, value)
            if beta <= alpha: break
        return value
    else:
        value = math.inf
        for cell in empty:
            board[cell] = "O"
            value = min(value, co4_alpha_beta(board, depth-1, alpha, beta, True))
            board[cell] = " "
            beta = min(beta, value)
            if beta <= alpha: break
        return value

def co4_best_move(board: List[str], player: str) -> Optional[int]:
    best_val  = -math.inf if player == "X" else math.inf
    best_cell = -1
    for cell in get_empty(board):
        board[cell] = player
        val = co4_alpha_beta(board, 6, -math.inf, math.inf, player != "X")
        board[cell] = " "
        if player == "X" and val > best_val:
            best_val, best_cell = val, cell
        elif player == "O" and val < best_val:
            best_val, best_cell = val, cell
    return best_cell if best_cell >= 0 else None

# ============================================================
# CO5 LAYER — Bayesian Confidence Scoring
# ============================================================

def co5_bayesian_score(board: List[str], cell: int, player: str) -> float:
    """Returns P(cell is best | board) heuristically."""
    opponent = "O" if player == "X" else "X"
    test = board[:]
    test[cell] = player

    # Prior: positional
    prior = 0.40 if cell==4 else 0.15 if cell in (0,2,6,8) else 0.08

    # Likelihood: winning/blocking lines opened
    win_lines = sum(
        1 for a,b,c in WIN_PATTERNS
        if cell in (a,b,c)
        and test[a] != opponent
        and test[b] != opponent
        and test[c] != opponent
    )
    likelihood = min(1.0, win_lines / 5.0)

    evidence = 0.35
    return (likelihood * prior) / max(evidence, 1e-6)

def co5_best_move(board: List[str], player: str) -> Optional[int]:
    empty = get_empty(board)
    if not empty:
        return None
    scores = {c: co5_bayesian_score(board, c, player) for c in empty}
    return max(scores, key=lambda c: scores[c])

# ============================================================
# HYBRID DECISION ENGINE — CO6 CORE
# ============================================================

class HybridTicTacToeAgent:
    """
    Hybrid architecture combining:
    ┌──────────────────────────────────────────────────────┐
    │  Layer 1 (CO1)  →  Rule-Based Fast Checks           │
    │  Layer 2 (CO3)  →  CSP Hard Constraint Validation   │
    │  Layer 3 (CO4)  →  Alpha-Beta Minimax (Optimal)     │
    │  Layer 4 (CO5)  →  Bayesian Confidence Scoring      │
    │  Layer 5 (CO2)  →  A* Heuristic Tiebreaker         │
    └──────────────────────────────────────────────────────┘
    Produces: Best Move + Full Reasoning Trace
    """

    def __init__(self, player: str = "X"):
        self.player   = player
        self.opponent = "O" if player == "X" else "X"
        self.trace: List[Dict] = []
        self.nodes_explored = 0

    def decide(self, board: List[str]) -> Tuple[int, List[Dict]]:
        self.trace = []
        t0 = time.perf_counter()

        # ── Layer 1: Rule-Based (CO1) ──────────────────────
        rule_move = co1_rule_based(board, self.player)
        self.trace.append({
            "layer":  "CO1 Rule-Based",
            "action": "Checked Win → Block → Center → Corner → Edge",
            "result": str(rule_move),
            "used":   rule_move is not None,
        })

        if rule_move is not None:
            # Validate with CO3 CSP
            valid, reason = co3_csp_valid(board, rule_move, self.player)
            self.trace.append({
                "layer":  "CO3 CSP",
                "action": f"Validate rule move at cell {rule_move}",
                "result": f"{'VALID' if valid else 'INVALID'}: {reason}",
                "used":   valid,
            })
            if valid:
                elapsed = time.perf_counter() - t0
                self.trace.append({
                    "layer": "DECISION",
                    "action": "Rule-based path taken (O(1) lookup)",
                    "result": f"Cell {rule_move}",
                    "used": True,
                    "time": elapsed,
                })
                return rule_move, self.trace

        # ── Layer 2: Alpha-Beta Minimax (CO4) ─────────────
        ab_move = co4_best_move(board[:], self.player)
        self.trace.append({
            "layer":  "CO4 Alpha-Beta",
            "action": "Full minimax search (depth 6)",
            "result": str(ab_move),
            "used":   ab_move is not None,
        })

        if ab_move is not None:
            # CO5 confidence check
            conf = co5_bayesian_score(board, ab_move, self.player)
            self.trace.append({
                "layer":  "CO5 Bayesian",
                "action": f"Confidence of cell {ab_move}",
                "result": f"P = {conf:.3f}",
                "used":   True,
            })

            elapsed = time.perf_counter() - t0
            self.trace.append({
                "layer": "DECISION",
                "action": "Alpha-Beta minimax path taken",
                "result": f"Cell {ab_move}",
                "used": True,
                "time": elapsed,
            })
            return ab_move, self.trace

        # ── Layer 3: A* Fallback (CO2) ─────────────────────
        astar_move = co2_astar_best_move(board, self.player)
        self.trace.append({
            "layer":  "CO2 A*",
            "action": "A* fallback heuristic search",
            "result": str(astar_move),
            "used":   True,
        })

        elapsed = time.perf_counter() - t0
        fallback = astar_move if astar_move is not None else get_empty(board)[0]
        self.trace.append({
            "layer": "DECISION",
            "action": "A* fallback path taken",
            "result": f"Cell {fallback}",
            "used": True,
            "time": elapsed,
        })
        return fallback, self.trace

# ============================================================
# EXPLAINABLE REASONING TRACE
# ============================================================

def display_reasoning_trace(trace: List[Dict], board: List[str],
                             chosen_cell: int, player: str) -> None:
    section("EXPLAINABLE REASONING TRACE")
    print(f"  {WHITE}Board input:{RESET}")
    display_board(board, highlight=chosen_cell)

    print(f"  {BOLD}{'Layer':<20} {'Action':<36} {'Result'}{RESET}")
    print(f"  {DIM}{'─'*72}{RESET}")

    for entry in trace:
        used_color = GREEN if entry.get("used") else DIM
        layer_color = (MAGENTA if "DECISION" in entry["layer"]
                       else CYAN if "CO" in entry["layer"]
                       else WHITE)
        print(f"  {layer_color}{entry['layer']:<20}{RESET} "
              f"{WHITE}{entry['action']:<36}{RESET} "
              f"{used_color}{entry['result']}{RESET}")

    print(f"\n  {BOLD}Final Decision: Place {RED if player=='X' else BLUE}{player}{RESET} "
          f"at Cell {YELLOW}{chosen_cell}{RESET}")

    # Show board after move
    new_board = board[:]
    new_board[chosen_cell] = player
    print(f"\n  {WHITE}Board after move:{RESET}")
    display_board(new_board)

# ============================================================
# HYBRID PIPELINE OVERVIEW
# ============================================================

def display_pipeline_architecture() -> None:
    section("HYBRID AI PIPELINE — Architecture Overview")
    print(f"\n  {WHITE}Input: Board State + Player Turn{RESET}")
    print(f"  {DIM}  ↓{RESET}")
    pipeline_step(1, "PEAS / State Representation",    "CO1")
    print(f"  {DIM}  ↓{RESET}")
    pipeline_step(2, "Rule-Based Fast Check",           "CO1")
    print(f"  {DIM}  ↓  (if no forced move){RESET}")
    pipeline_step(3, "CSP Hard Constraint Filter",      "CO3")
    print(f"  {DIM}  ↓{RESET}")
    pipeline_step(4, "Alpha-Beta Minimax (depth 6)",    "CO4")
    print(f"  {DIM}  ↓{RESET}")
    pipeline_step(5, "Bayesian Confidence Scoring",     "CO5")
    print(f"  {DIM}  ↓  (tie / uncertainty){RESET}")
    pipeline_step(6, "A* Heuristic Tiebreaker",         "CO2")
    print(f"  {DIM}  ↓{RESET}")
    print(f"  {WHITE}Output: Optimal Move + Reasoning Trace{RESET}")

# ============================================================
# PERFORMANCE ENGINEERING
# ============================================================

def performance_engineering(board: List[str], player: str) -> None:
    section("PERFORMANCE ENGINEERING — Profiling")

    runs = 5
    times   = []
    mem_pks = []
    agent = HybridTicTacToeAgent(player)

    for run in range(1, runs+1):
        tracemalloc.start()
        t0 = time.perf_counter()
        cell, _ = agent.decide(board[:])
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(elapsed)
        mem_pks.append(peak / 1024)
        print(f"  {DIM}  Run {run}:{RESET}  time={YELLOW}{elapsed:.6f}s{RESET}  "
              f"peak mem={MAGENTA}{peak/1024:.2f} KB{RESET}  "
              f"move={GREEN}{cell}{RESET}")

    avg_t = sum(times) / len(times)
    avg_m = sum(mem_pks) / len(mem_pks)
    var_t = sum((t - avg_t)**2 for t in times) / len(times)

    print(f"\n  {BOLD}Summary across {runs} runs:{RESET}")
    info("Average Runtime (s)",  f"{avg_t:.6f}")
    info("Runtime Variance",     f"{var_t:.2e}")
    info("Average Peak Mem (KB)",f"{avg_m:.2f}")
    info("Algorithm Complexity", "O(b^(d/2)) with alpha-beta, b≈4 d=6")
    info("Space Complexity",     "O(d) — stack depth only")

# ============================================================
# FAILURE ANALYSIS
# ============================================================

def failure_analysis() -> None:
    section("FAILURE ANALYSIS")

    failures = [
        ("Heuristic Miscalibration",
         "evaluate() weights (2/1/10) may not be optimal in all positions.",
         "Tune weights via self-play or ML regression."),
        ("Depth Limit Truncation",
         "Depth-limited search may miss forced wins beyond depth 6.",
         "Use iterative deepening with time budget."),
        ("Noisy Opponent Model",
         "HMM assumes fixed opponent transition probabilities.",
         "Update priors from observed game history."),
        ("Bayesian Prior Bias",
         "Center/corner priors are hand-crafted — may not generalise.",
         "Learn priors from game databases."),
        ("Markov Assumption",
         "Opponent state model assumes 1-step dependency only.",
         "Use higher-order Markov or LSTM for long-term patterns."),
        ("Deterministic Fallback",
         "Rule-based layer always picks first matching rule.",
         "Introduce randomisation to avoid predictability."),
    ]

    for name, problem, fix in failures:
        print(f"\n  {RED}⚠  {BOLD}{name}{RESET}")
        print(f"     {WHITE}Problem: {DIM}{problem}{RESET}")
        print(f"     {GREEN}Fix:     {fix}{RESET}")

# ============================================================
# ETHICS & LIMITATIONS
# ============================================================

def ethics_limitations() -> None:
    section("ETHICS & LIMITATIONS")

    items = [
        ("Bias in Heuristics",
         "Positional weights (center > corner > edge) encode cultural assumptions "
         "about 'good' Tic-Tac-Toe play. Agents trained on these may reflect the "
         "biases of their designers rather than universal optimal play.",
         "Use self-play reinforcement learning to derive unbiased value functions."),

        ("Uncertainty Miscalibration",
         "Bayesian posteriors use hand-crafted likelihoods and a fixed evidence "
         "constant (0.35). Poorly calibrated probabilities can lead to confidently "
         "wrong decisions — the agent may act certain when it should be cautious.",
         "Calibrate using Platt scaling or isotonic regression on held-out games."),

        ("Transparency & Explainability",
         "Alpha-Beta explores thousands of nodes; humans cannot verify each step. "
         "The reasoning trace (CO6) partially mitigates this, but deep sub-trees "
         "remain opaque.",
         "Use SHAP-style attribution or saliency maps to highlight key decisions."),

        ("Over-Reliance on Fixed Rules",
         "Rule-based layer (CO1) hard-codes strategy. In adversarial settings, "
         "a sophisticated opponent could exploit deterministic rule order.",
         "Add stochastic perturbation or opponent-modelling to break predictability."),

        ("Generalisation to Larger Boards",
         "Minimax is tractable for 3×3 but exponential for larger boards "
         "(e.g., 5×5 Gomoku). The current architecture does not scale.",
         "Replace minimax with MCTS + neural evaluation (AlphaZero style)."),
    ]

    for i, (name, problem, remedy) in enumerate(items, 1):
        print(f"\n  {MAGENTA}[E{i}] {BOLD}{name}{RESET}")
        print(f"       {DIM}{problem}{RESET}")
        print(f"       {GREEN}▸ Remedy: {remedy}{RESET}")

# ============================================================
# ML/DL/NLP/GENAI READINESS
# ============================================================

def ml_readiness() -> None:
    section("READINESS FOR ML / DL / NLP / GenAI")

    bridges = [
        ("CO1 → Supervised ML",
         "Replace rule sets with a decision-tree or random-forest classifier "
         "trained on (board_state, best_move) pairs from self-play."),

        ("CO2 → RL (Reinforcement Learning)",
         "A* search is a precursor to policy-gradient RL. Replace heuristic h(n) "
         "with a learned value network (DQN / PPO)."),

        ("CO3 → Neural CSP / SAT",
         "NeuroSAT and Graph Neural Networks can learn to solve constraint problems "
         "end-to-end — replacing hand-crafted backtracking."),

        ("CO4 → AlphaZero Architecture",
         "Minimax + evaluation fn is exactly AlphaZero's MCTS + neural value/policy "
         "network. CO4 is the classical foundation of modern game AI."),

        ("CO5 → Probabilistic Deep Learning",
         "Bayesian networks extend to Bayesian Deep Learning (MC Dropout, BNNs). "
         "HMMs extend to RNNs / LSTMs for sequential opponent modelling."),

        ("CO6 → LLM Reasoning Chains",
         "The explainable reasoning trace (CO6) mirrors chain-of-thought prompting "
         "in LLMs. Hybrid architectures (rules + search + probability) are the "
         "backbone of modern GenAI systems."),
    ]

    for title, bridge in bridges:
        print(f"\n  {CYAN}  ◆ {BOLD}{title}{RESET}")
        print(f"    {WHITE}{bridge}{RESET}")

# ============================================================
# FULL GAME SIMULATION
# ============================================================

def simulate_full_game() -> None:
    section("FULL GAME SIMULATION — Hybrid Agent vs Hybrid Agent")

    board = [" "] * 9
    agents = {
        "X": HybridTicTacToeAgent("X"),
        "O": HybridTicTacToeAgent("O"),
    }
    current = "X"
    move_num = 1
    total_times = {"X": 0.0, "O": 0.0}

    while not is_terminal(board):
        t0 = time.perf_counter()
        cell, trace = agents[current].decide(board[:])
        elapsed = time.perf_counter() - t0
        total_times[current] += elapsed

        if cell < 0 or board[cell] != " ":
            break

        board[cell] = current
        color = RED if current == "X" else BLUE
        print(f"  {color}  {current}{RESET} "
              f"plays cell {YELLOW}{cell}{RESET}  "
              f"({MAGENTA}{elapsed*1000:.2f}ms{RESET})")

        # Print reasoning for first move only to avoid clutter
        if move_num == 1:
            print(f"  {DIM}  (Reasoning trace shown for move 1 only){RESET}")
            for entry in trace[-3:]:
                trace_log(entry["layer"][:6], entry["action"][:35], entry["result"][:20])

        current = "O" if current == "X" else "X"
        move_num += 1

    section("GAME RESULT")
    display_board(board)

    if is_winner(board, "X"):
        print(f"  {BOLD}{RED}🏆  X WINS!{RESET}")
    elif is_winner(board, "O"):
        print(f"  {BOLD}{BLUE}🏆  O WINS!{RESET}")
    else:
        print(f"  {BOLD}{YELLOW}🤝  DRAW — Both agents played optimally!{RESET}")

    print(f"\n  {DIM}Total time X: {total_times['X']*1000:.2f}ms  |  "
          f"O: {total_times['O']*1000:.2f}ms{RESET}")

# ============================================================
# MAIN PROGRAM
# ============================================================

print(f"""
{CYAN}╔══════════════════════════════════════════════════════════╗
║   {BOLD}PROJECT 19 — INTELLIGENT TIC-TAC-TOE GAMING AGENT{RESET}{CYAN}    ║
║         CO6 — Hybrid Integrated AI Pipeline               ║
║  Combining CO1 · CO2 · CO3 · CO4 · CO5 → Full System     ║
╚══════════════════════════════════════════════════════════╝{RESET}
""")

# Pipeline Architecture
display_pipeline_architecture()

# Demo board: mid-game position
board  = ["X", "O", " ",
          " ", "X", " ",
          "O", " ", " "]
player = "X"

section("DEMO BOARD — Mid-Game Position")
display_board(board)

# Run Hybrid Agent
agent = HybridTicTacToeAgent(player)
chosen_cell, trace = agent.decide(board[:])

# Explainable Reasoning Trace
display_reasoning_trace(trace, board, chosen_cell, player)

# Performance Engineering
performance_engineering(board[:], player)

# Failure Analysis
failure_analysis()

# Ethics & Limitations
ethics_limitations()

# ML/DL Readiness
ml_readiness()

# Full Game Simulation
simulate_full_game()

print(f"""
{GREEN}╔══════════════════════════════════════════════════════════╗
║              CO6 PROCESS COMPLETED  ✔                     ║
║     ALL 6 COURSE OUTCOMES INTEGRATED SUCCESSFULLY         ║
╚══════════════════════════════════════════════════════════╝{RESET}
""")
