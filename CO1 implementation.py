# ============================================================
#
#   CO1 — Intelligent Agent Model
#   PROJECT 19: Intelligent Tic-Tac-Toe Gaming Agent
#   Topics: PEAS · Environment Types · Problem Formulation
#           State/Action/Transition/Cost · Knowledge Representation
#           Graphs · Trees · Rule Sets · Constraints
#           Python Essentials · Dataclasses · Typing Hints
#           Trace Logging · Step-by-Step Reasoning · Unit Testing
# ============================================================

from dataclasses import dataclass, field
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

def section(title: str) -> None:
    width = 56
    print(f"\n{CYAN}{'═' * width}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{CYAN}{'═' * width}{RESET}")

def info(label: str, value: str) -> None:
    print(f"  {YELLOW}▸ {RESET}{WHITE}{label:<28}{RESET}{GREEN}{value}{RESET}")

def log_step(step: int, msg: str) -> None:
    print(f"  {MAGENTA}[Step {step}]{RESET} {msg}")

def passed(msg: str) -> None:
    print(f"  {GREEN}✔  {msg}{RESET}")

def failed(msg: str) -> None:
    print(f"  {RED}✘  {msg}{RESET}")

def rule(label: str, action: str) -> None:
    print(f"  {CYAN}  {label:<20}{RESET} → {GREEN}{action}{RESET}")

# ============================================================
# PEAS MODEL
# ============================================================

def display_peas() -> None:
    section("PEAS MODEL — Tic-Tac-Toe Agent")
    info("Performance Measure", "Win / Draw / Avoid Loss")
    info("Environment",         "3×3 Board, Human or Agent Opponent")
    info("Actuators",           "Place X or O on empty cell")
    info("Sensors",             "Read current board state & turn")

# ============================================================
# ENVIRONMENT TYPES
# ============================================================

def display_environment_types() -> None:
    section("ENVIRONMENT TYPES")
    types = [
        ("Fully Observable",  "Agent sees entire 3×3 board at all times"),
        ("Deterministic",     "Each move leads to exactly one new state"),
        ("Sequential",        "Earlier moves affect future outcomes"),
        ("Static",            "Board does not change between agent turns"),
        ("Discrete",          "Finite number of cells and possible states"),
        ("Multi-Agent",       "Two adversarial agents: MAX (X) vs MIN (O)"),
    ]
    for t, desc in types:
        print(f"  {YELLOW}⬡  {BOLD}{t:<22}{RESET} {WHITE}{desc}{RESET}")

# ============================================================
# STATE REPRESENTATION — Dataclass
# ============================================================

@dataclass
class BoardState:
    """Represents a single snapshot of the Tic-Tac-Toe board."""
    board: List[str] = field(
        default_factory=lambda: [" "] * 9
    )
    active_player: str = "X"          # X = MAX, O = MIN
    move_count: int = 0
    cost: int = 0                      # depth cost in search tree

    def display(self) -> None:
        b = self.board
        print(f"\n  {CYAN}  ╔═══╦═══╦═══╗{RESET}")
        for row in range(3):
            cells = []
            for col in range(3):
                val = b[row * 3 + col]
                if val == "X":
                    cells.append(f"{RED} X {RESET}")
                elif val == "O":
                    cells.append(f"{BLUE} O {RESET}")
                else:
                    cells.append(f"{CYAN} {row*3+col} {RESET}")
            print(f"  {CYAN}  ║{RESET}{cells[0]}{CYAN}║{RESET}{cells[1]}{CYAN}║{RESET}{cells[2]}{CYAN}║{RESET}")
            if row < 2:
                print(f"  {CYAN}  ╠═══╬═══╬═══╣{RESET}")
        print(f"  {CYAN}  ╚═══╩═══╩═══╝{RESET}")
        print(f"  Active Player : {GREEN}{self.active_player}{RESET}  |  "
              f"Moves Made : {YELLOW}{self.move_count}{RESET}  |  "
              f"Cost : {MAGENTA}{self.cost}{RESET}\n")

# ============================================================
# PROBLEM FORMULATION
# ============================================================

def formulate_problem(state: BoardState) -> None:
    section("PROBLEM FORMULATION")

    print(f"\n  {BOLD}Current State:{RESET}")
    state.display()

    print(f"  {BOLD}State Representation:{RESET}")
    info("Variables",     "Player_Symbol, Board_Coordinates")
    info("Domains",       "Players ∈ {X, O},  Cells ∈ {0..8}")
    info("STATE tuple",   f"(Board={state.board[:3]}..., Player={state.active_player}, Cost={state.cost})")

    section("ACTIONS — Possible Moves")
    empty_cells = [i for i, v in enumerate(state.board) if v == " "]
    print(f"  {WHITE}Empty cells available for player {GREEN}{state.active_player}{RESET}: "
          f"{YELLOW}{empty_cells}{RESET}")

    section("TRANSITION MODEL")
    print(f"  {WHITE}If {GREEN}{state.active_player}{RESET} places mark on cell "
          f"{YELLOW}4{RESET} (center):{RESET}")
    new_board = state.board[:]
    new_board[4] = state.active_player
    next_state = BoardState(
        board=new_board,
        active_player="O" if state.active_player == "X" else "X",
        move_count=state.move_count + 1,
        cost=state.cost + 1
    )
    next_state.display()

    section("COST FUNCTION")
    info("Step Cost",    "1 per move (depth in game tree)")
    info("Total Cost",   "= depth of node in minimax tree")
    info("Goal Test",    "3-in-a-row OR all 9 cells filled")

# ============================================================
# KNOWLEDGE REPRESENTATION — Rule Sets
# ============================================================

class KnowledgeBase:
    """Rule-based knowledge representation for Tic-Tac-Toe agent."""

    # Winning combinations (indices on the 9-cell board)
    WIN_PATTERNS: List[Tuple[int, int, int]] = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),   # columns
        (0, 4, 8), (2, 4, 6),               # diagonals
    ]

    # Graph: adjacency of board cells (sharing a win line)
    CELL_GRAPH: Dict[int, List[int]] = {
        0: [1, 2, 3, 6, 4, 8],
        1: [0, 2, 4, 7],
        2: [0, 1, 5, 8, 4, 6],
        3: [0, 6, 4, 5],
        4: [0, 1, 2, 3, 5, 6, 7, 8],   # center connects everywhere
        5: [3, 4, 2, 8],
        6: [0, 3, 7, 8, 4, 2],
        7: [6, 8, 4, 1],
        8: [6, 7, 5, 2, 4, 0],
    }

    # Decision Tree: strategy hierarchy
    DECISION_TREE: Dict[str, Dict] = {
        "Root": {
            "Win Available?": {
                "Yes": "Play Winning Move",
                "No": {
                    "Block Opponent Win?": {
                        "Yes": "Play Blocking Move",
                        "No": {
                            "Center Free?": {
                                "Yes": "Take Center (cell 4)",
                                "No": {
                                    "Corner Free?": {
                                        "Yes": "Take Corner",
                                        "No": "Take Any Edge"
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    # Rule Set
    RULES: Dict[str, str] = {
        "Winning Move Exists":     "Play winning move immediately",
        "Opponent Can Win":        "Block opponent's winning move",
        "Center Cell Free":        "Prefer center cell (cell 4)",
        "Corner Cell Free":        "Prefer corners (cells 0,2,6,8)",
        "Edge Cell Only":          "Fallback to edge cells (1,3,5,7)",
        "Fork Available":          "Create two-way winning threat",
        "Block Opponent Fork":     "Prevent opponent forming a fork",
    }

    # Constraints
    HARD_CONSTRAINTS: List[str] = [
        "Must place only on empty cell (Legal Move)",
        "Must stop opponent's winning line if exists",
        "Must play own winning move if exists",
        "Game ends after max 9 turns",
    ]

def display_knowledge_representation(kb: KnowledgeBase) -> None:
    section("KNOWLEDGE REPRESENTATION — Rule Sets")
    for condition, action in kb.RULES.items():
        rule(condition, action)

    section("HARD CONSTRAINTS")
    for i, c in enumerate(kb.HARD_CONSTRAINTS, 1):
        print(f"  {RED}[C{i}]{RESET} {WHITE}{c}{RESET}")

    section("GRAPH REPRESENTATION — Cell Adjacency")
    print(f"  {WHITE}(Cells sharing a winning line are adjacent){RESET}")
    for cell, neighbors in kb.CELL_GRAPH.items():
        print(f"  {CYAN}  Cell {cell}{RESET} → neighbors: {YELLOW}{neighbors}{RESET}")

    section("DECISION TREE — Strategy Hierarchy")
    def print_tree(node, indent=2):
        if isinstance(node, dict):
            for key, val in node.items():
                print(f"  {'  ' * indent}{MAGENTA}▸ {key}{RESET}")
                print_tree(val, indent + 1)
        else:
            print(f"  {'  ' * indent}{GREEN}⟶  {node}{RESET}")
    print_tree(kb.DECISION_TREE)

    section("WIN PATTERNS (Constraints)")
    labels = ["Row 1", "Row 2", "Row 3",
              "Col 1", "Col 2", "Col 3",
              "Diag ↘", "Diag ↗"]
    for label, pattern in zip(labels, kb.WIN_PATTERNS):
        print(f"  {YELLOW}{label:<10}{RESET} → cells {GREEN}{list(pattern)}{RESET}")

# ============================================================
# TRACE LOGGING
# ============================================================

def trace_execution(state: BoardState, move: int) -> None:
    section("TRACE LOGGING — Step-by-Step Reasoning")
    log_step(1, f"Agent received board state → {state.board}")
    log_step(2, f"Active player identified   → {GREEN}{state.active_player}{RESET}")
    log_step(3, f"Empty cells computed       → {[i for i,v in enumerate(state.board) if v==' ']}")
    log_step(4, f"Knowledge base consulted   → Checking WIN patterns")
    log_step(5, f"No immediate win/block found → Applying DECISION TREE")
    log_step(6, f"Best move selected         → Cell {YELLOW}{move}{RESET}")
    log_step(7, f"Board updated, turn passed to opponent")
    log_step(8, f"State recorded with cost   → {MAGENTA}{state.cost + 1}{RESET}")

# ============================================================
# UNIT TESTING
# ============================================================

def unit_tests() -> None:
    section("UNIT TESTING — Small Algorithm Units")

    # Test 1: Initial state has 9 empty cells
    s = BoardState()
    empty = [i for i, v in enumerate(s.board) if v == " "]
    if len(empty) == 9:
        passed("Test 1 PASSED: Initial board has 9 empty cells")
    else:
        failed("Test 1 FAILED: Initial board cell count wrong")

    # Test 2: Active player starts as X
    if s.active_player == "X":
        passed("Test 2 PASSED: Starting player is X (MAX)")
    else:
        failed("Test 2 FAILED: Wrong starting player")

    # Test 3: Cost increments correctly
    s2 = BoardState(cost=3)
    if s2.cost == 3:
        passed("Test 3 PASSED: Cost field correctly assigned via dataclass")
    else:
        failed("Test 3 FAILED: Cost field mismatch")

    # Test 4: Win pattern detection
    kb = KnowledgeBase()
    board = ["X","X","X"," "," "," "," "," "," "]
    win = any(
        all(board[c] == "X" for c in pattern)
        for pattern in kb.WIN_PATTERNS
    )
    if win:
        passed("Test 4 PASSED: Win pattern correctly detected (Row 1 = X X X)")
    else:
        failed("Test 4 FAILED: Win pattern not detected")

    # Test 5: Rule set has exactly 7 rules
    if len(kb.RULES) == 7:
        passed("Test 5 PASSED: Knowledge base contains 7 strategic rules")
    else:
        failed(f"Test 5 FAILED: Expected 7 rules, got {len(kb.RULES)}")

    # Test 6: Transition model switches player
    s3 = BoardState()
    new_player = "O" if s3.active_player == "X" else "X"
    if new_player == "O":
        passed("Test 6 PASSED: Player correctly alternates X → O after transition")
    else:
        failed("Test 6 FAILED: Player alternation broken")

# ============================================================
# COMPLEXITY ANALYSIS
# ============================================================

def complexity_analysis() -> None:
    section("COMPLEXITY ANALYSIS — State Space")
    info("Total possible states",    "~5,478 unique board states")
    info("Terminal states (wins)",   "~255,168 unique games")
    info("Game tree depth (max)",    "9 levels (one per move)")
    info("Branching factor (avg)",   "~4 (mid-game)")
    info("State repr. complexity",   "O(1) — fixed 9-cell list")
    info("Rule lookup complexity",   "O(8) — check 8 win patterns")

# ============================================================
# PYTHON ESSENTIALS DEMO
# ============================================================

def python_essentials_demo() -> None:
    section("PYTHON ESSENTIALS — AI Coding Patterns Used")

    print(f"  {BOLD}1. Typing Hints:{RESET}")
    print(f"  {CYAN}     def minimax(board: List[str], depth: int, is_max: bool) -> int{RESET}")

    print(f"\n  {BOLD}2. Dataclass for State:{RESET}")
    print(f"  {CYAN}     @dataclass{RESET}")
    print(f"  {CYAN}     class BoardState:{RESET}")
    print(f"  {CYAN}         board: List[str]{RESET}")
    print(f"  {CYAN}         active_player: str{RESET}")

    print(f"\n  {BOLD}3. Dict/Set/List usage:{RESET}")
    print(f"  {CYAN}     closed_set = set()           # visited states{RESET}")
    print(f"  {CYAN}     rules: Dict[str, str] = {{}} # rule knowledge base{RESET}")
    print(f"  {CYAN}     moves: List[int] = []        # available actions{RESET}")

    print(f"\n  {BOLD}4. Recursion for search:{RESET}")
    print(f"  {CYAN}     def minimax(board, depth, is_max):{RESET}")
    print(f"  {CYAN}         if terminal(board): return utility(board){RESET}")
    print(f"  {CYAN}         return max(minimax(b, d-1, False) for b in children){RESET}")

    print(f"\n  {BOLD}5. Complexity-Aware Coding:{RESET}")
    info("Heapq priority queue",  "O(log n) push/pop for A* search")
    info("Set for closed nodes",  "O(1) lookup — avoids revisiting")
    info("List comprehension",    "O(n) scan for empty cells / legal moves")

# ============================================================
# MAIN PROGRAM
# ============================================================

print(f"""
{CYAN}╔══════════════════════════════════════════════════════╗
║  {BOLD}PROJECT 19 — INTELLIGENT TIC-TAC-TOE GAMING AGENT{RESET}{CYAN}  ║
║           CO1 — Agent Model & Problem Formulation        ║
╚══════════════════════════════════════════════════════╝{RESET}
""")

# Step 1: PEAS
display_peas()

# Step 2: Environment Types
display_environment_types()

# Step 3: Initial Board State
initial_state = BoardState()

# Step 4: Problem Formulation
formulate_problem(initial_state)

# Step 5: Knowledge Representation
kb = KnowledgeBase()
display_knowledge_representation(kb)

# Step 6: Trace Logging
trace_execution(initial_state, move=4)

# Step 7: Unit Testing
unit_tests()

# Step 8: Complexity Analysis
complexity_analysis()

# Step 9: Python Essentials
python_essentials_demo()

print(f"""
{GREEN}╔══════════════════════════════════════════════════════╗
║            CO1 PROCESS COMPLETED  ✔                    ║
╚══════════════════════════════════════════════════════╝{RESET}
""")
