# ============================================================
#
#   CO3 — Constraint Satisfaction Problem (CSP)
#   PROJECT 19: Intelligent Tic-Tac-Toe Gaming Agent
#   Topics: CSP Modeling · Backtracking · Constraint Propagation
#           Forward Checking · Arc Consistency (Intuition)
#           MRV · Degree · LCV Heuristics
#           Local Search for CSP (Min-Conflicts)
#           Scheduling / Timetabling
#           SAT Intuition as Modeling Tool
#           Explainability: Why a Constraint Failed
# ============================================================

import random
from typing import List, Dict, Optional, Tuple, Set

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
    print(f"  {YELLOW}▸ {RESET}{WHITE}{label:<32}{RESET}{GREEN}{value}{RESET}")

def violation(msg: str) -> None:
    print(f"  {RED}✘  VIOLATION: {msg}{RESET}")

def ok(msg: str) -> None:
    print(f"  {GREEN}✔  {msg}{RESET}")

def assign_log(var: str, val: str) -> None:
    print(f"  {CYAN}  ASSIGN{RESET} {YELLOW}{var}{RESET} ← {GREEN}{val}{RESET}")

def backtrack_log(var: str, val: str) -> None:
    print(f"  {RED}  BACKTRACK{RESET} from {YELLOW}{var}{RESET} = {RED}{val}{RESET}")

# ============================================================
# TIC-TAC-TOE BOARD HELPERS
# ============================================================

WIN_PATTERNS: List[Tuple[int, int, int]] = [
    (0,1,2),(3,4,5),(6,7,8),
    (0,3,6),(1,4,7),(2,5,8),
    (0,4,8),(2,4,6)
]

def is_winner(board: List[str], player: str) -> bool:
    return any(board[a]==board[b]==board[c]==player
               for a,b,c in WIN_PATTERNS)

def display_board(board: List[str]) -> None:
    print(f"  {CYAN}  ╔═══╦═══╦═══╗{RESET}")
    for row in range(3):
        cells = []
        for col in range(3):
            v = board[row*3+col]
            cells.append(f"{RED} X {RESET}" if v=="X"
                         else f"{BLUE} O {RESET}" if v=="O"
                         else f"{DIM} · {RESET}")
        print(f"  {CYAN}  ║{RESET}{cells[0]}{CYAN}║{RESET}{cells[1]}{CYAN}║{RESET}{cells[2]}{CYAN}║{RESET}")
        if row < 2:
            print(f"  {CYAN}  ╠═══╬═══╬═══╣{RESET}")
    print(f"  {CYAN}  ╚═══╩═══╩═══╝{RESET}\n")

# ============================================================
# CSP MODEL FOR TIC-TAC-TOE
# ============================================================

class TicTacToeCSP:
    """
    CSP formulation of move selection for one turn.

    Variables  : Each empty cell is a variable V_i
    Domain     : {player_symbol}  (only valid mark for current player)
    Constraints:
        Hard C1 — Legal Move    : cell must be empty
        Hard C2 — Win Pattern   : if placing here wins, it MUST be chosen
        Hard C3 — Block Pattern : if opponent wins next, this must be blocked
        Hard C4 — Turn Limit    : max 9 moves total (no overwriting)
    """

    def __init__(self, board: List[str], player: str):
        self.board   = board[:]
        self.player  = player
        self.opponent = "O" if player == "X" else "X"
        self.variables: List[int] = [i for i,v in enumerate(board) if v==" "]
        self.domains: Dict[int, List[str]] = {v: [player] for v in self.variables}
        self.explanation_log: List[str] = []
        self.constraint_failures: Dict[str, int] = {
            "C1_Illegal":  0,
            "C2_Win":      0,
            "C3_Block":    0,
            "C4_TurnLimit":0,
        }

    # ----------------------------------------------------------
    # CONSTRAINT CHECKERS
    # ----------------------------------------------------------

    def c1_legal_move(self, cell: int) -> bool:
        if self.board[cell] != " ":
            self.explanation_log.append(
                f"C1 FAILED: Cell {cell} is already occupied."
            )
            self.constraint_failures["C1_Illegal"] += 1
            return False
        return True

    def c2_winning_move(self, cell: int) -> Optional[int]:
        """Returns winning cell for player, or None."""
        for a,b,c in WIN_PATTERNS:
            line = [self.board[a], self.board[b], self.board[c]]
            cells = [a, b, c]
            if line.count(self.player) == 2 and " " in line:
                empty = cells[line.index(" ")]
                return empty
        return None

    def c3_blocking_move(self, cell: int) -> Optional[int]:
        """Returns blocking cell to stop opponent win, or None."""
        for a,b,c in WIN_PATTERNS:
            line = [self.board[a], self.board[b], self.board[c]]
            cells = [a, b, c]
            if line.count(self.opponent) == 2 and " " in line:
                empty = cells[line.index(" ")]
                return empty
        return None

    def c4_turn_limit(self) -> bool:
        occupied = sum(1 for v in self.board if v != " ")
        if occupied >= 9:
            self.constraint_failures["C4_TurnLimit"] += 1
            self.explanation_log.append("C4 FAILED: Turn limit reached (9 moves).")
            return False
        return True

# ============================================================
# FORWARD CHECKING
# ============================================================

def forward_checking(csp: TicTacToeCSP) -> Dict[int, List[str]]:
    section("FORWARD CHECKING — Pruning Domains")
    print(f"  {WHITE}Prune cells that immediately violate hard constraints.{RESET}\n")
    surviving: Dict[int, List[str]] = {}
    for cell in csp.variables:
        reasons = []
        valid = True
        if not csp.c1_legal_move(cell):
            reasons.append("C1: occupied"); valid = False
        if not csp.c4_turn_limit():
            reasons.append("C4: turn limit"); valid = False
        if valid:
            surviving[cell] = [csp.player]
            ok(f"Cell {cell} → VALID (domain=['{csp.player}'])")
        else:
            violation(f"Cell {cell} pruned — {', '.join(reasons)}")
    print(f"\n  {YELLOW}Surviving cells after forward checking:{RESET} "
          f"{GREEN}{list(surviving.keys())}{RESET}")
    return surviving

# ============================================================
# ARC CONSISTENCY INTUITION
# ============================================================

def arc_consistency_intuition() -> None:
    section("ARC CONSISTENCY — Intuition (AC-3)")
    print(f"  {WHITE}Arc (Vi, Vj) is consistent if for every value in Domain(Vi){RESET}")
    print(f"  {WHITE}there exists at least one value in Domain(Vj) satisfying constraint.{RESET}\n")
    print(f"  {YELLOW}In Tic-Tac-Toe context:{RESET}")
    print(f"  {WHITE}  • Cell 0 and cell 1 share Row-1 constraint.{RESET}")
    print(f"  {WHITE}  • If cell 0 = X and cell 1 = X, cell 2 MUST be blocked by O.{RESET}")
    print(f"  {WHITE}  • Arc (Cell2, RowConstraint) forces domain = {{O}} only.{RESET}")
    print(f"  {GREEN}  ✔  Arc consistency propagates forced moves through constraint graph.{RESET}")

# ============================================================
# MRV HEURISTIC — Minimum Remaining Values
# ============================================================

def mrv_heuristic(domains: Dict[int, List[str]]) -> int:
    """Select variable with fewest remaining domain values."""
    return min(domains, key=lambda v: len(domains[v]))

def display_mrv(domains: Dict[int, List[str]]) -> None:
    section("MRV — Minimum Remaining Values Heuristic")
    print(f"  {WHITE}Choose the variable with the smallest domain first.{RESET}\n")
    for cell, vals in sorted(domains.items()):
        bar = "█" * len(vals)
        print(f"  {CYAN}  Cell {cell}{RESET}  domain size={YELLOW}{len(vals)}{RESET}  {GREEN}{bar}{RESET}  {DIM}{vals}{RESET}")
    chosen = mrv_heuristic(domains)
    print(f"\n  {BOLD}MRV Selects: Cell {YELLOW}{chosen}{RESET}")

# ============================================================
# DEGREE HEURISTIC
# ============================================================

# Number of constraints a cell participates in (how many win-lines it appears in)
CELL_DEGREE: Dict[int, int] = {i: 0 for i in range(9)}
for a, b, c in WIN_PATTERNS:
    for cell in (a, b, c):
        CELL_DEGREE[cell] += 1

def degree_heuristic(domains: Dict[int, List[str]]) -> int:
    """Select variable involved in the most constraints (highest degree)."""
    return max(domains, key=lambda v: CELL_DEGREE.get(v, 0))

def display_degree(domains: Dict[int, List[str]]) -> None:
    section("DEGREE HEURISTIC — Most Constrained Variable")
    print(f"  {WHITE}Choose the variable participating in the most constraints.{RESET}\n")
    for cell in sorted(domains.keys()):
        deg = CELL_DEGREE.get(cell, 0)
        bar = "▓" * deg
        print(f"  {CYAN}  Cell {cell}{RESET}  degree={YELLOW}{deg}{RESET}  {MAGENTA}{bar}{RESET}")
    chosen = degree_heuristic(domains)
    print(f"\n  {BOLD}Degree Heuristic Selects: Cell {YELLOW}{chosen}{RESET}")

# ============================================================
# LCV HEURISTIC — Least Constraining Value
# ============================================================

def lcv_order(cell: int, board: List[str], player: str) -> List[int]:
    """
    Order neighbor cells by how few constraints they eliminate
    (least constraining value first).
    """
    # For each empty neighbor sharing a win line with cell,
    # count how many of THEIR win-lines still remain open.
    neighbors = []
    for a,b,c in WIN_PATTERNS:
        if cell in (a,b,c):
            for n in (a,b,c):
                if n != cell and board[n] == " " and n not in neighbors:
                    neighbors.append(n)

    def open_lines(n: int) -> int:
        # How many win-lines remain open through n after placing player at cell
        test = board[:]
        test[cell] = player
        count = 0
        for x,y,z in WIN_PATTERNS:
            if n in (x,y,z):
                line = [test[x], test[y], test[z]]
                if player not in line and ("O" if player=="X" else "X") not in line:
                    count += 1
        return count

    return sorted(neighbors, key=open_lines, reverse=True)

def display_lcv(cell: int, board: List[str], player: str) -> None:
    section("LCV — Least Constraining Value Heuristic")
    print(f"  {WHITE}Order values that eliminate fewest options for OTHER variables.{RESET}")
    print(f"  {WHITE}Placing at Cell {cell} ({player}) — ordering neighbour impact:{RESET}\n")
    ordered = lcv_order(cell, board, player)
    if ordered:
        for n in ordered:
            print(f"  {CYAN}  Neighbour Cell {n}{RESET}  → "
                  f"lines preserved: {GREEN}{CELL_DEGREE.get(n,0)}{RESET}")
        print(f"\n  {BOLD}LCV suggests visiting: {YELLOW}{ordered}{RESET}")
    else:
        print(f"  {DIM}  No constrained neighbours for this cell.{RESET}")

# ============================================================
# BACKTRACKING SEARCH
# ============================================================

class BacktrackingSolver:
    def __init__(self, board: List[str], player: str):
        self.original_board = board[:]
        self.player    = player
        self.opponent  = "O" if player == "X" else "X"
        self.csp       = TicTacToeCSP(board, player)
        self.log: List[str] = []
        self.call_count = 0

    def is_consistent(self, board: List[str], cell: int, val: str) -> Tuple[bool, str]:
        if board[cell] != " ":
            return False, "C1: cell not empty"
        return True, "OK"

    def solve(self, board: List[str],
              assignment: Dict[int, str],
              domains: Dict[int, List[str]]) -> Optional[int]:
        """
        Returns best cell to play, using backtracking + MRV + forward checking.
        """
        self.call_count += 1

        # C2: immediate win
        win_csp = TicTacToeCSP(board, self.player)
        w = win_csp.c2_winning_move(0)
        if w is not None:
            assign_log(f"Cell {w}", f"{self.player} (WIN)")
            return w

        # C3: block opponent
        b = win_csp.c3_blocking_move(0)
        if b is not None:
            assign_log(f"Cell {b}", f"{self.player} (BLOCK)")
            return b

        if not domains:
            return None

        # MRV: choose variable
        var = mrv_heuristic(domains)

        for val in domains[var]:
            consistent, reason = self.is_consistent(board, var, val)
            if consistent:
                assignment[var] = val
                assign_log(f"Cell {var}", f"{val}")

                # Forward checking: reduce domains
                new_domains = {k: v[:] for k,v in domains.items()
                               if k != var and board[k] == " "}

                result = self.solve(board, assignment, new_domains)
                if result is not None:
                    return result

                # Backtrack
                backtrack_log(f"Cell {var}", val)
                del assignment[var]

        return var if var in [i for i,v in enumerate(board) if v==" "] else None

def run_backtracking(board: List[str], player: str) -> None:
    section("BACKTRACKING SEARCH — CSP Solver")
    print(f"  {WHITE}Applies MRV + Forward Checking + LCV ordering.{RESET}")
    print(f"  {WHITE}Player: {GREEN}{player}{RESET}  {WHITE}Board:{RESET}")
    display_board(board)

    solver = BacktrackingSolver(board, player)
    domains = {i: [player] for i,v in enumerate(board) if v == " "}
    assignment: Dict[int, str] = {}
    result = solver.solve(board, assignment, domains)

    if result is not None:
        print(f"\n  {BOLD}Backtracking Result: Play at Cell {YELLOW}{result}{RESET}")
        new_board = board[:]
        new_board[result] = player
        print(f"  {WHITE}Board after move:{RESET}")
        display_board(new_board)
    else:
        print(f"\n  {RED}No valid move found by backtracking.{RESET}")

    print(f"  {DIM}Total recursive calls: {solver.call_count}{RESET}")

# ============================================================
# MIN-CONFLICTS — Local Search for CSP
# ============================================================

def min_conflicts_csp(board: List[str], player: str,
                       max_steps: int = 20) -> Optional[int]:
    section("MIN-CONFLICTS — Local Search for CSP")
    print(f"  {WHITE}Iterative repair: at each step, choose move that minimises conflicts.{RESET}\n")

    empty_cells = [i for i,v in enumerate(board) if v == " "]
    if not empty_cells:
        print(f"  {RED}No empty cells.{RESET}")
        return None

    def conflict_count(cell: int) -> int:
        """Count constraints violated or worsened by placing player here."""
        test = board[:]
        test[cell] = player
        opponent = "O" if player == "X" else "X"
        score = 0
        for a,b,c in WIN_PATTERNS:
            line = [test[a],test[b],test[c]]
            # penalise lines where opponent already has marks
            score += line.count(opponent)
        return score

    # Random initial assignment
    current = random.choice(empty_cells)
    print(f"  {YELLOW}Initial random cell:{RESET} {current}")

    for step in range(max_steps):
        conflicts = {cell: conflict_count(cell) for cell in empty_cells}
        min_conf  = min(conflicts.values())

        best_cells = [c for c, v in conflicts.items() if v == min_conf]
        current = random.choice(best_cells)

        print(f"  {CYAN}  Step {step+1:>2}{RESET}  "
              f"Best cell={YELLOW}{current}{RESET}  "
              f"Conflicts={GREEN}{min_conf}{RESET}  "
              f"Candidates={DIM}{best_cells}{RESET}")

        if min_conf == 0:
            print(f"\n  {GREEN}✔  Zero-conflict move found at Cell {current} in step {step+1}.{RESET}")
            return current

    print(f"\n  {YELLOW}Min-conflicts settled on Cell {current} after {max_steps} steps.{RESET}")
    return current

# ============================================================
# SCHEDULING / TIMETABLING
# ============================================================

def display_scheduling() -> None:
    section("SCHEDULING — Move Timetable (CSP as Resource Allocation)")

    schedule = {
        "Turn 1": {"player": "X", "strategy": "Take Center (cell 4)", "constraint": "Center free"},
        "Turn 2": {"player": "O", "strategy": "Take Corner (cell 0)", "constraint": "Mitigate fork threat"},
        "Turn 3": {"player": "X", "strategy": "Fork Setup (cell 2)", "constraint": "No immediate O win"},
        "Turn 4": {"player": "O", "strategy": "Block (cell 6)",      "constraint": "X threatens win on diag"},
        "Turn 5": {"player": "X", "strategy": "Win Move (cell 8)",   "constraint": "Win diagonal"},
    }

    print(f"  {BOLD}{'Turn':<10} {'Player':<10} {'Strategy':<30} {'Constraint'}{RESET}")
    print(f"  {DIM}{'─'*70}{RESET}")
    for turn, data in schedule.items():
        p_color = RED if data["player"] == "X" else BLUE
        print(f"  {YELLOW}{turn:<10}{RESET} "
              f"{p_color}{data['player']:<10}{RESET} "
              f"{WHITE}{data['strategy']:<30}{RESET} "
              f"{DIM}{data['constraint']}{RESET}")

# ============================================================
# SAT INTUITION
# ============================================================

def sat_intuition() -> None:
    section("SAT INTUITION — Boolean Satisfiability as CSP Model")
    print(f"  {WHITE}Each constraint can be encoded as a SAT clause:{RESET}\n")

    clauses = [
        ("Legal Move",    "¬placed(i) ∨ empty(i)",     "cell must be empty before placing"),
        ("Win or Block",  "win(i) → place(i)",          "if win available, must take it"),
        ("Unique Move",   "∑ place(i) = 1",             "exactly one move per turn"),
        ("No Overwrite",  "placed(i) → ¬place(i)",      "already placed cell cannot be re-placed"),
        ("Turn Limit",    "moveCount ≤ 9",              "game ends in at most 9 turns"),
    ]

    for name, clause, meaning in clauses:
        print(f"  {CYAN}  {name:<18}{RESET} {YELLOW}{clause:<30}{RESET} {DIM}# {meaning}{RESET}")

    print(f"\n  {WHITE}Satisfying ALL clauses simultaneously = valid move selection.{RESET}")
    print(f"  {GREEN}  ✔  A SAT solver could replace backtracking for move choice.{RESET}")

# ============================================================
# EXPLAINABILITY — Why a Constraint Failed
# ============================================================

def explain_constraints(csp: TicTacToeCSP, cell: int) -> None:
    section(f"EXPLAINABILITY — Why Cell {cell} Was / Was Not Chosen")

    board = csp.board[:]
    print(f"  {WHITE}Evaluating cell {cell} for player {GREEN}{csp.player}{RESET}:\n")

    # C1
    if board[cell] == " ":
        ok(f"C1 (Legal Move): Cell {cell} is EMPTY — constraint satisfied.")
    else:
        violation(f"C1 (Legal Move): Cell {cell} is OCCUPIED by '{board[cell]}'.")

    # C2
    win_cell = csp.c2_winning_move(cell)
    if win_cell == cell:
        ok(f"C2 (Win Pattern): Placing {csp.player} at {cell} WINS the game!")
    elif win_cell is not None:
        violation(f"C2 (Win Pattern): Winning move is at {win_cell}, not {cell}.")
    else:
        print(f"  {DIM}  C2 (Win Pattern): No winning move available this turn.{RESET}")

    # C3
    block_cell = csp.c3_blocking_move(cell)
    if block_cell == cell:
        ok(f"C3 (Block Pattern): Cell {cell} blocks opponent's win — MUST play here.")
    elif block_cell is not None:
        violation(f"C3 (Block Pattern): Blocking move required at {block_cell}, not {cell}.")
    else:
        print(f"  {DIM}  C3 (Block Pattern): No blocking move required this turn.{RESET}")

    # C4
    if csp.c4_turn_limit():
        ok("C4 (Turn Limit): Fewer than 9 moves made — within limit.")
    else:
        violation("C4 (Turn Limit): 9 moves already made — game should have ended.")

    # Summary
    print(f"\n  {BOLD}Constraint Failure Summary:{RESET}")
    for name, count in csp.constraint_failures.items():
        status = f"{RED}{count} failures{RESET}" if count > 0 else f"{GREEN}0 failures{RESET}"
        print(f"  {CYAN}  {name:<20}{RESET} → {status}")

    if csp.explanation_log:
        print(f"\n  {BOLD}Explanation Log:{RESET}")
        for entry in csp.explanation_log:
            print(f"  {YELLOW}  ▸ {entry}{RESET}")

# ============================================================
# MAIN PROGRAM
# ============================================================

print(f"""
{CYAN}╔══════════════════════════════════════════════════════╗
║  {BOLD}PROJECT 19 — INTELLIGENT TIC-TAC-TOE GAMING AGENT{RESET}{CYAN}  ║
║           CO3 — CSP Engine & Constraint Reasoning        ║
╚══════════════════════════════════════════════════════╝{RESET}
""")

# Sample mid-game board
board = ["X", "O", " ",
         " ", "X", " ",
         "O", " ", " "]
player = "X"

section("CURRENT BOARD STATE")
display_board(board)

# CSP model
csp = TicTacToeCSP(board, player)
section("CSP MODEL")
info("Variables (empty cells)",  str(csp.variables))
info("Domain for each variable", f"['{player}']")
info("Hard Constraints",         "C1 Legal, C2 Win, C3 Block, C4 TurnLimit")

# Forward Checking
surviving = forward_checking(csp)

# Arc Consistency Intuition
arc_consistency_intuition()

# MRV
display_mrv({k: v for k, v in zip(csp.variables, [[player]]*len(csp.variables))})

# Degree Heuristic
display_degree({k: v for k, v in zip(csp.variables, [[player]]*len(csp.variables))})

# LCV
if csp.variables:
    display_lcv(csp.variables[0], board, player)

# Backtracking
run_backtracking(board, player)

# Min-Conflicts
best = min_conflicts_csp(board, player)

# Scheduling
display_scheduling()

# SAT Intuition
sat_intuition()

# Explainability
if csp.variables:
    explain_constraints(csp, csp.variables[0])

print(f"""
{GREEN}╔══════════════════════════════════════════════════════╗
║            CO3 PROCESS COMPLETED  ✔                    ║
╚══════════════════════════════════════════════════════╝{RESET}
""")
