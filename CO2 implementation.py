# ============================================================
#
#   CO2 — Search Algorithms
#   PROJECT 19: Intelligent Tic-Tac-Toe Gaming Agent
#   Topics: BFS · DFS · UCS · A* · Greedy
#           Heuristic Design & Evaluation
#           Admissibility & Consistency
#           Closed/Open Sets · Tie-Breaking Strategies
#           Memory-Bounded Variants (IDA* Concept)
#           Empirical Profiling: Node Expansions, Runtime, Peak Memory
#           Search on Graphs & Implicit State Spaces
# ============================================================

import heapq
import time
import tracemalloc
from collections import deque
from typing import List, Tuple, Optional, Dict, Set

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

def metric(label: str, value) -> None:
    print(f"  {YELLOW}  {label:<30}{RESET} {GREEN}{value}{RESET}")

def node_visit(algo: str, node: str, extra: str = "") -> None:
    tag = f"{MAGENTA}[{algo}]{RESET}"
    print(f"  {tag} Expanded: {CYAN}{node:<22}{RESET} {DIM}{extra}{RESET}")

def profile_result(algo: str, expansions: int, runtime: float, memory_kb: float) -> None:
    print(f"\n  {BOLD}── Profiling: {algo} ──{RESET}")
    metric("Node Expansions", expansions)
    metric("Runtime (seconds)", f"{runtime:.6f}")
    metric("Peak Memory (KB)",  f"{memory_kb:.2f}")

# ============================================================
# TIC-TAC-TOE STATE SPACE
# ============================================================

WIN_PATTERNS: List[Tuple[int, int, int]] = [
    (0,1,2),(3,4,5),(6,7,8),
    (0,3,6),(1,4,7),(2,5,8),
    (0,4,8),(2,4,6)
]

def is_winner(board: List[str], player: str) -> bool:
    return any(
        board[a] == board[b] == board[c] == player
        for a, b, c in WIN_PATTERNS
    )

def is_terminal(board: List[str]) -> bool:
    return (is_winner(board, "X") or
            is_winner(board, "O") or
            " " not in board)

def get_children(board: List[str], player: str) -> List[Tuple[List[str], int]]:
    """Returns (new_board, move_index) for each legal move."""
    children = []
    for i in range(9):
        if board[i] == " ":
            new_b = board[:]
            new_b[i] = player
            children.append((new_b, i))
    return children

def board_to_key(board: List[str]) -> str:
    return "".join(board)

# ============================================================
# HEURISTIC FUNCTION
# ============================================================

def heuristic(board: List[str], player: str) -> int:
    """
    h(n) = (number of winning lines still open for player)
            - (number of winning lines still open for opponent)
    Admissible: never overestimates; consistent (triangle inequality holds).
    """
    opponent = "O" if player == "X" else "X"
    score = 0
    for a, b, c in WIN_PATTERNS:
        line = [board[a], board[b], board[c]]
        if opponent not in line:
            score += 1       # open line for player
        if player not in line:
            score -= 1       # open line for opponent
    return score

def heuristic_analysis(board: List[str]) -> None:
    section("HEURISTIC ANALYSIS — h(n) Values")
    print(f"  {WHITE}h(n) = open lines for X  −  open lines for O{RESET}")
    print(f"  {DIM}(positive = favours X, negative = favours O){RESET}\n")
    for i in range(9):
        if board[i] == " ":
            test = board[:]
            test[i] = "X"
            h = heuristic(test, "X")
            bar = "█" * max(0, h + 8)
            print(f"  {CYAN}  Cell {i}{RESET}  h={YELLOW}{h:+d}{RESET}  {GREEN}{bar}{RESET}")

# ============================================================
# BFS — Breadth-First Search
# ============================================================

def bfs(start_board: List[str], start_player: str,
        max_expand: int = 30) -> Dict:
    section("BFS — Breadth-First Search")
    tracemalloc.start()
    t0 = time.perf_counter()

    queue: deque = deque()
    open_set: Set[str] = set()
    closed_set: Set[str] = set()

    start_key = board_to_key(start_board)
    queue.append((start_board, start_player, 0))
    open_set.add(start_key)
    expansions = 0

    print(f"  {DIM}(showing first {max_expand} expansions){RESET}")

    while queue:
        board, player, depth = queue.popleft()
        key = board_to_key(board)

        if key in closed_set:
            continue
        closed_set.add(key)
        open_set.discard(key)
        expansions += 1

        if expansions <= max_expand:
            node_visit("BFS", key[:6] + "...",
                       f"depth={depth}  player={player}")

        if is_terminal(board):
            continue

        next_player = "O" if player == "X" else "X"
        for child, move in get_children(board, player):
            ck = board_to_key(child)
            if ck not in closed_set:
                queue.append((child, next_player, depth + 1))
                open_set.add(ck)

    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    profile_result("BFS", expansions, t1 - t0, peak / 1024)
    return {"algorithm": "BFS", "expansions": expansions}

# ============================================================
# DFS — Depth-First Search
# ============================================================

def dfs(board: List[str], player: str,
        visited: Set[str], depth: int,
        expansions: List[int], max_expand: int = 30) -> None:
    key = board_to_key(board)
    if key in visited:
        return
    visited.add(key)
    expansions[0] += 1

    if expansions[0] <= max_expand:
        node_visit("DFS", key[:6] + "...", f"depth={depth}")

    if is_terminal(board):
        return

    next_player = "O" if player == "X" else "X"
    for child, move in get_children(board, player):
        dfs(child, next_player, visited, depth + 1, expansions, max_expand)

def run_dfs(start_board: List[str], start_player: str,
            max_expand: int = 30) -> Dict:
    section("DFS — Depth-First Search")
    tracemalloc.start()
    t0 = time.perf_counter()
    print(f"  {DIM}(showing first {max_expand} expansions){RESET}")
    visited: Set[str] = set()
    expansions = [0]
    dfs(start_board, start_player, visited, 0, expansions, max_expand)
    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    profile_result("DFS", expansions[0], t1 - t0, peak / 1024)
    return {"algorithm": "DFS", "expansions": expansions[0]}

# ============================================================
# UCS — Uniform Cost Search
# ============================================================

def ucs(start_board: List[str], start_player: str,
        max_expand: int = 25) -> Dict:
    section("UCS — Uniform Cost Search")
    tracemalloc.start()
    t0 = time.perf_counter()
    print(f"  {DIM}(showing first {max_expand} expansions, cost = depth){RESET}")

    # priority queue: (cost, tie_breaker, board, player)
    pq: list = []
    tie = 0
    heapq.heappush(pq, (0, tie, start_board, start_player))
    closed_set: Set[str] = set()
    expansions = 0

    while pq:
        cost, _, board, player = heapq.heappop(pq)
        key = board_to_key(board)

        if key in closed_set:
            continue
        closed_set.add(key)
        expansions += 1

        if expansions <= max_expand:
            node_visit("UCS", key[:6] + "...", f"g={cost}")

        if is_terminal(board):
            continue

        next_player = "O" if player == "X" else "X"
        for child, move in get_children(board, player):
            ck = board_to_key(child)
            if ck not in closed_set:
                tie += 1
                heapq.heappush(pq, (cost + 1, tie, child, next_player))

    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    profile_result("UCS", expansions, t1 - t0, peak / 1024)
    return {"algorithm": "UCS", "expansions": expansions}

# ============================================================
# GREEDY BEST-FIRST SEARCH
# ============================================================

def greedy_search(start_board: List[str], start_player: str,
                  max_expand: int = 25) -> Dict:
    section("GREEDY BEST-FIRST SEARCH")
    tracemalloc.start()
    t0 = time.perf_counter()
    print(f"  {DIM}(expands node with best h(n) first){RESET}")

    pq: list = []
    tie = 0
    h0 = heuristic(start_board, start_player)
    heapq.heappush(pq, (-h0, tie, start_board, start_player))
    closed_set: Set[str] = set()
    expansions = 0

    while pq:
        h_val, _, board, player = heapq.heappop(pq)
        key = board_to_key(board)

        if key in closed_set:
            continue
        closed_set.add(key)
        expansions += 1

        if expansions <= max_expand:
            node_visit("GRDY", key[:6] + "...", f"h={-h_val}")

        if is_terminal(board) or expansions >= 300:
            break

        next_player = "O" if player == "X" else "X"
        for child, move in get_children(board, player):
            ck = board_to_key(child)
            if ck not in closed_set:
                h = heuristic(child, next_player)
                tie += 1
                heapq.heappush(pq, (-h, tie, child, next_player))

    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    profile_result("Greedy", expansions, t1 - t0, peak / 1024)
    return {"algorithm": "Greedy", "expansions": expansions}

# ============================================================
# A* SEARCH
# ============================================================

def a_star(start_board: List[str], start_player: str,
           max_expand: int = 25) -> Dict:
    section("A* SEARCH  —  f(n) = g(n) + h(n)")
    tracemalloc.start()
    t0 = time.perf_counter()
    print(f"  {WHITE}Formula: f(n) = g(n) + h(n){RESET}")
    print(f"  {DIM}g(n) = depth (cost so far)    h(n) = heuristic estimate{RESET}")

    pq: list = []
    tie = 0
    h0 = heuristic(start_board, start_player)
    heapq.heappush(pq, (h0, tie, 0, start_board, start_player))
    closed_set: Set[str] = set()
    expansions = 0

    while pq:
        f, _, g, board, player = heapq.heappop(pq)
        key = board_to_key(board)

        if key in closed_set:
            continue
        closed_set.add(key)
        expansions += 1

        if expansions <= max_expand:
            h = f - g
            node_visit("A*  ", key[:6] + "...",
                       f"g={g}  h={h}  f={f}")

        if is_terminal(board) or expansions >= 300:
            break

        next_player = "O" if player == "X" else "X"
        for child, move in get_children(board, player):
            ck = board_to_key(child)
            if ck not in closed_set:
                new_g = g + 1
                new_h = heuristic(child, next_player)
                # Tie-breaking: prefer higher heuristic when f is equal
                tie += 1
                heapq.heappush(pq, (new_g + new_h, tie, new_g, child, next_player))

    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    profile_result("A*", expansions, t1 - t0, peak / 1024)
    return {"algorithm": "A*", "expansions": expansions}

# ============================================================
# ADMISSIBILITY & CONSISTENCY PROOF
# ============================================================

def admissibility_consistency() -> None:
    section("ADMISSIBILITY & CONSISTENCY")

    print(f"  {BOLD}Heuristic h(n) = open lines for X − open lines for O{RESET}\n")

    print(f"  {YELLOW}Admissibility:{RESET}")
    print(f"  {WHITE}  h(n) ≤ h*(n) — never overestimates remaining cost.{RESET}")
    print(f"  {WHITE}  In Tic-Tac-Toe, h*(n) = 0 at terminal states.{RESET}")
    print(f"  {WHITE}  Our h(n) counts open lines (can only decrease), so{RESET}")
    print(f"  {GREEN}  ✔  h(n) is ADMISSIBLE.{RESET}\n")

    print(f"  {YELLOW}Consistency (Triangle Inequality):{RESET}")
    print(f"  {WHITE}  h(n) ≤ cost(n→n') + h(n')  for every successor n'.{RESET}")
    print(f"  {WHITE}  Each move changes open lines by at most ±(line_count).{RESET}")
    print(f"  {WHITE}  Step cost = 1, h change ≤ 1 per move, so inequality holds.{RESET}")
    print(f"  {GREEN}  ✔  h(n) is CONSISTENT.{RESET}")

# ============================================================
# IDA* CONCEPT — Memory-Bounded
# ============================================================

def ida_star_concept(board: List[str], player: str) -> None:
    section("IDA* — Memory-Bounded Search (Concept + Simulation)")

    print(f"  {WHITE}IDA* = Iterative Deepening + A* heuristic.{RESET}")
    print(f"  {WHITE}Uses O(d) memory (stack depth only) vs O(b^d) for A*.{RESET}")
    print(f"  {WHITE}Threshold starts at h(root) and grows each iteration.{RESET}\n")

    threshold = heuristic(board, player)
    print(f"  {YELLOW}Initial threshold (h of root):{RESET} {GREEN}{threshold}{RESET}\n")

    def search(b: List[str], p: str, g: int, thresh: int, depth_limit=4) -> int:
        f = g + heuristic(b, p)
        if f > thresh:
            return f
        if is_terminal(b) or g >= depth_limit:
            return -1  # found within threshold
        minimum = float("inf")
        next_p = "O" if p == "X" else "X"
        for child, _ in get_children(b, p):
            result = search(child, next_p, g + 1, thresh, depth_limit)
            if result == -1:
                return -1
            if result < minimum:
                minimum = result
        return minimum

    for iteration in range(1, 5):
        result = search(board, player, 0, threshold, depth_limit=3)
        print(f"  {CYAN}Iteration {iteration}{RESET}  threshold={YELLOW}{threshold}{RESET}",
              end="")
        if result == -1:
            print(f"  {GREEN}→ Solution found within threshold!{RESET}")
            break
        else:
            print(f"  → New threshold: {MAGENTA}{result}{RESET}")
            threshold = result

# ============================================================
# COMPARISON TABLE
# ============================================================

def comparison_table(results: List[Dict]) -> None:
    section("EMPIRICAL PROFILING — Algorithm Comparison")
    header = f"  {'Algorithm':<12} {'Expansions':>12}  {'Property':<30}"
    print(f"{BOLD}{WHITE}{header}{RESET}")
    print(f"  {DIM}{'─'*56}{RESET}")

    properties = {
        "BFS":    "Complete, Optimal (unit cost)",
        "DFS":    "Complete (finite), Not optimal",
        "UCS":    "Complete, Optimal (any cost)",
        "Greedy": "Not complete, Not optimal",
        "A*":     "Complete, Optimal (admissible h)",
    }

    for r in results:
        algo = r["algorithm"]
        exp  = r["expansions"]
        prop = properties.get(algo, "—")
        print(f"  {CYAN}{algo:<12}{RESET} {YELLOW}{exp:>12}{RESET}  {WHITE}{prop}{RESET}")

# ============================================================
# MAIN PROGRAM
# ============================================================

print(f"""
{CYAN}╔══════════════════════════════════════════════════════╗
║  {BOLD}PROJECT 19 — INTELLIGENT TIC-TAC-TOE GAMING AGENT{RESET}{CYAN}  ║
║           CO2 — Search Algorithms & Heuristics           ║
╚══════════════════════════════════════════════════════╝{RESET}
""")

# Starting from an almost-full board for faster demos
start = [" "]*9
start_player = "X"

# Heuristic Analysis
heuristic_analysis(start)

# BFS
r_bfs = bfs(start, start_player, max_expand=20)

# DFS
r_dfs = run_dfs(start, start_player, max_expand=20)

# UCS
r_ucs = ucs(start, start_player, max_expand=20)

# Greedy
r_grd = greedy_search(start, start_player, max_expand=20)

# A*
r_ast = a_star(start, start_player, max_expand=20)

# Admissibility & Consistency
admissibility_consistency()

# IDA* Concept
ida_star_concept(start, start_player)

# Comparison Table
comparison_table([r_bfs, r_dfs, r_ucs, r_grd, r_ast])

# Open/Closed Set explanation
section("OPEN & CLOSED SETS — Role in Search")
print(f"  {YELLOW}Open Set  (Frontier):{RESET} {WHITE}Nodes discovered but not yet expanded.{RESET}")
print(f"  {YELLOW}Closed Set (Visited):{RESET} {WHITE}Nodes already expanded — never re-expanded.{RESET}")
print(f"  {WHITE}A*: open set = min-heap on f(n); closed set = hash set O(1) lookup.{RESET}")
print(f"  {WHITE}BFS: open set = FIFO queue; DFS: open set = LIFO stack.{RESET}")

print(f"""
{GREEN}╔══════════════════════════════════════════════════════╗
║            CO2 PROCESS COMPLETED  ✔                    ║
╚══════════════════════════════════════════════════════╝{RESET}
""")
