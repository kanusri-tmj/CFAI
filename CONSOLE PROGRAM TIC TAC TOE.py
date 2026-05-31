# ============================================================
#        INTELLIGENT TIC TAC TOE GAMING AGENT
#        AI Techniques Used:
#          1. MINIMAX ALGORITHM
#          2. ALPHA-BETA PRUNING
# ============================================================

import math

board = [" "] * 9

def print_board():
    print()
    for i in range(3):
        print(f" {board[i*3]} | {board[i*3+1]} | {board[i*3+2]} ")
        if i < 2:
            print("---+---+---")
    print()

def check_winner(b, player):
    wins = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
    return any(b[a]==b[b_]==b[c]==player for a,b_,c in wins)

def is_full(b):
    return " " not in b


# ┌─────────────────────────────────────────────────────────┐
# │              MINIMAX + ALPHA-BETA PRUNING               │
# │                                                         │
# │  MINIMAX: Recursively explores all possible game        │
# │  states. AI (O) tries to MAXIMIZE score, Player (X)    │
# │  tries to MINIMIZE score. Returns +1 AI win,           │
# │  -1 player win, 0 draw.                                 │
# │                                                         │
# │  ALPHA-BETA PRUNING: Cuts off branches that cannot      │
# │  influence the final decision.                          │
# │  - alpha = best score AI is guaranteed so far           │
# │  - beta  = best score Player is guaranteed so far       │
# │  If alpha >= beta, the branch is PRUNED (skipped).      │
# └─────────────────────────────────────────────────────────┘

def minimax(b, is_ai, alpha, beta):

    # ── MINIMAX: Base cases (terminal states) ──────────────
    if check_winner(b, "O"): return 1    # AI wins
    if check_winner(b, "X"): return -1   # Player wins
    if is_full(b):           return 0    # Draw

    if is_ai:
        # ── MINIMAX: AI is the MAXIMIZING player ───────────
        best = -math.inf
        for i in range(9):
            if b[i] == " ":
                b[i] = "O"

                # ── MINIMAX: Recursive call ─────────────────
                score = minimax(b, False, alpha, beta)
                b[i] = " "
                best = max(best, score)

                # ── ALPHA-BETA PRUNING: Update alpha ────────
                alpha = max(alpha, best)

                # ── ALPHA-BETA PRUNING: Prune this branch ───
                # beta <= alpha means the minimizer (Player)
                # already has a better option elsewhere,
                # so we STOP searching further — PRUNED!
                if beta <= alpha:
                    break   # ✂ PRUNED

        return best

    else:
        # ── MINIMAX: Player is the MINIMIZING player ────────
        best = math.inf
        for i in range(9):
            if b[i] == " ":
                b[i] = "X"

                # ── MINIMAX: Recursive call ─────────────────
                score = minimax(b, True, alpha, beta)
                b[i] = " "
                best = min(best, score)

                # ── ALPHA-BETA PRUNING: Update beta ─────────
                beta = min(beta, best)

                # ── ALPHA-BETA PRUNING: Prune this branch ───
                # alpha >= beta means the maximizer (AI)
                # already has a better option elsewhere,
                # so we STOP searching further — PRUNED!
                if beta <= alpha:
                    break   # ✂ PRUNED

        return best


# ── AI MOVE: Uses Minimax + Alpha-Beta to pick best cell ───
def ai_move():
    best, move = -math.inf, 0
    for i in range(9):
        if board[i] == " ":
            board[i] = "O"

            # ── MINIMAX + ALPHA-BETA: Initial call ──────────
            # alpha starts at -inf, beta starts at +inf
            score = minimax(board, False, -math.inf, math.inf)

            board[i] = " "
            if score > best:
                best, move = score, i
    board[move] = "O"
    print(f"AI plays at position {move + 1}")


def player_move():
    while True:
        try:
            pos = int(input("Your move (1-9): ")) - 1
            if 0 <= pos <= 8 and board[pos] == " ":
                board[pos] = "X"
                break
            else:
                print("Invalid move. Try again.")
        except ValueError:
            print("Enter a number 1-9.")


# ── GAME START ──────────────────────────────────────────────
print("=" * 35)
print("  INTELLIGENT TIC TAC TOE GAMING AGENT")
print("=" * 35)
print("You are X, AI is O")
print("Positions: 1-9 (left to right, top to bottom)\n")
print(" 1 | 2 | 3 ")
print("---+---+---")
print(" 4 | 5 | 6 ")
print("---+---+---")
print(" 7 | 8 | 9 ")

# ── MAIN GAME LOOP ──────────────────────────────────────────
while True:
    print_board()
    player_move()
    if check_winner(board, "X"):
        print_board()
        print("You win! Congratulations!")
        break
    if is_full(board):
        print_board()
        print("It's a draw!")
        break
    ai_move()
    if check_winner(board, "O"):
        print_board()
        print("AI wins! Better luck next time.")
        break
    if is_full(board):
        print_board()
        print("It's a draw!")
        break
