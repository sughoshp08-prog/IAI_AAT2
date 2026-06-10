import pygame
import sys
import random
import time
from itertools import product
from collections import defaultdict

# ─── Constants ────────────────────────────────────────────────────────────────
ROWS, COLS, MINES = 10, 10, 15
CELL = 52
PADDING = 16
TOP_BAR = 80
W = COLS * CELL + PADDING * 2
H = ROWS * CELL + PADDING * 2 + TOP_BAR
# Palette
BG          = (15,  17,  26)
CELL_HIDDEN = (34,  38,  58)
CELL_REV    = (22,  24,  36)
CELL_HOVER  = (44,  50,  78)
MINE_RED    = (220,  60,  60)
FLAG_AMBER  = (255, 185,  50)
SAFE_GREEN  = ( 60, 200, 120)
BORDER_DIM  = (55,  60,  90)
BORDER_LIT  = (80,  90, 140)
TEXT_MAIN   = (220, 225, 255)
TEXT_DIM    = (100, 110, 150)
BTN_OFF     = ( 40,  44,  68)
BTN_ON      = ( 60, 120, 220)
BTN_BORDER  = ( 80,  90, 140)

NUM_COLORS  = [
    None,
    ( 80, 140, 255),  # 1
    ( 60, 210, 130),  # 2
    (240,  80,  80),  # 3
    (160,  80, 240),  # 4
    (240, 120,  50),  # 5
    ( 60, 210, 210),  # 6
    (240,  60, 180),  # 7
    (180, 180, 180),  # 8
]

AI_DELAY = 0.22   # seconds between AI steps

# ─── Board ────────────────────────────────────────────────────────────────────
class Board:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mines:  set = set()
        self.flags:  set = set()
        self.revealed: set = set()
        self.adj   = [[0]*COLS for _ in range(ROWS)]
        self.state = "idle"   # idle | playing | won | lost
        self._first = True

    def _place_mines(self, safe_r, safe_c):
        exclude = {(safe_r + dr, safe_c + dc)
                   for dr in range(-1, 2) for dc in range(-1, 2)}
        pool = [(r, c) for r in range(ROWS) for c in range(COLS)
                if (r, c) not in exclude]
        self.mines = set(random.sample(pool, MINES))
        for r, c in self.mines:
            for dr, dc in product([-1,0,1],[-1,0,1]):
                nr, nc = r+dr, c+dc
                if 0<=nr<ROWS and 0<=nc<COLS:
                    self.adj[nr][nc] += 1

    def neighbors(self, r, c):
        return [(r+dr, c+dc) for dr,dc in product([-1,0,1],[-1,0,1])
                if (dr,dc)!=(0,0) and 0<=r+dr<ROWS and 0<=c+dc<COLS]

    def reveal(self, r, c):
        if self.state in ("won","lost"):
            return
        if (r,c) in self.flags or (r,c) in self.revealed:
            return
        if self._first:
            self._place_mines(r, c)
            self._first = False
            self.state = "playing"
        if (r,c) in self.mines:
            self.state = "lost"
            self.revealed.add((r,c))
            return
        self._flood(r, c)
        self._check_win()

    def _flood(self, r, c):
        stack = [(r, c)]
        while stack:
            cr, cc = stack.pop()
            if (cr,cc) in self.revealed or (cr,cc) in self.flags:
                continue
            self.revealed.add((cr,cc))
            if self.adj[cr][cc] == 0 and (cr,cc) not in self.mines:
                stack.extend(self.neighbors(cr,cc))

    def toggle_flag(self, r, c):
        if self.state in ("won","lost") or (r,c) in self.revealed:
            return
        if (r,c) in self.flags:
            self.flags.discard((r,c))
        else:
            self.flags.add((r,c))

    def _check_win(self):
        if len(self.revealed) == ROWS*COLS - MINES:
            self.state = "won"

    @property
    def hidden(self):
        return {(r,c) for r in range(ROWS) for c in range(COLS)
                if (r,c) not in self.revealed and (r,c) not in self.flags}

    @property
    def mines_left(self):
        return MINES - len(self.flags)

# ─── AI ───────────────────────────────────────────────────────────────────────
class AI:
    def __init__(self, board: Board):
        self.board = board
        self.safe_queue:  list = []
        self.mine_queue:  list = []
        self.highlight:   dict = {}   # (r,c)->color for overlay

    def step(self) -> bool:
        """Perform one logical step; return True if action taken."""
        b = self.board
        if b.state != "playing":
            return False

        # flush queues
        if self.mine_queue:
            r, c = self.mine_queue.pop(0)
            if (r,c) not in b.revealed and (r,c) not in b.flags:
                b.flags.add((r,c))
                self.highlight[(r,c)] = MINE_RED
            return True
        if self.safe_queue:
            r, c = self.safe_queue.pop(0)
            if (r,c) not in b.revealed and (r,c) not in b.flags:
                self.highlight[(r,c)] = SAFE_GREEN
                b.reveal(r, c)
            return True

        # Step A
        if self._trivial():
            return True
        # Step B
        if self._csp():
            return True
        # Step C
        self._probabilistic()
        return b.state == "playing"

    # ── A: Trivial ─────────────────────────────────────────────────────────────
    def _trivial(self) -> bool:
        b = self.board
        found = False
        for r, c in list(b.revealed):
            n = b.adj[r][c]
            if n == 0:
                continue
            nbrs = b.neighbors(r, c)
            hidden  = [x for x in nbrs if x not in b.revealed and x not in b.flags]
            flagged = [x for x in nbrs if x in b.flags]
            if not hidden:
                continue
            if len(flagged) == n:
                for x in hidden:
                    if x not in self.safe_queue:
                        self.safe_queue.append(x)
                found = True
            elif len(hidden) + len(flagged) == n:
                for x in hidden:
                    if x not in self.mine_queue:
                        self.mine_queue.append(x)
                found = True
        return found

    # ── B: CSP / Gaussian ──────────────────────────────────────────────────────
    def _csp(self) -> bool:
        b = self.board
        fringe = set()
        constraints = []   # (set_of_cells, mine_count)

        for r, c in b.revealed:
            n = b.adj[r][c]
            if n == 0:
                continue
            nbrs  = b.neighbors(r, c)
            hidden  = frozenset(x for x in nbrs if x not in b.revealed and x not in b.flags)
            flagged = sum(1 for x in nbrs if x in b.flags)
            remain  = n - flagged
            if hidden:
                fringe |= hidden
                constraints.append((hidden, remain))

        if not fringe:
            return False

        cells = list(fringe)
        idx   = {c: i for i, c in enumerate(cells)}
        N     = len(cells)
        # Build augmented matrix [A | b]
        mat = []
        for (s, cnt) in constraints:
            row = [0.0]*(N+1)
            for cell in s:
                row[idx[cell]] = 1.0
            row[N] = float(cnt)
            mat.append(row)

        # Gaussian elimination
        pivot_row = 0
        for col in range(N):
            found_pivot = None
            for r2 in range(pivot_row, len(mat)):
                if abs(mat[r2][col]) > 1e-9:
                    found_pivot = r2
                    break
            if found_pivot is None:
                continue
            mat[pivot_row], mat[found_pivot] = mat[found_pivot], mat[pivot_row]
            pv = mat[pivot_row][col]
            mat[pivot_row] = [x/pv for x in mat[pivot_row]]
            for r2 in range(len(mat)):
                if r2 != pivot_row and abs(mat[r2][col]) > 1e-9:
                    f = mat[r2][col]
                    mat[r2] = [mat[r2][k] - f*mat[pivot_row][k] for k in range(N+1)]
            pivot_row += 1

        deduced = False
        for row in mat:
            nonzero = [i for i in range(N) if abs(row[i]) > 1e-9]
            if not nonzero:
                continue
            rhs = row[N]
            vals = [row[i] for i in nonzero]
            # all +1 and rhs == len → all mines
            if all(v > 0.9 for v in vals) and abs(rhs - len(nonzero)) < 1e-9:
                for i in nonzero:
                    cell = cells[i]
                    if cell not in b.flags and cell not in self.mine_queue:
                        self.mine_queue.append(cell)
                        deduced = True
            # all +1 and rhs == 0 → all safe
            if all(v > 0.9 for v in vals) and abs(rhs) < 1e-9:
                for i in nonzero:
                    cell = cells[i]
                    if cell not in b.revealed and cell not in self.safe_queue:
                        self.safe_queue.append(cell)
                        deduced = True
        return deduced

    # ── C: Probability ─────────────────────────────────────────────────────────
    def _probabilistic(self):
        b = self.board
        fringe = set()
        constraints = []

        for r, c in b.revealed:
            n = b.adj[r][c]
            if n == 0:
                continue
            nbrs    = b.neighbors(r, c)
            hidden  = [x for x in nbrs if x not in b.revealed and x not in b.flags]
            flagged = sum(1 for x in nbrs if x in b.flags)
            remain  = n - flagged
            if hidden:
                fringe.update(hidden)
                constraints.append((frozenset(hidden), remain))

        if not fringe:
            # pure global probability
            hidden_all = list(b.hidden)
            if not hidden_all:
                return
            chosen = random.choice(hidden_all)
            b.reveal(*chosen)
            return

        # Monte Carlo sampling of valid configurations
        fringe_list = list(fringe)
        n_f = len(fringe_list)
        counts = defaultdict(int)
        valid  = 0
        MAX_SAMPLES = 500

        for _ in range(MAX_SAMPLES):
            mines_left = b.mines_left - len([x for x in b.flags])
            # assign random mine/safe to fringe
            if mines_left < 0 or mines_left > n_f:
                break
            assignment = [0]*n_f
            chosen_mines = random.sample(range(n_f), min(mines_left, n_f))
            for i in chosen_mines:
                assignment[i] = 1
            # check all constraints
            ok = True
            for (s, cnt) in constraints:
                total = sum(assignment[fringe_list.index(c)] for c in s
                            if c in fringe_list)
                if total != cnt:
                    ok = False
                    break
            if ok:
                valid += 1
                for i, cell in enumerate(fringe_list):
                    counts[cell] += assignment[i]

        if valid == 0:
            # fallback: global
            hidden_all = list(b.hidden)
            if hidden_all:
                b.reveal(*random.choice(hidden_all))
            return

        probs = {cell: counts[cell]/valid for cell in fringe_list}
        best  = min(probs, key=probs.get)
        self.highlight[best] = SAFE_GREEN
        b.reveal(*best)

# ─── Renderer ─────────────────────────────────────────────────────────────────
def cell_rect(r, c):
    x = PADDING + c*CELL
    y = PADDING + TOP_BAR + r*CELL
    return pygame.Rect(x, y, CELL-1, CELL-1)

def draw_rounded_rect(surf, color, rect, radius=8, border=0, border_color=None):
    pygame.draw.rect(surf, color, rect, border_radius=radius)
    if border and border_color:
        pygame.draw.rect(surf, border_color, rect, border, border_radius=radius)

def draw_dialog(screen, font_big, font_ui, title, subtitle, accent, glow):
    dw, dh = 320, 140
    dx = W//2 - dw//2
    dy = H//2 - dh//2

    overlay = pygame.Surface((W, H), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 140))
    screen.blit(overlay, (0, 0))

    shadow_rect = pygame.Rect(dx+4, dy+4, dw, dh)
    pygame.draw.rect(screen, (0,0,0), shadow_rect, border_radius=16)

    box_surf = pygame.Surface((dw, dh), pygame.SRCALPHA)
    r, g, b = glow
    box_surf.fill((r, g, b, 30))
    screen.blit(box_surf, (dx, dy))

    box_rect = pygame.Rect(dx, dy, dw, dh)
    pygame.draw.rect(screen, (20, 22, 38), box_rect, border_radius=16)
    pygame.draw.rect(screen, accent, box_rect, 2, border_radius=16)

    inner = pygame.Rect(dx+2, dy+2, dw-4, 4)
    pygame.draw.rect(screen, accent, inner, border_radius=16)

    ts = font_big.render(title, True, accent)
    screen.blit(ts, (W//2 - ts.get_width()//2, dy + 38))

    ss = font_ui.render(subtitle, True, TEXT_DIM)
    screen.blit(ss, (W//2 - ss.get_width()//2, dy + 82))

def render(screen, board, ai, font_num, font_ui, font_big, ai_active, btn_rect, mx, my):
    screen.fill(BG)

    # Top bar
    pygame.draw.rect(screen, (20, 22, 34), pygame.Rect(0, 0, W, TOP_BAR))
    pygame.draw.line(screen, BORDER_DIM, (0, TOP_BAR), (W, TOP_BAR), 1)

    # Mine counter
    mc_surf = font_ui.render(f"💣 {board.mines_left:02d}", True, FLAG_AMBER)
    screen.blit(mc_surf, (PADDING, TOP_BAR//2 - mc_surf.get_height()//2))

    # Status
    status_map = {"idle":"Click to start", "playing":"", "won":"YOU WIN!", "lost":"BOOM!"}
    st_col = SAFE_GREEN if board.state=="won" else MINE_RED if board.state=="lost" else TEXT_DIM
    st_surf = font_ui.render(status_map[board.state], True, st_col)
    screen.blit(st_surf, (W//2 - st_surf.get_width()//2, TOP_BAR//2 - st_surf.get_height()//2))

    # AI button
    btn_col  = BTN_ON if ai_active else BTN_OFF
    btn_bcol = SAFE_GREEN if ai_active else BTN_BORDER
    draw_rounded_rect(screen, btn_col, btn_rect, 8, 2, btn_bcol)
    btn_label = "AI: ON" if ai_active else "AI: OFF"
    bs = font_ui.render(btn_label, True, TEXT_MAIN)
    screen.blit(bs, (btn_rect.centerx - bs.get_width()//2,
                     btn_rect.centery - bs.get_height()//2))

    # Reset hint
    rh = font_ui.render("R=Reset", True, TEXT_DIM)
    screen.blit(rh, (W - PADDING - rh.get_width(), TOP_BAR//2 - rh.get_height()//2))

    # Grid
    for r in range(ROWS):
        for c in range(COLS):
            rect  = cell_rect(r, c)
            cell  = (r, c)
            hover = rect.collidepoint(mx, my)

            if cell in board.revealed:
                draw_rounded_rect(screen, CELL_REV, rect, 5, 1, BORDER_DIM)
                if cell in board.mines:
                    # mine exploded
                    draw_rounded_rect(screen, MINE_RED, rect, 5)
                    ms = font_big.render("✕", True, (255,255,255))
                    screen.blit(ms, (rect.centerx - ms.get_width()//2,
                                     rect.centery - ms.get_height()//2))
                else:
                    n = board.adj[r][c]
                    if n > 0:
                        col = NUM_COLORS[n]
                        ns  = font_num.render(str(n), True, col)
                        screen.blit(ns, (rect.centerx - ns.get_width()//2,
                                         rect.centery - ns.get_height()//2))
            else:
                # highlight overlay
                if cell in ai.highlight:
                    draw_rounded_rect(screen, ai.highlight[cell], rect, 6, 2, ai.highlight[cell])
                else:
                    bg_c = CELL_HOVER if hover else CELL_HIDDEN
                    draw_rounded_rect(screen, bg_c, rect, 6, 1, BORDER_LIT if hover else BORDER_DIM)

                if cell in board.flags:
                    fs = font_big.render("⚑", True, FLAG_AMBER)
                    screen.blit(fs, (rect.centerx - fs.get_width()//2,
                                     rect.centery - fs.get_height()//2))

    if board.state in ("won", "lost"):
        if board.state == "won":
            title    = "AI Solves!" if ai_active else "You Win!"
            subtitle = "Press R to play again"
            accent   = SAFE_GREEN
            glow     = SAFE_GREEN
        else:
            title    = "AI Loses!" if ai_active else "You Lose!"
            subtitle = "Press R to try again"
            accent   = MINE_RED
            glow     = MINE_RED
        draw_dialog(screen, font_big, font_ui, title, subtitle, accent, glow)

    pygame.display.flip()

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Minesweeper + AI Solver")
    clock = pygame.time.Clock()

    font_num = pygame.font.SysFont("DejaVu Sans", 22, bold=True)
    font_ui  = pygame.font.SysFont("DejaVu Sans", 17)
    font_big = pygame.font.SysFont("DejaVu Sans", 24, bold=True)

    board = Board()
    ai    = AI(board)
    ai_active    = False
    last_ai_step = 0.0

    btn_w, btn_h = 100, 36
    btn_rect = pygame.Rect(W//2 - btn_w//2, TOP_BAR//2 - btn_h//2, btn_w, btn_h)

    while True:
        mx, my = pygame.mouse.get_pos()
        now    = time.time()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                board = Board()
                ai    = AI(board)
                ai_active = False

            if event.type == pygame.MOUSEBUTTONDOWN:
                if btn_rect.collidepoint(mx, my):
                    ai_active = not ai_active
                    if ai_active and board.state == "idle":
                        # auto-start with a random first reveal
                        board.reveal(random.randint(0,ROWS-1), random.randint(0,COLS-1))
                    last_ai_step = now
                    continue

                # grid click
                col_i = (mx - PADDING) // CELL
                row_i = (my - PADDING - TOP_BAR) // CELL
                if 0 <= row_i < ROWS and 0 <= col_i < COLS:
                    if event.button == 1:
                        board.reveal(row_i, col_i)
                    elif event.button == 3:
                        board.toggle_flag(row_i, col_i)
                    ai.highlight.clear()

        # AI tick
        if ai_active and board.state == "playing" and now - last_ai_step >= AI_DELAY:
            ai.highlight.clear()
            ai.step()
            last_ai_step = now


        render(screen, board, ai, font_num, font_ui, font_big, ai_active, btn_rect, mx, my)
        clock.tick(60)

if __name__ == "__main__":
    main()
