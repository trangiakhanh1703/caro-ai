"""MCTS/UCT voi Heuristic Rollout cai tien cho Caro 9x9.

V2 giu nguyen Selection, UCT va Backpropagation cua MCTS co so.
Phan duoc cai tien gom:
- Gioi han nuoc ung vien trong vung Chebyshev radius 1 quanh quan da co.
- X khai cuoc tai tam ban co; O di dau trong 8 o canh X.
- Dung bo danh gia trang thai cua MiniMax de xep hang nuoc Rollout.
- Nhan dien nuoc thang, nuoc chan thang va o co the tao fork (nuoc doi).
"""

from __future__ import annotations

from math import isfinite
from random import Random

from game import (
    BOARD_SIZE,
    EMPTY,
    GameResult,
    GameState,
    Move,
    apply_move,
    get_result,
)
from minimax_agent import (
    DEFENSE_WEIGHT,
    RUN_SCORES,
    _point_score,
    evaluate_state,
    score_line,
)
from mcts_agent import Node, backpropagate, select_child

DEFAULT_ITERATIONS = 300
DEFAULT_EXPLORATION_C = 1.4
DEFAULT_ROLLOUT_CANDIDATES = 12
DEFAULT_ROLLOUT_TOP_K = 3
DEFAULT_ROLLOUT_MAX_DEPTH = 24
ROLLOUT_CUTOFF_SCORE = 800.0
CANDIDATE_RADIUS = 1
FORK_BONUS = RUN_SCORES[(4, 2)]


def _read_config(
    config: dict[str, int | float],
) -> tuple[int, float, int, int, int]:
    """Doc va kiem tra cau hinh rieng cua MCTS heuristic."""
    if not isinstance(config, dict):
        raise ValueError("config phai la dict")

    iterations = config.get("iterations", DEFAULT_ITERATIONS)
    exploration_c = config.get("exploration_c", DEFAULT_EXPLORATION_C)
    rollout_candidates = config.get(
        "rollout_candidates", DEFAULT_ROLLOUT_CANDIDATES
    )
    rollout_top_k = config.get("rollout_top_k", DEFAULT_ROLLOUT_TOP_K)
    rollout_max_depth = config.get("rollout_max_depth", DEFAULT_ROLLOUT_MAX_DEPTH)

    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations phai la so nguyen duong")
    if type(exploration_c) not in (int, float) or not isfinite(exploration_c):
        raise ValueError("exploration_c phai la so huu han")
    if exploration_c <= 0:
        raise ValueError("exploration_c phai lon hon 0")
    if type(rollout_candidates) is not int or rollout_candidates < 1:
        raise ValueError("rollout_candidates phai la so nguyen duong")
    if type(rollout_top_k) is not int or rollout_top_k < 1:
        raise ValueError("rollout_top_k phai la so nguyen duong")
    if type(rollout_max_depth) is not int or rollout_max_depth < 1:
        raise ValueError("rollout_max_depth phai la so nguyen duong")

    return iterations, float(exploration_c), rollout_candidates, rollout_top_k, rollout_max_depth


def get_local_candidate_moves(
    state: GameState,
    *,
    radius: int = CANDIDATE_RADIUS,
) -> list[Move]:
    """Sinh nhanh cac o trong trong pham vi Chebyshev quanh quan da co.

    Khong goi legal_moves() vi ham do quet get_result() tren toan ban co.
    O khai cuoc dau tien X bi ep danh giua; O sau do chi co 8 o ke X.
    Neu toan bo vung radius da kin, fallback ve cac o trong con lai de tranh
    lam tac nhan bi ket khi ban co van con o hop le.
    """
    if type(radius) is not int or radius < 0:
        raise ValueError("radius phai la so nguyen khong am")

    board = state.board
    stones = [
        (row, col)
        for row in range(BOARD_SIZE)
        for col in range(BOARD_SIZE)
        if board[row][col] != EMPTY
    ]

    if not stones:
        center = (BOARD_SIZE // 2, BOARD_SIZE // 2)
        return [center] if board[center[0]][center[1]] == EMPTY else []

    candidates: set[Move] = set()
    for stone_row, stone_col in stones:
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                row, col = stone_row + dr, stone_col + dc
                if (
                    0 <= row < BOARD_SIZE
                    and 0 <= col < BOARD_SIZE
                    and board[row][col] == EMPTY
                ):
                    candidates.add((row, col))

    if candidates:
        return sorted(candidates)

    # Fallback an toan hiem gap: vung radius da bi lap kin nhung ban co chua day.
    return [
        (row, col)
        for row in range(BOARD_SIZE)
        for col in range(BOARD_SIZE)
        if board[row][col] == EMPTY
    ]


def _local_run(
    board: list[list[int]],
    row: int,
    col: int,
    player: int,
    row_step: int,
    col_step: int,
) -> tuple[int, int]:
    """Tinh do dai chuoi va so dau mo neu player dat quan tai (row, col)."""
    length, open_ends = 1, 0
    for sign in (1, -1):
        r = row + sign * row_step
        c = col + sign * col_step
        while (
            0 <= r < BOARD_SIZE
            and 0 <= c < BOARD_SIZE
            and board[r][c] == player
        ):
            length += 1
            r += sign * row_step
            c += sign * col_step
        if (
            0 <= r < BOARD_SIZE
            and 0 <= c < BOARD_SIZE
            and board[r][c] == EMPTY
        ):
            open_ends += 1
    return length, open_ends


_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _makes_five(board: list[list[int]], move: Move, player: int) -> bool:
    return any(
        _local_run(board, *move, player, row_step, col_step)[0] >= 5
        for row_step, col_step in _DIRECTIONS
    )


def _immediate_winning_moves(state: GameState, player: int) -> list[Move]:
    """Tim cac o ma player co the danh de thang ngay."""
    player_state = GameState(board=state.board, current_player=player)
    return [
        move
        for move in get_local_candidate_moves(player_state)
        if _makes_five(state.board, move, player)
    ]


def _threat_units_after_move(
    board: list[list[int]],
    move: Move,
    player: int,
) -> int:
    """Dem cac huong tao the ba/bon; bon mo hai dau tinh la hai mui nhon."""
    units = 0
    for row_step, col_step in _DIRECTIONS:
        length, open_ends = _local_run(
            board, *move, player, row_step, col_step
        )
        if length >= 4 and open_ends == 2:
            units += 2
        elif length >= 3 and open_ends >= 1:
            units += 1
    return units


def _opponent_fork_moves(state: GameState, opponent: int) -> list[Move]:
    """Tim o doi thu co the danh de tao it nhat hai mui tan cong.

    Chi sua tam mot o tren board roi khoi phuc, khong copy ca ban co cho tung
    ung vien. Phep kiem tra chi doc bon huong di qua o vua thu.
    """
    board = state.board
    fork_moves: list[Move] = []

    for move in get_local_candidate_moves(state):
        if _makes_five(board, move, opponent):
            continue
        row, col = move
        previous = board[row][col]
        board[row][col] = opponent
        try:
            if _threat_units_after_move(board, move, opponent) >= 2:
                fork_moves.append(move)
        finally:
            board[row][col] = previous

    return fork_moves


def _line_text(
    board: list[list[int]],
    start: Move,
    direction: tuple[int, int],
    perspective: int,
    override_move: Move | None = None,
    override_player: int | None = None,
) -> str:
    """Tao chuoi mot duong theo dung quy uoc X/O/_ cua MiniMax."""
    dr, dc = direction
    row, col = start
    chars = ["O"]  # bien ban co duoc xem nhu dau bi chan
    while 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
        if override_move == (row, col):
            value = override_player
        else:
            value = board[row][col]
        if value == perspective:
            chars.append("X")
        elif value == EMPTY:
            chars.append("_")
        else:
            chars.append("O")
        row += dr
        col += dc
    chars.append("O")
    return "".join(chars)


def _score_delta_for_move(board: list[list[int]], move: Move, player: int) -> float:
    """Tinh bien thien heuristic MiniMax chi tren bon duong qua nuoc di.

    Tuong duong delta cua evaluate_state() voi RUN_SCORES va GAP_PATTERNS,
    nhung tranh cham diem lai toan bo moi duong tren ban co cho moi ung vien.
    """
    row, col = move
    total_delta = 0.0
    for dr, dc in _DIRECTIONS:
        start_row, start_col = row, col
        while (
            0 <= start_row - dr < BOARD_SIZE
            and 0 <= start_col - dc < BOARD_SIZE
        ):
            start_row -= dr
            start_col -= dc
        start = (start_row, start_col)

        # MiniMax chi tinh cac duong co it nhat 5 o (LINES trong minimax_agent).
        line_length = 0
        check_row, check_col = start
        while 0 <= check_row < BOARD_SIZE and 0 <= check_col < BOARD_SIZE:
            line_length += 1
            check_row += dr
            check_col += dc
        if line_length < 5:
            continue

        before_me = score_line(_line_text(board, start, (dr, dc), player))
        after_me = score_line(
            _line_text(board, start, (dr, dc), player, move, player)
        )
        before_opp = score_line(_line_text(board, start, (dr, dc), -player))
        after_opp = score_line(
            _line_text(board, start, (dr, dc), -player, move, player)
        )
        total_delta += (after_me - before_me) - DEFENSE_WEIGHT * (after_opp - before_opp)

    return total_delta


def _ordered_candidates(
    state: GameState,
    rollout_candidates: int,
) -> list[Move]:
    """Xep hang ung vien radius 1 bang heuristic MiniMax theo cach gia tang.

    Chi tinh delta tren bon duong qua nuoc dang xet (bao gom GAP_PATTERNS),
    thay vi goi evaluate_state() 5 lan va quet lai toan bo ban co cho tung o.
    """
    local_moves = get_local_candidate_moves(state)
    if not local_moves:
        return []

    board = state.board
    player = state.current_player
    opponent = -player

    # 1. Thang ngay.
    winning_moves = [move for move in local_moves if _makes_five(board, move, player)]
    if winning_moves:
        return winning_moves[:rollout_candidates]

    # 2. Chan nuoc thang ngay cua doi thu.
    blocking_moves = [move for move in local_moves if _makes_five(board, move, opponent)]
    if blocking_moves:
        return blocking_moves[:rollout_candidates]

    # 3. Chan cac o doi thu co the dung de tao nuoc doi.
    fork_blocks = _opponent_fork_moves(state, opponent)
    if fork_blocks:
        fork_block_set = set(fork_blocks)
        return [move for move in local_moves if move in fork_block_set][:rollout_candidates]

    # 4. Loc nhanh bang point-score cua MiniMax (RUN_SCORES), sau do chi
    #    tinh delta chinh xac co GAP_PATTERNS tren mot nhom nho ung vien dau.
    #    Cach nay tranh goi score_line tren moi o trong moi buoc rollout.
    quick_scored = [
        (_point_score(board, move, player) + _point_score(board, move, opponent), move)
        for move in local_moves
    ]
    quick_scored.sort(key=lambda item: item[0], reverse=True)

    refine_count = min(len(quick_scored), max(3, min(rollout_candidates, 4)))
    refined: list[tuple[float, Move]] = []
    for _, move in quick_scored[:refine_count]:
        score = _score_delta_for_move(board, move, player)

        # Thuong nuoc tao it nhat hai mui tan cong doc lap.
        row, col = move
        board[row][col] = player
        try:
            if _threat_units_after_move(board, move, player) >= 2:
                score += FORK_BONUS
        finally:
            board[row][col] = EMPTY
        refined.append((score, move))

    refined.sort(key=lambda item: item[0], reverse=True)
    result = [move for _, move in refined]
    result.extend(move for _, move in quick_scored[refine_count:])
    return result[:rollout_candidates]


def select_rollout_move(
    state: GameState,
    rng: Random,
    *,
    rollout_candidates: int = DEFAULT_ROLLOUT_CANDIDATES,
    rollout_top_k: int = DEFAULT_ROLLOUT_TOP_K,
) -> Move:
    """Chon ngau nhien trong top-k nuoc da duoc heuristic MiniMax xep hang."""
    if type(rollout_candidates) is not int or rollout_candidates < 1:
        raise ValueError("rollout_candidates phai la so nguyen duong")
    if type(rollout_top_k) is not int or rollout_top_k < 1:
        raise ValueError("rollout_top_k phai la so nguyen duong")

    candidates = _ordered_candidates(state, rollout_candidates)
    if not candidates:
        raise ValueError("Khong con nuoc di hop le trong vung radius 1")
    preferred = candidates[: min(rollout_top_k, len(candidates))]
    return rng.choice(preferred)


def heuristic_rollout(
    state: GameState,
    rng: Random,
    *,
    rollout_candidates: int = DEFAULT_ROLLOUT_CANDIDATES,
    rollout_top_k: int = DEFAULT_ROLLOUT_TOP_K,
    rollout_max_depth: int = DEFAULT_ROLLOUT_MAX_DEPTH,
) -> GameResult:
    """Mo phong den ket thuc hoac cat tai co danh gia heuristic sau N ply."""
    if type(rollout_max_depth) is not int or rollout_max_depth < 1:
        raise ValueError("rollout_max_depth phai la so nguyen duong")
    # Chi can kiem tra trang thai dau vao mot lan. Trong rollout, moi nuoc moi
    # chi co the tao thang qua chinh o vua danh; khong can quet lai toan bo ban.
    initial_result = get_result(state)
    if initial_result != "ongoing":
        return initial_result

    # Sao chep mot lan cho ca rollout; cac nuoc sau cap nhat tren ban rieng nay.
    rollout_state = GameState(
        board=[row.copy() for row in state.board],
        current_player=state.current_player,
    )
    steps = 0
    while True:
        move = select_rollout_move(
            rollout_state,
            rng,
            rollout_candidates=rollout_candidates,
            rollout_top_k=rollout_top_k,
        )
        player = rollout_state.current_player
        row, col = move
        rollout_state.board[row][col] = player
        rollout_state.current_player = -player
        steps += 1

        if _makes_five(rollout_state.board, move, player):
            return "x_win" if player == 1 else "o_win"
        if not any(EMPTY in board_row for board_row in rollout_state.board):
            return "draw"

        if steps >= rollout_max_depth:
            # Quy doi diem danh gia MiniMax thanh ket qua mo phong de
            # Backpropagation van dung reward win/draw/loss cua MCTS V1.
            score_x = evaluate_state(rollout_state, 1)
            if score_x >= ROLLOUT_CUTOFF_SCORE:
                return "x_win"
            if score_x <= -ROLLOUT_CUTOFF_SCORE:
                return "o_win"
            return "draw"


def _expand_local_node(
    node: Node,
    rng: Random,
    rollout_candidates: int,
) -> Node:
    """Mo rong ngau nhien trong tap ung vien da loc va xep hang cua V2."""
    if not node.untried_moves:
        raise ValueError("Nut hien tai khong con nuoc chua mo rong")

    move = rng.choice(node.untried_moves)
    node.untried_moves.remove(move)
    next_state = apply_move(node.state, move)
    mover = node.state.current_player
    # Nut vua mo neu da thang thi khong can tinh tap ung vien cho no.
    if _makes_five(next_state.board, move, mover):
        child_untried_moves: list[Move] = []
    elif not any(EMPTY in row for row in next_state.board):
        child_untried_moves = []
    else:
        child_untried_moves = _ordered_candidates(next_state, rollout_candidates)
    child = Node(
        state=next_state,
        parent=node,
        move=move,
        untried_moves=child_untried_moves,
        player_just_moved=mover,
    )
    node.children.append(child)
    return child


def choose_move(
    state: GameState,
    *,
    config: dict[str, int | float],
    rng: Random,
) -> tuple[Move, dict[str, int | float]]:
    """Chon nuoc bang MCTS/UCT voi expansion va heuristic rollout radius 1."""
    (
        iterations,
        exploration_c,
        rollout_candidates,
        rollout_top_k,
        rollout_max_depth,
    ) = _read_config(config)

    root_moves = _ordered_candidates(state, rollout_candidates)
    if not root_moves:
        raise ValueError("Khong con nuoc di hop le trong vung radius 1")

    root = Node(
        state=state,
        parent=None,
        move=None,
        untried_moves=root_moves.copy(),
        player_just_moved=-state.current_player,
    )

    for _ in range(iterations):
        node = root

        while not node.untried_moves and node.children:
            node = select_child(node, exploration_c)

        if node.untried_moves:
            node = _expand_local_node(node, rng, rollout_candidates)

        result = heuristic_rollout(
            node.state,
            rng,
            rollout_candidates=rollout_candidates,
            rollout_top_k=rollout_top_k,
            rollout_max_depth=rollout_max_depth,
        )
        backpropagate(node, result)

    if not root.children:
        raise RuntimeError("MCTS khong tao duoc nut con tu nut goc")

    best_child = max(root.children, key=lambda child: child.visit_count)
    if best_child.move is None:
        raise RuntimeError("Nut con duoc chon khong luu nuoc di")

    return best_child.move, {
        "iterations_run": iterations,
        "selected_move_visits": best_child.visit_count,
        "root_candidate_count": len(root_moves),
        "candidate_radius": CANDIDATE_RADIUS,
        "rollout_max_depth": rollout_max_depth,
    }
