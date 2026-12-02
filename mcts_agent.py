"""Tác nhân Monte Carlo Tree Search (MCTS) với Upper Confidence Bound for Trees.

Mọi thao tác trên trạng thái và luật Caro đều được ủy quyền cho ``game.py``.
Phần thưởng của mỗi nút được lưu theo góc nhìn ``player_just_moved``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, log, sqrt
from random import Random

from game import GameResult, GameState, Move, apply_move, get_result, legal_moves

DEFAULT_ITERATIONS = 300
DEFAULT_EXPLORATION_C = 1.4


@dataclass
class Node:
    """Một nút trong cây tìm kiếm MCTS.

    ``player_just_moved`` là quân đã đi để tạo ra trạng thái của nút. Với nút
    gốc, quy ước là ``-state.current_player`` như mô tả trong AI.md.
    """

    state: GameState
    parent: Node | None = None
    children: list[Node] = field(default_factory=list)
    move: Move | None = None
    untried_moves: list[Move] | None = None
    player_just_moved: int | None = None
    visit_count: int = 0
    total_reward: float = 0.0

    def __post_init__(self) -> None:
        if self.untried_moves is None:
            self.untried_moves = legal_moves(self.state)
        if self.player_just_moved is None:
            self.player_just_moved = -self.state.current_player
        if self.player_just_moved not in (-1, 1):
            raise ValueError("player_just_moved phải là X (1) hoặc O (-1)")
        if self.visit_count < 0:
            raise ValueError("visit_count không được âm")


def _validate_exploration_c(exploration_c: int | float) -> float:
    """Kiểm tra hệ số khám phá dùng trong UCT."""
    if type(exploration_c) not in (int, float) or not isfinite(exploration_c):
        raise ValueError("exploration_c phải là số hữu hạn")
    if exploration_c < 0:
        raise ValueError("exploration_c không được âm")
    return float(exploration_c)


def uct_score(child: Node, exploration_c: int | float) -> float:
    """Tính UCT = W/N + c * sqrt(log(N_parent) / N).

    Nút chưa được thăm được ưu tiên bằng điểm +inf. Trường hợp dữ liệu nút
    không nhất quán (cha chưa được thăm nhưng con đã được thăm) cũng được
    xử lý an toàn, không thực hiện log(0) hoặc chia cho 0.
    """
    c = _validate_exploration_c(exploration_c)
    if child.parent is None:
        raise ValueError("Không thể tính UCT cho nút gốc vì nút không có cha")
    if child.visit_count == 0 or child.parent.visit_count <= 0:
        return float("inf")

    exploitation = child.total_reward / child.visit_count
    exploration = c * sqrt(log(child.parent.visit_count) / child.visit_count)
    return exploitation + exploration


def select_child(node: Node, exploration_c: int | float) -> Node:
    """Chọn nút con theo UCT, luôn ưu tiên nút chưa được thăm."""
    c = _validate_exploration_c(exploration_c)
    if not node.children:
        raise ValueError("Nút hiện tại chưa có nút con để lựa chọn")

    for child in node.children:
        if child.visit_count == 0:
            return child

    return max(node.children, key=lambda child: uct_score(child, c))


def expand_node(node: Node, rng: Random) -> Node:
    """Mở rộng một nước chưa thử và tạo nút con tương ứng."""
    if not node.untried_moves:
        raise ValueError("Nút hiện tại không còn nước đi chưa mở rộng")

    move = rng.choice(node.untried_moves)
    node.untried_moves.remove(move)
    next_state = apply_move(node.state, move)
    child = Node(
        state=next_state,
        parent=node,
        move=move,
        untried_moves=legal_moves(next_state),
        player_just_moved=node.state.current_player,
    )
    node.children.append(child)
    return child



def rollout(state: GameState, rng: Random) -> GameResult:
    """Mô phỏng ngẫu nhiên đến khi game.py xác định thắng hoặc hòa."""
    rollout_state = state

    while True:
        # legal_moves() đã kiểm tra trạng thái kết thúc
        # thông qua get_result() trong game.py.
        moves = legal_moves(rollout_state)

        if not moves:
            result = get_result(rollout_state)

            if result == "ongoing":
                raise RuntimeError(
                    "game.py trả trạng thái ongoing nhưng không có nước hợp lệ"
                )

            return result

        # Tiếp tục rollout bằng cách chọn ngẫu nhiên.
        rollout_state = apply_move(
            rollout_state,
            rng.choice(moves)
        )

def _reward_for_player(result: GameResult, player: int) -> float:
    """Chuyển kết quả ván thành phần thưởng theo góc nhìn một quân."""
    if result == "draw":
        return 0.5
    if result == "ongoing":
        raise ValueError("Không thể backpropagate khi ván chưa kết thúc")

    winner = 1 if result == "x_win" else -1
    return 1.0 if player == winner else 0.0


def backpropagate(node: Node, result: GameResult) -> None:
    """Cập nhật số lần thăm và tổng thưởng từ nút lá về đến nút gốc."""
    if result not in ("x_win", "o_win", "draw"):
        raise ValueError(f"Kết quả ván không hợp lệ để backpropagate: {result}")

    current: Node | None = node
    while current is not None:
        # __post_init__ bảo đảm trường này luôn là X hoặc O sau khi khởi tạo.
        assert current.player_just_moved in (-1, 1)
        current.visit_count += 1
        current.total_reward += _reward_for_player(result, current.player_just_moved)
        current = current.parent


def _read_config(config: dict[str, int | float]) -> tuple[int, float]:
    if not isinstance(config, dict):
        raise ValueError("config phải là dict")

    iterations = config.get("iterations", DEFAULT_ITERATIONS)
    exploration_c = config.get("exploration_c", DEFAULT_EXPLORATION_C)

    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations phải là số nguyên dương")
    if type(exploration_c) not in (int, float) or not isfinite(exploration_c):
        raise ValueError("exploration_c phải là số hữu hạn")
    if exploration_c <= 0:
        raise ValueError("exploration_c phải lớn hơn 0")

    return iterations, float(exploration_c)


def choose_move(
    state: GameState,
    *,
    config: dict[str, int | float],
    rng: Random,
) -> tuple[Move, dict[str, int | float]]:
    """Chọn nước đi bằng MCTS/UCT theo giao diện Agent chung của dự án."""
    iterations, exploration_c = _read_config(config)
    root_moves = legal_moves(state)
    if not root_moves:
        raise ValueError("Không còn nước đi hợp lệ để lựa chọn")

    root = Node(
        state=state,
        parent=None,
        move=None,
        untried_moves=root_moves.copy(),
        player_just_moved=-state.current_player,
    )

    for _ in range(iterations):
        node = root

        # Selection: đi xuống cây cho đến khi gặp nút còn nước chưa thử
        # hoặc nút lá không thể mở rộng thêm.
        while not node.untried_moves and node.children:
            node = select_child(node, exploration_c)

        # Expansion: thêm đúng một nước chưa được mở rộng.
        if node.untried_moves:
            node = expand_node(node, rng)

        # Rollout và Backpropagation.
        result = rollout(node.state, rng)
        backpropagate(node, result)

    # iterations >= 1 và trạng thái gốc đang diễn ra nên root có ít nhất một con.
    if not root.children:
        raise RuntimeError("MCTS không tạo được nút con từ trạng thái gốc")

    best_child = max(root.children, key=lambda child: child.visit_count)
    if best_child.move is None:
        raise RuntimeError("Nút con được chọn không lưu nước đi")

    stats: dict[str, int | float] = {
        "iterations_run": iterations,
        "selected_move_visits": best_child.visit_count,
    }
    return best_child.move, stats
