"""Kiểm thử MCTS/UCT, quy ước phần thưởng và tích hợp Agent."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path
from random import Random

from experiment import export_csv
from game import EMPTY, O, X, GameState, apply_move, get_result, legal_moves, new_game
from mcts_agent import (
    Node,
    backpropagate,
    choose_move,
    expand_node,
    rollout,
    select_child,
    uct_score,
)
from run_game import MOVES_COLUMNS, play_game


def state_from_rows(rows: list[str], current_player: int) -> GameState:
    symbols = {".": EMPTY, "X": X, "O": O}
    return GameState(
        board=[[symbols[cell] for cell in row] for row in rows],
        current_player=current_player,
    )


class MCTSNodeAndUCTTest(unittest.TestCase):
    def test_node_initializes_legal_untried_moves_and_player(self) -> None:
        state = new_game()
        node = Node(state=state)
        self.assertEqual(node.untried_moves, legal_moves(state))
        self.assertEqual(node.player_just_moved, O)
        self.assertEqual(node.visit_count, 0)
        self.assertEqual(node.total_reward, 0.0)

    def test_uct_formula_is_exact(self) -> None:
        parent = Node(state=new_game(), untried_moves=[], player_just_moved=O)
        parent.visit_count = 16
        child = Node(
            state=apply_move(parent.state, (4, 4)),
            parent=parent,
            move=(4, 4),
            untried_moves=[],
            player_just_moved=X,
            visit_count=4,
            total_reward=3.0,
        )
        expected = 3.0 / 4 + 1.4 * math.sqrt(math.log(16) / 4)
        self.assertAlmostEqual(uct_score(child, 1.4), expected, places=12)

    def test_uct_unvisited_child_has_infinite_priority(self) -> None:
        parent = Node(state=new_game(), untried_moves=[], player_just_moved=O)
        parent.visit_count = 5
        child = Node(
            state=apply_move(parent.state, (4, 4)),
            parent=parent,
            move=(4, 4),
            untried_moves=[],
            player_just_moved=X,
            visit_count=0,
        )
        self.assertEqual(uct_score(child, 1.4), float("inf"))

    def test_select_child_prefers_unvisited_child(self) -> None:
        parent = Node(state=new_game(), untried_moves=[], player_just_moved=O)
        parent.visit_count = 20
        visited = Node(
            state=apply_move(parent.state, (0, 0)), parent=parent, move=(0, 0),
            untried_moves=[], player_just_moved=X, visit_count=10, total_reward=10.0,
        )
        unvisited = Node(
            state=apply_move(parent.state, (0, 1)), parent=parent, move=(0, 1),
            untried_moves=[], player_just_moved=X, visit_count=0,
        )
        parent.children.extend([visited, unvisited])
        self.assertIs(select_child(parent, 1.4), unvisited)

    def test_uct_handles_zero_parent_visits_without_division_error(self) -> None:
        parent = Node(state=new_game(), untried_moves=[], player_just_moved=O)
        child = Node(
            state=apply_move(parent.state, (4, 4)), parent=parent, move=(4, 4),
            untried_moves=[], player_just_moved=X, visit_count=1, total_reward=1.0,
        )
        self.assertEqual(uct_score(child, 1.4), float("inf"))


class MCTSOperationsTest(unittest.TestCase):
    def test_expansion_uses_rng_and_game_apply_move(self) -> None:
        state = new_game()
        parent = Node(state=state)
        expected_move = Random(7).choice(legal_moves(state))
        child = expand_node(parent, Random(7))
        self.assertEqual(child.move, expected_move)
        self.assertEqual(child.state.board[expected_move[0]][expected_move[1]], X)
        self.assertEqual(child.state.current_player, O)
        self.assertNotIn(expected_move, parent.untried_moves)
        self.assertEqual(len(parent.children), 1)

    def test_rollout_returns_terminal_result_without_mutating_input(self) -> None:
        state = new_game()
        before = [row.copy() for row in state.board]
        result = rollout(state, Random(9))
        self.assertIn(result, ("x_win", "o_win", "draw"))
        self.assertEqual(state.board, before)
        self.assertEqual(state.current_player, X)

    def test_backpropagation_uses_player_just_moved_perspective(self) -> None:
        root_state = new_game()
        root = Node(state=root_state, player_just_moved=O)
        x_state = apply_move(root_state, (4, 4))
        x_node = Node(
            state=x_state, parent=root, move=(4, 4), player_just_moved=X,
        )
        o_state = apply_move(x_state, (4, 5))
        o_node = Node(
            state=o_state, parent=x_node, move=(4, 5), player_just_moved=O,
        )
        backpropagate(o_node, "x_win")

        self.assertEqual((root.visit_count, root.total_reward), (1, 0.0))
        self.assertEqual((x_node.visit_count, x_node.total_reward), (1, 1.0))
        self.assertEqual((o_node.visit_count, o_node.total_reward), (1, 0.0))

    def test_draw_gives_half_reward_to_each_node(self) -> None:
        root = Node(state=new_game(), player_just_moved=O)
        child = Node(
            state=apply_move(root.state, (4, 4)), parent=root,
            move=(4, 4), player_just_moved=X,
        )
        backpropagate(child, "draw")
        self.assertEqual(root.total_reward, 0.5)
        self.assertEqual(child.total_reward, 0.5)


class MCTSChooseMoveTest(unittest.TestCase):
    def test_returns_legal_move_and_exact_stats(self) -> None:
        state = new_game()
        move, stats = choose_move(
            state, config={"iterations": 17, "exploration_c": 1.4}, rng=Random(42)
        )
        self.assertIn(move, legal_moves(state))
        self.assertEqual(set(stats), {"iterations_run", "selected_move_visits"})
        self.assertEqual(stats["iterations_run"], 17)
        self.assertGreaterEqual(stats["selected_move_visits"], 1)
        self.assertLessEqual(stats["selected_move_visits"], 17)

    def test_does_not_mutate_input_state(self) -> None:
        state = apply_move(new_game(), (4, 4))
        board_before = [row.copy() for row in state.board]
        player_before = state.current_player
        choose_move(state, config={"iterations": 12}, rng=Random(3))
        self.assertEqual(state.board, board_before)
        self.assertEqual(state.current_player, player_before)

    def test_works_for_both_x_and_o(self) -> None:
        states = [new_game(), apply_move(new_game(), (4, 4))]
        for state in states:
            with self.subTest(current_player=state.current_player):
                move, _ = choose_move(
                    state, config={"iterations": 8, "exploration_c": 1.0}, rng=Random(11)
                )
                self.assertIn(move, legal_moves(state))

    def test_terminal_win_and_draw_states_are_rejected(self) -> None:
        won = state_from_rows(
            [".........", ".........", ".........", ".........", "XXXXX....",
             ".........", ".........", ".........", "........."], O,
        )
        draw_board = [
            [X if (row + 2 * col) % 4 < 2 else O for col in range(9)]
            for row in range(9)
        ]
        drawn = GameState(board=draw_board, current_player=X)
        self.assertEqual(get_result(won), "x_win")
        self.assertEqual(get_result(drawn), "draw")
        for state in (won, drawn):
            with self.subTest(result=get_result(state)):
                with self.assertRaises(ValueError):
                    choose_move(state, config={"iterations": 2}, rng=Random(0))

    def test_runs_requested_iteration_counts_and_all_configs(self) -> None:
        configs = [
            {"iterations": 100, "exploration_c": 1.4},
            {"iterations": 300, "exploration_c": 1.4},
            {"iterations": 500, "exploration_c": 1.4},
            {"iterations": 300, "exploration_c": 0.5},
            {"iterations": 300, "exploration_c": 1.0},
            {"iterations": 300, "exploration_c": 2.0},
        ]
        for config in configs:
            with self.subTest(config=config):
                move, stats = choose_move(new_game(), config=config, rng=Random(42))
                self.assertIn(move, legal_moves(new_game()))
                self.assertEqual(stats["iterations_run"], config["iterations"])
                self.assertGreaterEqual(stats["selected_move_visits"], 1)

    def test_same_seed_and_config_are_reproducible(self) -> None:
        config = {"iterations": 35, "exploration_c": 1.4}
        first = choose_move(new_game(), config=config, rng=Random(1234))
        second = choose_move(new_game(), config=config, rng=Random(1234))
        self.assertEqual(first, second)

    def test_rejects_invalid_configuration(self) -> None:
        invalid_configs = [
            {"iterations": 0},
            {"iterations": -1},
            {"iterations": 1.5},
            {"iterations": True},
            {"exploration_c": 0},
            {"exploration_c": -0.5},
            {"exploration_c": float("inf")},
        ]
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    choose_move(new_game(), config=config, rng=Random(0))


class MCTSRunnerIntegrationTest(unittest.TestCase):
    def test_mcts_vs_random_and_mcts_vs_alpha_beta_log_stats(self) -> None:
        matchups = [
            ("mcts", "random", {"iterations": 2, "exploration_c": 1.4}, {}),
            ("mcts", "alpha_beta", {"iterations": 1, "exploration_c": 1.4},
             {"depth": 2, "max_candidates": 4}),
        ]
        all_games = []
        all_moves = []
        for index, (x_agent, o_agent, x_config, o_config) in enumerate(matchups):
            with self.subTest(opponent=o_agent):
                summary, moves = play_game(
                    x_agent, o_agent,
                    x_config=x_config, o_config=o_config,
                    x_seed=101 + index, o_seed=201 + index,
                    game_id=f"mcts_integration_{index}", pair_id="mcts_test",
                )
                self.assertIn(summary["result"], ("x_win", "o_win", "draw"))
                mcts_rows = [row for row in moves if row["agent_name"] == "mcts"]
                self.assertTrue(mcts_rows)
                self.assertTrue(all(isinstance(row["iterations_run"], int) for row in mcts_rows))
                self.assertTrue(all(isinstance(row["selected_move_visits"], int) for row in mcts_rows))
                self.assertEqual(list(moves[0].keys()), MOVES_COLUMNS)
                all_games.append(summary)
                all_moves.extend(moves)

        # Xác nhận thống kê MCTS đi qua đúng pipeline xuất CSV hiện có.
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "mcts_csv"
            export_csv(all_games, all_moves, output_dir=output_dir)
            with (output_dir / "moves.csv").open(encoding="utf-8", newline="") as csv_file:
                csv_rows = list(csv.DictReader(csv_file))
            mcts_csv_rows = [row for row in csv_rows if row["agent_name"] == "mcts"]
            self.assertTrue(mcts_csv_rows)
            self.assertTrue(all(row["iterations_run"] for row in mcts_csv_rows))
            self.assertTrue(all(row["selected_move_visits"] for row in mcts_csv_rows))
            with (output_dir / "games.csv").open(encoding="utf-8", newline="") as csv_file:
                game_csv_rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(game_csv_rows), len(all_games))


if __name__ == "__main__":
    unittest.main()
