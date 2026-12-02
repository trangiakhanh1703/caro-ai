"""Kiem thu MCTS V2 voi heuristic rollout va gioi han vung danh."""

from __future__ import annotations

import unittest
from random import Random
from unittest.mock import patch

from game import EMPTY, O, X, GameState, apply_move, get_result, legal_moves, new_game
from minimax_agent import evaluate_state
from mcts_heuristic_agent import (
    choose_move,
    get_local_candidate_moves,
    _score_delta_for_move,
    heuristic_rollout,
    select_rollout_move,
)


def state_from_rows(rows: list[str], current_player: int) -> GameState:
    symbols = {".": EMPTY, "X": X, "O": O}
    return GameState(
        board=[[symbols[cell] for cell in row] for row in rows],
        current_player=current_player,
    )


class OpeningAndLocalityTests(unittest.TestCase):
    def test_first_x_move_is_center(self) -> None:
        move = select_rollout_move(new_game(), Random(7))
        self.assertEqual(move, (4, 4))

    def test_first_o_move_is_adjacent_to_center_x(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", ".........", "....X....",
             ".........", ".........", ".........", "........."],
            O,
        )
        move = select_rollout_move(state, Random(7))
        self.assertLessEqual(max(abs(move[0] - 4), abs(move[1] - 4)), 1)
        self.assertNotEqual(move, (4, 4))

    def test_every_candidate_is_within_one_cell_of_an_existing_stone(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", "...O.....", "....X....",
             ".....X...", ".........", ".........", "........."],
            O,
        )
        stones = [
            (r, c)
            for r in range(9)
            for c in range(9)
            if state.board[r][c] != EMPTY
        ]
        candidates = get_local_candidate_moves(state)
        self.assertTrue(candidates)
        for move in candidates:
            self.assertTrue(
                any(
                    max(abs(move[0] - r), abs(move[1] - c)) <= 1
                    for r, c in stones
                ),
                msg=f"Nuoc {move} vuot qua pham vi radius 1",
            )

    def test_choose_move_also_forces_x_opening_center(self) -> None:
        move, stats = choose_move(
            new_game(),
            config={"iterations": 4, "exploration_c": 1.4},
            rng=Random(42),
        )
        self.assertEqual(move, (4, 4))
        self.assertEqual(stats["root_candidate_count"], 1)
        self.assertEqual(stats["candidate_radius"], 1)

    def test_choose_move_keeps_o_opening_next_to_x(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", ".........", "....X....",
             ".........", ".........", ".........", "........."],
            O,
        )
        move, _ = choose_move(
            state,
            config={"iterations": 8, "exploration_c": 1.4},
            rng=Random(42),
        )
        self.assertLessEqual(max(abs(move[0] - 4), abs(move[1] - 4)), 1)
        self.assertNotEqual(move, (4, 4))


class TacticalHeuristicTests(unittest.TestCase):
    def test_prefers_immediate_winning_move(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", ".........", "XXXX.....",
             ".........", ".........", ".........", "........."],
            X,
        )
        self.assertEqual(select_rollout_move(state, Random(7)), (4, 4))

    def test_prioritizes_blocking_opponent_immediate_win(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", ".........", "OOOO.....",
             ".........", ".........", ".........", "........."],
            X,
        )
        self.assertEqual(select_rollout_move(state, Random(7)), (4, 4))

    def test_blocks_opponent_fork_square(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", "....O....", "...O.O...",
             "....O....", ".........", ".........", "........."],
            X,
        )
        # O co the danh (4,4) de tao hai huong ba mo hai dau.
        self.assertEqual(
            select_rollout_move(state, Random(19), rollout_top_k=1),
            (4, 4),
        )

    def test_prioritizes_blocking_opponent_open_three(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", ".........", "...OOO...",
             ".........", ".........", ".........", "........."],
            X,
        )
        move = select_rollout_move(state, Random(5), rollout_top_k=1)
        self.assertIn(move, {(4, 2), (4, 6)})

    def test_prefers_creating_open_four(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", ".........", "...XXX...",
             ".........", ".........", ".........", "........."],
            X,
        )
        move = select_rollout_move(state, Random(5), rollout_top_k=1)
        self.assertIn(move, {(4, 2), (4, 6)})

    def test_prefers_creating_open_three(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", ".........", "...XX....",
             ".........", ".........", ".........", "........."],
            X,
        )
        move = select_rollout_move(state, Random(5), rollout_top_k=1)
        self.assertIn(move, {(4, 2), (4, 5)})

    def test_rollout_finishes_immediate_win_without_mutating_input(self) -> None:
        state = state_from_rows(
            [".........", ".........", ".........", ".........", "XXXX.....",
             ".........", ".........", ".........", "........."],
            X,
        )
        before = [row.copy() for row in state.board]
        result = heuristic_rollout(state, Random(11))
        self.assertEqual(result, "x_win")
        self.assertEqual(state.board, before)
        self.assertEqual(state.current_player, X)

    def test_rollout_move_is_legal(self) -> None:
        state = new_game()
        move = select_rollout_move(state, Random(42))
        self.assertIn(move, legal_moves(state))


class HeuristicEfficiencyTests(unittest.TestCase):
    def test_incremental_score_matches_minimax_full_evaluation(self) -> None:
        state = state_from_rows(
            ["X..O.....", ".........", "..X......", "....O....", ".....X...",
             ".........", "......O..", ".........", "........."],
            X,
        )
        baseline = evaluate_state(state, X)
        for move in get_local_candidate_moves(state)[:20]:
            expected = evaluate_state(apply_move(state, move), X) - baseline
            actual = _score_delta_for_move(state.board, move, X)
            self.assertAlmostEqual(actual, expected, places=6, msg=f"move={move}")

    def test_rollout_uses_minimax_cutoff_after_configured_depth(self) -> None:
        with patch("mcts_heuristic_agent.select_rollout_move", return_value=(4, 4)), \
             patch("mcts_heuristic_agent.evaluate_state", return_value=801.0):
            result = heuristic_rollout(
                new_game(), Random(1), rollout_max_depth=1
            )
        self.assertEqual(result, "x_win")


class HeuristicMCTSChooseMoveTests(unittest.TestCase):
    def test_returns_legal_move_and_expected_stats(self) -> None:
        state = new_game()
        move, stats = choose_move(
            state,
            config={"iterations": 12, "exploration_c": 1.4},
            rng=Random(42),
        )
        self.assertIn(move, legal_moves(state))
        self.assertEqual(stats["iterations_run"], 12)
        self.assertGreaterEqual(stats["selected_move_visits"], 1)
        self.assertEqual(stats["rollout_max_depth"], 24)

    def test_is_reproducible_for_same_seed(self) -> None:
        config = {
            "iterations": 12,
            "exploration_c": 1.4,
            "rollout_candidates": 12,
            "rollout_top_k": 3,
        }
        first = choose_move(new_game(), config=config, rng=Random(123))
        second = choose_move(new_game(), config=config, rng=Random(123))
        self.assertEqual(first, second)

    def test_rejects_invalid_rollout_config(self) -> None:
        for config in (
            {"iterations": 0},
            {"rollout_candidates": 0},
            {"rollout_top_k": 0},
            {"rollout_max_depth": 0},
            {"exploration_c": 0},
        ):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    choose_move(new_game(), config=config, rng=Random(1))


if __name__ == "__main__":
    unittest.main()
