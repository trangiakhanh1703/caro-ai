"""Kiểm thử đơn vị cho module phân tích dữ liệu và xuất biểu đồ analyze.py."""

import csv
import tempfile
import unittest
from pathlib import Path

from analyze import (
    analyze_data,
    export_outputs,
    generate_charts,
    load_and_validate,
    plt,
)
from run_game import GAMES_COLUMNS, MOVES_COLUMNS


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sample_game(
    game_id: str,
    pair_id: str,
    x_agent: str,
    o_agent: str,
    result: str,
    num_moves: int | str = 2,
) -> dict:
    return {
        "game_id": game_id,
        "pair_id": pair_id,
        "x_agent": x_agent,
        "o_agent": o_agent,
        "x_seed": 100,
        "o_seed": 101,
        "result": result,
        "num_moves": num_moves,
    }


def _sample_move(
    game_id: str,
    turn_number: int | str,
    player: str,
    agent_name: str,
    elapsed_ms: float,
    depth: int | str = "",
    max_candidates: int | str = "",
    nodes_visited: int | str = "",
) -> dict:
    return {
        "game_id": game_id,
        "turn_number": turn_number,
        "player": player,
        "agent_name": agent_name,
        "row": 4,
        "col": 4,
        "elapsed_ms": elapsed_ms,
        "depth": depth,
        "max_candidates": max_candidates,
        "nodes_visited": nodes_visited,
        "iterations": "",
        "exploration_c": "",
        "iterations_run": "",
        "selected_move_visits": "",
    }


class TestAnalyze(unittest.TestCase):
    """Bộ kiểm thử cho khử trùng lặp, chuẩn hóa X/O và xử lý CSV lỗi schema."""

    def test_deduplicate_games_and_moves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir1, dir2 = root / "run1", root / "run2"

            g1 = _sample_game("g_01", "p_01", "alpha_beta", "random", "x_win", 2)
            m1 = [
                _sample_move("g_01", 1, "X", "alpha_beta", 8.0, depth=2, max_candidates=12, nodes_visited=50),
                _sample_move("g_01", 2, "O", "random", 0.02),
            ]

            _write_csv(dir1 / "games.csv", GAMES_COLUMNS, [g1])
            _write_csv(dir1 / "moves.csv", MOVES_COLUMNS, m1)
            _write_csv(dir2 / "games.csv", GAMES_COLUMNS, [g1])
            _write_csv(dir2 / "moves.csv", MOVES_COLUMNS, m1)

            games, moves, warnings = load_and_validate([dir1, dir2])
            self.assertEqual(len(games), 1)
            self.assertEqual(len(moves), 2)
            self.assertTrue(any("trùng game_id" in w for w in warnings))

    def test_invalid_csv_schema_and_non_numeric_values_do_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            bad_schema_dir = root / "bad_schema"
            _write_csv(
                bad_schema_dir / "games.csv",
                ["game_id", "x_agent", "o_agent", "result"],
                [{"game_id": "g_bad", "x_agent": "random", "o_agent": "random", "result": "draw"}],
            )
            _write_csv(bad_schema_dir / "moves.csv", MOVES_COLUMNS, [])

            bad_rows_dir = root / "bad_rows"
            games_rows = [
                _sample_game("g_nan_moves", "p1", "random", "random", "draw", "abc"),
                _sample_game("g_nan_turn", "p2", "alpha_beta", "random", "x_win", 1),
                _sample_game("g_ok", "p3", "alpha_beta", "random", "x_win", 2),
            ]
            moves_rows = [
                _sample_move("g_nan_turn", "not_a_number", "X", "alpha_beta", 5.0),
                _sample_move("g_ok", 1, "X", "alpha_beta", 6.0, depth=2, max_candidates=12, nodes_visited=40),
                _sample_move("g_ok", 2, "O", "random", 0.01),
            ]
            _write_csv(bad_rows_dir / "games.csv", GAMES_COLUMNS, games_rows)
            _write_csv(bad_rows_dir / "moves.csv", MOVES_COLUMNS, moves_rows)

            games, moves, warnings = load_and_validate([bad_schema_dir, bad_rows_dir])
            self.assertEqual(len(games), 1)
            self.assertEqual(games[0]["game_id"], "g_ok")
            self.assertEqual(len(moves), 2)
            self.assertGreaterEqual(len(warnings), 3)

    def test_paired_side_swapping_and_winrates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "paired"
            games_rows = [
                _sample_game("g1", "p1", "alpha_beta", "random", "x_win", 2),
                _sample_game("g2", "p1", "random", "alpha_beta", "x_win", 2),
            ]
            moves_rows = [
                _sample_move("g1", 1, "X", "alpha_beta", 10.0, depth=2, max_candidates=12, nodes_visited=100),
                _sample_move("g1", 2, "O", "random", 0.02),
                _sample_move("g2", 1, "X", "random", 0.04),
                _sample_move("g2", 2, "O", "alpha_beta", 20.0, depth=2, max_candidates=12, nodes_visited=200),
            ]
            _write_csv(d / "games.csv", GAMES_COLUMNS, games_rows)
            _write_csv(d / "moves.csv", MOVES_COLUMNS, moves_rows)

            games, moves, warnings = load_and_validate([d])
            self.assertEqual(warnings, [])
            matchup_rows, agent_rows, meta = analyze_data(games, moves)

            self.assertEqual(meta["total_games"], 2)
            self.assertEqual(len(matchup_rows), 1)
            m = matchup_rows[0]
            self.assertEqual(m["agent_a"], "alpha_beta(d=2, cand=12)")
            self.assertEqual(m["agent_b"], "random")
            self.assertEqual(m["a_wins"], 1)
            self.assertEqual(m["b_wins"], 1)
            self.assertEqual(m["a_win_pct"], 50.0)
            self.assertEqual(m["a_win_as_x_pct"], 100.0)
            self.assertEqual(m["a_win_as_o_pct"], 0.0)
            self.assertEqual(m["a_avg_ms"], 15.0)
            self.assertEqual(m["a_avg_nodes"], 150.0)

            out_dir = Path(tmp) / "out"
            charts = generate_charts(matchup_rows, agent_rows, out_dir)
            export_outputs(matchup_rows, agent_rows, meta, warnings, charts, out_dir)
            self.assertTrue((out_dir / "analysis_report.md").exists())
            self.assertTrue((out_dir / "analysis_matchups.csv").exists())
            self.assertTrue((out_dir / "analysis_agents.csv").exists())
            if plt is not None:
                self.assertEqual(len(charts), 2)


if __name__ == "__main__":
    unittest.main()