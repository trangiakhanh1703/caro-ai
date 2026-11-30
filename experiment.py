"""Khung chạy thực nghiệm, ghép cặp hoán đổi X/O, tổng hợp thống kê và xuất CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

from run_game import AGENT_MODULES, GAMES_COLUMNS, MOVES_COLUMNS, play_game

SUMMARY_COLUMNS = [
    "series_name",
    "agent_a",
    "config_a",
    "agent_b",
    "config_b",
    "total_games",
    "a_wins",
    "b_wins",
    "draws",
    "a_win_rate_pct",
    "b_win_rate_pct",
    "avg_moves_per_game",
    "avg_nodes_per_search_move",
    "total_time_sec",
    "avg_game_time_sec",
]


def run_paired_series(
    *,
    series_name: str,
    agent_a: str,
    config_a: dict[str, int | float],
    agent_b: str,
    config_b: dict[str, int | float],
    num_pairs: int = 10,
    base_seed: int = 1000,
) -> tuple[list[dict], list[dict]]:
    """Chạy num_pairs cặp ván đấu (mỗi cặp 2 ván hoán đổi quân đi trước X/O)."""
    all_games: list[dict] = []
    all_moves: list[dict] = []

    for pair_idx in range(1, num_pairs + 1):
        pair_id = f"{series_name}_p{pair_idx:02d}"
        seed_a = base_seed + pair_idx * 2
        seed_b = base_seed + pair_idx * 2 + 1

        # Ván 1: A cầm X (đi trước), B cầm O
        g1_summary, g1_moves = play_game(
            x_agent=agent_a,
            o_agent=agent_b,
            x_config=config_a,
            o_config=config_b,
            x_seed=seed_a,
            o_seed=seed_b,
            game_id=f"{pair_id}_g1",
            pair_id=pair_id,
        )
        all_games.append(g1_summary)
        all_moves.extend(g1_moves)

        # Ván 2: Hoán đổi — B cầm X (đi trước), A cầm O
        g2_summary, g2_moves = play_game(
            x_agent=agent_b,
            o_agent=agent_a,
            x_config=config_b,
            o_config=config_a,
            x_seed=seed_b,
            o_seed=seed_a,
            game_id=f"{pair_id}_g2",
            pair_id=pair_id,
        )
        all_games.append(g2_summary)
        all_moves.extend(g2_moves)

    return all_games, all_moves


def run_paired_series_with_summary(
    *,
    series_name: str,
    agent_a: str,
    config_a: dict[str, int | float],
    agent_b: str,
    config_b: dict[str, int | float],
    num_pairs: int = 10,
    base_seed: int = 1000,
) -> tuple[list[dict], list[dict], dict]:
    """Chạy chuỗi cặp ván đấu kèm đo thời gian và tổng hợp bảng thống kê."""
    series_start = perf_counter()
    all_games, all_moves = run_paired_series(
        series_name=series_name,
        agent_a=agent_a,
        config_a=config_a,
        agent_b=agent_b,
        config_b=config_b,
        num_pairs=num_pairs,
        base_seed=base_seed,
    )
    total_time_sec = perf_counter() - series_start

    a_wins = 0
    b_wins = 0
    draws = 0
    for idx, game in enumerate(all_games):
        result = game["result"]
        if idx % 2 == 0:  # Ván lẻ (g1): A cầm X, B cầm O
            if result == "x_win":
                a_wins += 1
            elif result == "o_win":
                b_wins += 1
            else:
                draws += 1
        else:  # Ván chẵn (g2): B cầm X, A cầm O
            if result == "x_win":
                b_wins += 1
            elif result == "o_win":
                a_wins += 1
            else:
                draws += 1

    total_games = len(all_games)
    nodes_list = [
        int(m["nodes_visited"])
        for m in all_moves
        if m.get("nodes_visited") not in (None, "")
    ]
    avg_nodes = round(sum(nodes_list) / len(nodes_list), 2) if nodes_list else 0.0

    summary_row = {
        "series_name": series_name,
        "agent_a": agent_a,
        "config_a": json.dumps(config_a, sort_keys=True),
        "agent_b": agent_b,
        "config_b": json.dumps(config_b, sort_keys=True),
        "total_games": total_games,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_win_rate_pct": round(a_wins / total_games * 100, 2) if total_games else 0.0,
        "b_win_rate_pct": round(b_wins / total_games * 100, 2) if total_games else 0.0,
        "avg_moves_per_game": round(len(all_moves) / total_games, 2) if total_games else 0.0,
        "avg_nodes_per_search_move": avg_nodes,
        "total_time_sec": round(total_time_sec, 4),
        "avg_game_time_sec": round(total_time_sec / total_games, 4) if total_games else 0.0,
    }
    return all_games, all_moves, summary_row


def export_csv(
    games: list[dict],
    moves: list[dict],
    output_dir: str | Path = "results",
    summaries: list[dict] | None = None,
) -> None:
    """Xuất danh sách kết quả ván đấu, nước đi và bảng tóm tắt ra CSV."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    games_file = out_path / "games.csv"
    moves_file = out_path / "moves.csv"

    with games_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=GAMES_COLUMNS)
        writer.writeheader()
        writer.writerows(games)

    with moves_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MOVES_COLUMNS)
        writer.writeheader()
        writer.writerows(moves)

    print(f"Exported {len(games)} games -> {games_file}")
    print(f"Exported {len(moves)} moves -> {moves_file}")

    if summaries:
        summary_file = out_path / "summary.csv"
        with summary_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(summaries)
        print(f"Exported {len(summaries)} series summaries -> {summary_file}")


def print_summary_table(summaries: list[dict]) -> None:
    """In bảng tóm tắt kết quả thực nghiệm ra terminal."""
    print("\n=== BẢNG TÓM TẮT THỰC NGHIỆM ===")
    header = (
        f"{'Series':<28} | {'A vs B':<22} | {'Games':>5} | "
        f"{'A-B-D':<9} | {'AvgMoves':>8} | {'AvgNodes':>9} | {'Time(s)':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in summaries:
        matchup = f"{row['agent_a']} vs {row['agent_b']}"
        record = f"{row['a_wins']}-{row['b_wins']}-{row['draws']}"
        print(
            f"{row['series_name']:<28} | {matchup:<22} | {row['total_games']:>5} | "
            f"{record:<9} | {row['avg_moves_per_game']:>8.1f} | "
            f"{row['avg_nodes_per_search_move']:>9.1f} | {row['total_time_sec']:>8.2f}"
        )


def run_week2_pilot(output_dir: str | Path = "results/week2_pilot") -> None:
    """Chạy đợt thử nghiệm nhỏ (Pilot Run) Tuần 2 trên các tác nhân hiện có."""
    pilot_matchups = [
        {
            "series_name": "w2_pilot_ab2_vs_random",
            "agent_a": "alpha_beta",
            "config_a": {"depth": 2, "max_candidates": 12},
            "agent_b": "random",
            "config_b": {},
            "num_pairs": 5,
            "base_seed": 2000,
        },
        {
            "series_name": "w2_pilot_mm2_vs_random",
            "agent_a": "minimax",
            "config_a": {"depth": 2, "max_candidates": 12},
            "agent_b": "random",
            "config_b": {},
            "num_pairs": 5,
            "base_seed": 2100,
        },
        {
            "series_name": "w2_pilot_ab2_vs_mm2",
            "agent_a": "alpha_beta",
            "config_a": {"depth": 2, "max_candidates": 12},
            "agent_b": "minimax",
            "config_b": {"depth": 2, "max_candidates": 12},
            "num_pairs": 2,
            "base_seed": 2200,
        },
        {
            "series_name": "w2_pilot_ab3_vs_ab2",
            "agent_a": "alpha_beta",
            "config_a": {"depth": 3, "max_candidates": 10},
            "agent_b": "alpha_beta",
            "config_b": {"depth": 2, "max_candidates": 10},
            "num_pairs": 2,
            "base_seed": 2300,
        },
    ]

    all_games: list[dict] = []
    all_moves: list[dict] = []
    summaries: list[dict] = []

    for cfg in pilot_matchups:
        print(f"Đang chạy {cfg['series_name']} ({cfg['num_pairs'] * 2} ván)...")
        games, moves, summary = run_paired_series_with_summary(**cfg)
        all_games.extend(games)
        all_moves.extend(moves)
        summaries.append(summary)

    export_csv(all_games, all_moves, output_dir=output_dir, summaries=summaries)
    print_summary_table(summaries)


def parse_config(text: str) -> dict[str, int | float]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError("Config phải là một đối tượng JSON")
    return data

def configure_console() -> None:
    """Dùng UTF-8 khi đầu ra Windows đang mặc định ở bảng mã không hỗ trợ tiếng Việt."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")

def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser(description="Chạy thực nghiệm đối kháng Caro AI")
    parser.add_argument(
        "--mode",
        choices=["pilot", "single"],
        default="pilot",
        help="pilot: chạy bộ thử nghiệm Tuần 2; single: chạy 1 cặp đấu tùy chỉnh",
    )
    parser.add_argument("--series-name", default="custom_series")
    parser.add_argument("--agent-a", choices=AGENT_MODULES, default="alpha_beta")
    parser.add_argument("--a-config", type=parse_config, default={"depth": 2, "max_candidates": 12})
    parser.add_argument("--agent-b", choices=AGENT_MODULES, default="random")
    parser.add_argument("--b-config", type=parse_config, default={})
    parser.add_argument("--pairs", type=int, default=5, help="Số cặp ván (mỗi cặp 2 ván X/O)")
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--output-dir", default="results/week2_pilot")
    args = parser.parse_args()

    if args.mode == "pilot":
        run_week2_pilot(output_dir=args.output_dir)
    else:
        games, moves, summary = run_paired_series_with_summary(
            series_name=args.series_name,
            agent_a=args.agent_a,
            config_a=args.a_config,
            agent_b=args.agent_b,
            config_b=args.b_config,
            num_pairs=args.pairs,
            base_seed=args.seed,
        )
        export_csv(games, moves, output_dir=args.output_dir, summaries=[summary])
        print_summary_table([summary])


if __name__ == "__main__":
    main()