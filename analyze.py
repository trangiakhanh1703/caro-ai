"""Tổng hợp dữ liệu thực nghiệm CSV, kiểm tra tính toàn vẹn và xuất biểu đồ báo cáo."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]

REQUIRED_GAMES_COLUMNS = {"game_id", "x_agent", "o_agent", "result", "num_moves"}
REQUIRED_MOVES_COLUMNS = {"game_id", "turn_number", "player", "agent_name", "elapsed_ms"}


def configure_console() -> None:
    """Dùng UTF-8 khi đầu ra Windows đang mặc định ở bảng mã không hỗ trợ tiếng Việt."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def _safe_int(value: object) -> int | None:
    """Chuyển đổi an toàn sang int, trả về None nếu rỗng hoặc sai định dạng."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return int(text)
    except (ValueError, TypeError):
        return None


def format_agent_label(agent_name: str, config_info: dict[str, str]) -> str:
    """Tạo nhãn định danh ngắn gọn kèm tham số cấu hình của tác nhân."""
    if agent_name in ("minimax", "alpha_beta"):
        d = (config_info.get("depth") or "").strip()
        mc = (config_info.get("max_candidates") or "").strip()
        parts = []
        if d != "":
            parts.append(f"d={d}")
        if mc != "":
            parts.append(f"cand={mc}")
        return f"{agent_name}({', '.join(parts)})" if parts else agent_name

    if agent_name == "mcts":
        it = (config_info.get("iterations") or "").strip()
        c = (config_info.get("exploration_c") or "").strip()
        parts = []
        if it != "":
            parts.append(f"iter={it}")
        if c != "":
            parts.append(f"c={c}")
        return f"mcts({', '.join(parts)})" if parts else "mcts"

    return agent_name


def canonical_order_key(label: str) -> tuple[int, str]:
    """Đưa tác nhân tìm kiếm/MCTS lên trước random để bảng đối sánh dễ đọc."""
    priority = 1 if label == "random" else 0
    return (priority, label)


def load_and_validate(
    input_dirs: list[Path],
) -> tuple[list[dict], list[dict], list[str]]:
    """Đọc, gộp và kiểm tra tính toàn vẹn dữ liệu từ một hoặc nhiều thư mục kết quả."""
    games_by_id: dict[str, dict] = {}
    moves_by_game: dict[str, list[dict]] = defaultdict(list)
    seen_move_keys: set[tuple[str, int]] = set()
    corrupted_games: set[str] = set()
    warnings: list[str] = []
    duplicate_games = 0

    for folder in input_dirs:
        games_path = folder / "games.csv"
        moves_path = folder / "moves.csv"
        if not games_path.exists() or not moves_path.exists():
            warnings.append(f"[Bỏ qua] Thiếu games.csv hoặc moves.csv trong: {folder}")
            continue

        # 1. Đọc và kiểm tra schema games.csv
        folder_games_valid = True
        with games_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            missing_cols = REQUIRED_GAMES_COLUMNS - fieldnames
            if missing_cols:
                warnings.append(
                    f"[Lỗi schema] {games_path} thiếu cột bắt buộc: {', '.join(sorted(missing_cols))}."
                )
                folder_games_valid = False
            else:
                for line_no, row in enumerate(reader, start=2):
                    gid = (row.get("game_id") or "").strip()
                    x_agent = (row.get("x_agent") or "").strip()
                    o_agent = (row.get("o_agent") or "").strip()
                    result = (row.get("result") or "").strip()
                    num_moves_raw = (row.get("num_moves") or "").strip()

                    if not gid or not x_agent or not o_agent:
                        warnings.append(
                            f"[Lỗi dữ liệu] {games_path} dòng {line_no}: thiếu game_id hoặc tên tác nhân."
                        )
                        continue

                    try:
                        num_moves = int(num_moves_raw)
                        if num_moves <= 0:
                            raise ValueError("num_moves phải lớn hơn 0")
                    except (ValueError, TypeError):
                        warnings.append(
                            f"[Lỗi dữ liệu] {games_path} dòng {line_no} (ván {gid}): num_moves='{num_moves_raw}' không hợp lệ."
                        )
                        continue

                    if result not in ("x_win", "o_win", "draw"):
                        warnings.append(
                            f"[Lỗi kết quả] {games_path} dòng {line_no} (ván {gid}): result='{result}' không hợp lệ."
                        )
                        continue

                    if gid in games_by_id:
                        duplicate_games += 1
                        continue

                    row_clean = dict(row)
                    row_clean["game_id"] = gid
                    row_clean["x_agent"] = x_agent
                    row_clean["o_agent"] = o_agent
                    row_clean["result"] = result
                    row_clean["_num_moves_int"] = num_moves
                    row_clean["_source_dir"] = str(folder)
                    games_by_id[gid] = row_clean

        if not folder_games_valid:
            continue

        # 2. Đọc và kiểm tra schema moves.csv
        with moves_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            missing_cols = REQUIRED_MOVES_COLUMNS - fieldnames
            if missing_cols:
                warnings.append(
                    f"[Lỗi schema] {moves_path} thiếu cột bắt buộc: {', '.join(sorted(missing_cols))}."
                )
                continue

            for line_no, row in enumerate(reader, start=2):
                gid = (row.get("game_id") or "").strip()
                if not gid:
                    warnings.append(
                        f"[Lỗi dữ liệu] {moves_path} dòng {line_no}: thiếu game_id."
                    )
                    continue

                if gid not in games_by_id:
                    continue

                turn_raw = (row.get("turn_number") or "").strip()
                elapsed_raw = (row.get("elapsed_ms") or "").strip()
                player = (row.get("player") or "").strip()

                try:
                    turn_num = int(turn_raw)
                    elapsed_val = float(elapsed_raw)
                    if (
                        turn_num <= 0
                        or elapsed_val < 0
                        or math.isnan(elapsed_val)
                        or math.isinf(elapsed_val)
                    ):
                        raise ValueError("Giá trị nước đi nằm ngoài miền hợp lệ")
                except (ValueError, TypeError):
                    warnings.append(
                        f"[Lỗi dữ liệu] {moves_path} dòng {line_no} (ván {gid}): turn_number/elapsed_ms không hợp lệ."
                    )
                    corrupted_games.add(gid)
                    continue

                if player not in ("X", "O"):
                    warnings.append(
                        f"[Lỗi dữ liệu] {moves_path} dòng {line_no} (ván {gid}): player='{player}' không hợp lệ."
                    )
                    corrupted_games.add(gid)
                    continue

                key = (gid, turn_num)
                if key in seen_move_keys:
                    continue
                seen_move_keys.add(key)

                row_clean = dict(row)
                row_clean["game_id"] = gid
                row_clean["player"] = player
                row_clean["_turn_int"] = turn_num
                row_clean["_elapsed_float"] = elapsed_val
                row_clean["_source_dir"] = str(folder)
                moves_by_game[gid].append(row_clean)

    if duplicate_games > 0:
        warnings.append(f"[Cảnh báo] Đã loại bỏ {duplicate_games} bản ghi trùng game_id.")

    valid_games: list[dict] = []
    valid_moves: list[dict] = []

    for gid, g in games_by_id.items():
        if gid in corrupted_games:
            warnings.append(f"[Bỏ qua ván] Ván {gid} bị loại do có dòng dữ liệu lỗi trong moves.csv.")
            continue

        g_moves = sorted(moves_by_game.get(gid, []), key=lambda x: x["_turn_int"])
        expected_moves = g["_num_moves_int"]
        if len(g_moves) != expected_moves:
            warnings.append(
                f"[Lỗi log] Ván {gid}: games.csv ghi {expected_moves} nước nhưng moves.csv có {len(g_moves)} nước."
            )
            continue

        valid_games.append(g)
        valid_moves.extend(g_moves)

    return valid_games, valid_moves, warnings


def analyze_data(
    games: list[dict], moves: list[dict]
) -> tuple[list[dict], list[dict], dict]:
    """Tính toán bảng thống kê theo cặp đấu (đã chuẩn hóa hoán đổi X/O) và theo từng cấu hình."""
    moves_by_game: dict[str, list[dict]] = defaultdict(list)
    for m in moves:
        moves_by_game[m["game_id"]].append(m)

    matchup_buckets: dict[tuple[str, str], dict] = defaultdict(
        lambda: {
            "games": 0,
            "a_wins": 0,
            "b_wins": 0,
            "draws": 0,
            "a_as_x_games": 0,
            "a_as_x_wins": 0,
            "a_as_o_games": 0,
            "a_as_o_wins": 0,
            "total_moves": 0,
            "a_times_ms": [],
            "b_times_ms": [],
            "a_nodes": [],
            "b_nodes": [],
            "a_iters": [],
            "b_iters": [],
        }
    )

    agent_buckets: dict[str, dict] = defaultdict(
        lambda: {
            "agent_name": "",
            "iterations": "",
            "exploration_c": "",
            "depth": "",
            "games_total": 0,
            "wins_total": 0,
            "losses_total": 0,
            "draws_total": 0,
            "games_x": 0,
            "wins_x": 0,
            "games_o": 0,
            "wins_o": 0,
            "times_ms": [],
            "nodes": [],
            "iters_run": [],
        }
    )

    for g in games:
        gid = g["game_id"]
        g_moves = moves_by_game[gid]

        x_cfg: dict[str, str] = {}
        o_cfg: dict[str, str] = {}
        for m in g_moves:
            if m["player"] == "X" and not x_cfg:
                x_cfg = m
            elif m["player"] == "O" and not o_cfg:
                o_cfg = m
            if x_cfg and o_cfg:
                break

        x_label = format_agent_label(g["x_agent"], x_cfg)
        o_label = format_agent_label(g["o_agent"], o_cfg)
        res = g["result"]
        num_moves = g.get("_num_moves_int") or int(g["num_moves"])

        # 1. Cập nhật thống kê độc lập từng cấu hình
        for side, label, cfg_row in (("X", x_label, x_cfg), ("O", o_label, o_cfg)):
            ab = agent_buckets[label]
            ab["agent_name"] = cfg_row.get(
                "agent_name", g["x_agent"] if side == "X" else g["o_agent"]
            )
            ab["iterations"] = (cfg_row.get("iterations") or "").strip()
            ab["exploration_c"] = (cfg_row.get("exploration_c") or "").strip()
            ab["depth"] = (cfg_row.get("depth") or "").strip()
            ab["games_total"] += 1

            is_win = (side == "X" and res == "x_win") or (side == "O" and res == "o_win")
            is_loss = (side == "X" and res == "o_win") or (side == "O" and res == "x_win")

            if is_win:
                ab["wins_total"] += 1
            elif is_loss:
                ab["losses_total"] += 1
            else:
                ab["draws_total"] += 1

            if side == "X":
                ab["games_x"] += 1
                if is_win:
                    ab["wins_x"] += 1
            else:
                ab["games_o"] += 1
                if is_win:
                    ab["wins_o"] += 1

        for m in g_moves:
            lbl = x_label if m["player"] == "X" else o_label
            ab = agent_buckets[lbl]
            t_ms = m.get("_elapsed_float")
            if t_ms is None:
                t_ms = float(m["elapsed_ms"])
            ab["times_ms"].append(t_ms)

            nodes_val = _safe_int(m.get("nodes_visited"))
            if nodes_val is not None:
                ab["nodes"].append(nodes_val)

            iters_val = _safe_int(m.get("iterations_run"))
            if iters_val is not None:
                ab["iters_run"].append(iters_val)

        # 2. Cập nhật thống kê đối kháng chuẩn hóa (A vs B)
        if canonical_order_key(x_label) <= canonical_order_key(o_label):
            label_a, label_b = x_label, o_label
            a_played_x = True
        else:
            label_a, label_b = o_label, x_label
            a_played_x = False

        mb = matchup_buckets[(label_a, label_b)]
        mb["games"] += 1
        mb["total_moves"] += num_moves

        if a_played_x:
            mb["a_as_x_games"] += 1
            if res == "x_win":
                mb["a_wins"] += 1
                mb["a_as_x_wins"] += 1
            elif res == "o_win":
                mb["b_wins"] += 1
            else:
                mb["draws"] += 1
        else:
            mb["a_as_o_games"] += 1
            if res == "o_win":
                mb["a_wins"] += 1
                mb["a_as_o_wins"] += 1
            elif res == "x_win":
                mb["b_wins"] += 1
            else:
                mb["draws"] += 1

        for m in g_moves:
            m_is_a = (m["player"] == "X" and a_played_x) or (
                m["player"] == "O" and not a_played_x
            )
            t_ms = m.get("_elapsed_float")
            if t_ms is None:
                t_ms = float(m["elapsed_ms"])
            nodes_val = _safe_int(m.get("nodes_visited"))
            iters_val = _safe_int(m.get("iterations_run"))

            if m_is_a:
                mb["a_times_ms"].append(t_ms)
                if nodes_val is not None:
                    mb["a_nodes"].append(nodes_val)
                if iters_val is not None:
                    mb["a_iters"].append(iters_val)
            else:
                mb["b_times_ms"].append(t_ms)
                if nodes_val is not None:
                    mb["b_nodes"].append(nodes_val)
                if iters_val is not None:
                    mb["b_iters"].append(iters_val)

    matchup_rows: list[dict] = []
    for (label_a, label_b), mb in sorted(matchup_buckets.items()):
        n = mb["games"]
        a_x_g = mb["a_as_x_games"]
        a_o_g = mb["a_as_o_games"]
        matchup_rows.append(
            {
                "agent_a": label_a,
                "agent_b": label_b,
                "games": n,
                "a_wins": mb["a_wins"],
                "b_wins": mb["b_wins"],
                "draws": mb["draws"],
                "a_win_pct": round(mb["a_wins"] / n * 100, 2) if n else 0.0,
                "b_win_pct": round(mb["b_wins"] / n * 100, 2) if n else 0.0,
                "draw_pct": round(mb["draws"] / n * 100, 2) if n else 0.0,
                "a_win_as_x_pct": round(mb["a_as_x_wins"] / a_x_g * 100, 2) if a_x_g else 0.0,
                "a_win_as_o_pct": round(mb["a_as_o_wins"] / a_o_g * 100, 2) if a_o_g else 0.0,
                "avg_moves": round(mb["total_moves"] / n, 2) if n else 0.0,
                "a_avg_ms": round(statistics.mean(mb["a_times_ms"]), 3) if mb["a_times_ms"] else 0.0,
                "b_avg_ms": round(statistics.mean(mb["b_times_ms"]), 3) if mb["b_times_ms"] else 0.0,
                "a_avg_nodes": round(statistics.mean(mb["a_nodes"]), 1) if mb["a_nodes"] else "",
                "b_avg_nodes": round(statistics.mean(mb["b_nodes"]), 1) if mb["b_nodes"] else "",
                "a_avg_iters": round(statistics.mean(mb["a_iters"]), 1) if mb["a_iters"] else "",
            }
        )

    agent_rows: list[dict] = []
    for label, ab in sorted(agent_buckets.items()):
        gt = ab["games_total"]
        gx = ab["games_x"]
        go = ab["games_o"]
        agent_rows.append(
            {
                "agent_label": label,
                "agent_name": ab["agent_name"],
                "depth": ab["depth"],
                "iterations": ab["iterations"],
                "exploration_c": ab["exploration_c"],
                "games_total": gt,
                "wins_total": ab["wins_total"],
                "losses_total": ab["losses_total"],
                "draws_total": ab["draws_total"],
                "win_rate_pct": round(ab["wins_total"] / gt * 100, 2) if gt else 0.0,
                "win_as_x_pct": round(ab["wins_x"] / gx * 100, 2) if gx else 0.0,
                "win_as_o_pct": round(ab["wins_o"] / go * 100, 2) if go else 0.0,
                "avg_move_ms": round(statistics.mean(ab["times_ms"]), 3) if ab["times_ms"] else 0.0,
                "std_move_ms": round(statistics.pstdev(ab["times_ms"]), 3) if len(ab["times_ms"]) > 1 else 0.0,
                "avg_nodes": round(statistics.mean(ab["nodes"]), 1) if ab["nodes"] else "",
                "avg_iters_run": round(statistics.mean(ab["iters_run"]), 1) if ab["iters_run"] else "",
            }
        )

    meta = {
        "total_games": len(games),
        "total_moves": len(moves),
        "total_matchups": len(matchup_rows),
        "total_configs": len(agent_rows),
    }
    return matchup_rows, agent_rows, meta


def generate_charts(
    matchup_rows: list[dict], agent_rows: list[dict], output_dir: Path
) -> list[Path]:
    """Vẽ và lưu các biểu đồ phân tích ra thư mục đích (bỏ qua nếu chưa cài matplotlib)."""
    if plt is None:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    created_charts: list[Path] = []
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 1. Biểu đồ tỷ lệ Thắng - Hòa - Thua theo từng cặp đấu
    if matchup_rows:
        fig, ax = plt.subplots(figsize=(10, max(3.8, len(matchup_rows) * 0.9 + 1.5)))
        labels = [f"{r['agent_a']}\nvs {r['agent_b']} (n={r['games']})" for r in matchup_rows]
        y_pos = list(range(len(labels)))
        a_pcts = [r["a_win_pct"] for r in matchup_rows]
        d_pcts = [r["draw_pct"] for r in matchup_rows]
        b_pcts = [r["b_win_pct"] for r in matchup_rows]

        ax.barh(y_pos, a_pcts, color="#2E86AB", label="Tác nhân A thắng (%)")
        ax.barh(y_pos, d_pcts, left=a_pcts, color="#A9A9A9", label="Hòa (%)")
        left_b = [a + d for a, d in zip(a_pcts, d_pcts)]
        ax.barh(y_pos, b_pcts, left=left_b, color="#E05A47", label="Tác nhân B thắng (%)")

        for i, (a_p, d_p, b_p) in enumerate(zip(a_pcts, d_pcts, b_pcts)):
            if a_p >= 8:
                ax.text(a_p / 2, i, f"{a_p:.0f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
            if d_p >= 8:
                ax.text(a_p + d_p / 2, i, f"{d_p:.0f}%", va="center", ha="center", color="black", fontsize=9)
            if b_p >= 8:
                ax.text(a_p + d_p + b_p / 2, i, f"{b_p:.0f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Tỷ lệ kết quả (%)")
        ax.set_title("Tỷ lệ Thắng – Hòa – Thua theo cặp đấu (đã hoán đổi X/O)", fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()

        chart1 = output_dir / "chart1_matchup_winrates.png"
        fig.savefig(chart1, dpi=300, bbox_inches="tight")
        plt.close(fig)
        created_charts.append(chart1)

    # 2. Biểu đồ thời gian suy luận trung bình mỗi nước (ms) giữa các cấu hình
    if agent_rows:
        fig, ax = plt.subplots(figsize=(9.5, max(3.6, len(agent_rows) * 0.7 + 1.4)))
        sorted_agents = sorted(agent_rows, key=lambda x: x["avg_move_ms"])
        labels = [r["agent_label"] for r in sorted_agents]
        times = [r["avg_move_ms"] for r in sorted_agents]
        y_pos = list(range(len(labels)))

        bars = ax.barh(y_pos, times, color="#3B7A57")
        max_t = max(times) if times else 1.0
        for bar, t_val in zip(bars, times):
            ax.text(
                t_val + max_t * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{t_val:.2f} ms",
                va="center",
                fontsize=9,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlim(0, max_t * 1.18 if max_t > 0 else 1.0)
        ax.set_xlabel("Thời gian suy luận trung bình / nước (ms)")
        ax.set_title("So sánh chi phí thời gian tính toán theo từng cấu hình tác nhân", fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()

        chart2 = output_dir / "chart2_move_latency.png"
        fig.savefig(chart2, dpi=300, bbox_inches="tight")
        plt.close(fig)
        created_charts.append(chart2)

    # 3. Biểu đồ khảo sát hệ số khám phá c của MCTS (tự động vẽ nếu có >= 2 mức c)
    mcts_c_rows = [
        r
        for r in matchup_rows
        if r["agent_a"].startswith("mcts(") and r["agent_b"] == "random"
    ]
    c_points: list[tuple[float, float, float, float]] = []
    for r in mcts_c_rows:
        inside = r["agent_a"][5:-1]
        kv = dict(item.strip().split("=") for item in inside.split(",") if "=" in item)
        if "c" in kv and kv.get("iter") in ("300", None):
            c_points.append(
                (float(kv["c"]), r["a_win_pct"], r["a_win_as_x_pct"], r["a_win_as_o_pct"])
            )
    if len(c_points) >= 2:
        c_points.sort(key=lambda x: x[0])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        cs = [p[0] for p in c_points]
        ax.plot(cs, [p[1] for p in c_points], marker="o", linewidth=2.2, color="#1F4E78", label="Tổng tỷ lệ thắng (%)")
        ax.plot(cs, [p[2] for p in c_points], marker="s", linestyle="--", color="#2E86AB", label="Khi cầm X đi trước (%)")
        ax.plot(cs, [p[3] for p in c_points], marker="^", linestyle="--", color="#E05A47", label="Khi cầm O đi sau (%)")
        ax.set_xticks(cs)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Hệ số khám phá UCT (exploration_c)")
        ax.set_ylabel("Tỷ lệ thắng trước Random (%)")
        ax.set_title("Ảnh hưởng của hệ số khám phá c đến hiệu năng MCTS", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()

        chart3 = output_dir / "chart3_mcts_exploration_c.png"
        fig.savefig(chart3, dpi=300, bbox_inches="tight")
        plt.close(fig)
        created_charts.append(chart3)

    # 4. Biểu đồ khảo sát ngân sách vòng lặp iterations của MCTS (tự động vẽ nếu có >= 2 mức iter)
    iter_points: list[tuple[int, float, float]] = []
    for r in mcts_c_rows:
        inside = r["agent_a"][5:-1]
        kv = dict(item.strip().split("=") for item in inside.split(",") if "=" in item)
        if "iter" in kv and kv.get("c") in ("1.4", None):
            iter_points.append((int(kv["iter"]), r["a_win_pct"], r["a_avg_ms"]))
    if len(iter_points) >= 2:
        iter_points.sort(key=lambda x: x[0])
        fig, ax1 = plt.subplots(figsize=(8.2, 4.5))
        iters = [p[0] for p in iter_points]
        win_rates = [p[1] for p in iter_points]
        latencies = [p[2] for p in iter_points]

        color1 = "#1F4E78"
        ax1.set_xlabel("Ngân sách mô phỏng mỗi nước đi (iterations)")
        ax1.set_ylabel("Tỷ lệ thắng trước Random (%)", color=color1)
        l1 = ax1.plot(iters, win_rates, marker="o", linewidth=2.2, color=color1, label="Tỷ lệ thắng (%)")
        ax1.tick_params(axis="y", labelcolor=color1)
        ax1.set_xticks(iters)
        ax1.set_ylim(0, 105)
        ax1.grid(True, linestyle="--", alpha=0.4)

        ax2 = ax1.twinx()
        color2 = "#C55A11"
        ax2.set_ylabel("Thời gian trung bình / nước (ms)", color=color2)
        l2 = ax2.plot(iters, latencies, marker="s", linestyle="--", linewidth=2.0, color=color2, label="Thời gian / nước (ms)")
        ax2.tick_params(axis="y", labelcolor=color2)

        lines = l1 + l2
        labels = [line.get_label() for line in lines]
        ax1.legend(lines, labels, loc="lower right", frameon=False)
        ax1.set_title("Đánh đổi giữa tỷ lệ thắng và thời gian suy luận theo iterations (MCTS)", fontweight="bold")
        fig.tight_layout()

        chart4 = output_dir / "chart4_mcts_iterations.png"
        fig.savefig(chart4, dpi=300, bbox_inches="tight")
        plt.close(fig)
        created_charts.append(chart4)

    return created_charts


def export_outputs(
    matchup_rows: list[dict],
    agent_rows: list[dict],
    meta: dict,
    warnings: list[str],
    charts: list[Path],
    output_dir: Path,
) -> None:
    """Xuất bảng CSV tổng hợp và báo cáo Markdown tóm tắt cho Chương 4."""
    output_dir.mkdir(parents=True, exist_ok=True)

    matchup_csv = output_dir / "analysis_matchups.csv"
    if matchup_rows:
        with matchup_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(matchup_rows[0].keys()))
            writer.writeheader()
            writer.writerows(matchup_rows)

    agent_csv = output_dir / "analysis_agents.csv"
    if agent_rows:
        with agent_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(agent_rows[0].keys()))
            writer.writeheader()
            writer.writerows(agent_rows)

    report_md = output_dir / "analysis_report.md"
    with report_md.open("w", encoding="utf-8") as f:
        f.write("# Báo cáo tổng hợp số liệu thực nghiệm Caro AI 9×9\n\n")
        f.write(
            f"- **Tổng số ván hợp lệ:** {meta['total_games']} ván ({meta['total_moves']} nước đi)\n"
        )
        f.write(f"- **Số cặp đấu phân biệt:** {meta['total_matchups']}\n")
        f.write(f"- **Số cấu hình tác nhân:** {meta['total_configs']}\n\n")

        if warnings:
            f.write("## Cảnh báo kiểm tra tính toàn vẹn dữ liệu\n\n")
            for w in warnings:
                f.write(f"- {w}\n")
            f.write("\n")

        f.write("## 1. Bảng kết quả đối kháng theo cặp đấu (đã hoán đổi X/O)\n\n")
        f.write(
            "| Tác nhân A | Tác nhân B | Số ván | A-B-Hòa | A thắng (%) | A thắng khi cầm X (%) | A thắng khi cầm O (%) | Số nước TB | Thời gian A (ms) | Thời gian B (ms) |\n"
        )
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in matchup_rows:
            rec = f"{r['a_wins']}-{r['b_wins']}-{r['draws']}"
            f.write(
                f"| `{r['agent_a']}` | `{r['agent_b']}` | {r['games']} | {rec} | "
                f"{r['a_win_pct']:.1f}% | {r['a_win_as_x_pct']:.1f}% | {r['a_win_as_o_pct']:.1f}% | "
                f"{r['avg_moves']:.1f} | {r['a_avg_ms']:.2f} | {r['b_avg_ms']:.2f} |\n"
            )

        f.write("\n## 2. Bảng hiệu năng tổng hợp theo từng cấu hình tác nhân\n\n")
        f.write(
            "| Cấu hình tác nhân | Tổng ván | Thắng-Thua-Hòa | Tỷ lệ thắng (%) | Thắng khi X (%) | Thắng khi O (%) | Thời gian TB/nước (ms) | Nút duyệt TB | Vòng lặp TB |\n"
        )
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in agent_rows:
            rec = f"{r['wins_total']}-{r['losses_total']}-{r['draws_total']}"
            nodes_str = str(r["avg_nodes"]) if r["avg_nodes"] != "" else "-"
            iters_str = str(r["avg_iters_run"]) if r["avg_iters_run"] != "" else "-"
            f.write(
                f"| `{r['agent_label']}` | {r['games_total']} | {rec} | "
                f"{r['win_rate_pct']:.1f}% | {r['win_as_x_pct']:.1f}% | {r['win_as_o_pct']:.1f}% | "
                f"{r['avg_move_ms']:.2f} | {nodes_str} | {iters_str} |\n"
            )

        if charts:
            f.write("\n## 3. Danh sách biểu đồ đã xuất\n\n")
            for c in charts:
                f.write(f"- `{c.name}`\n")


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser(
        description="Phân tích CSV kết quả thực nghiệm Caro AI và xuất biểu đồ báo cáo"
    )
    parser.add_argument(
        "--input-dirs",
        nargs="+",
        default=["results/week2_pilot"],
        help="Một hoặc nhiều thư mục chứa games.csv và moves.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/analysis_pilot",
        help="Thư mục lưu bảng CSV tổng hợp, báo cáo Markdown và biểu đồ PNG",
    )
    args = parser.parse_args()

    input_paths = [Path(p) for p in args.input_dirs]
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    games, moves, warnings = load_and_validate(input_paths)
    if warnings:
        print("=== CẢNH BÁO DỮ LIỆU ===")
        for w in warnings:
            print(" -", w)

    if not games:
        print("Không tìm thấy dữ liệu ván đấu hợp lệ để phân tích.")
        return

    matchup_rows, agent_rows, meta = analyze_data(games, moves)
    charts = generate_charts(matchup_rows, agent_rows, output_path)
    export_outputs(matchup_rows, agent_rows, meta, warnings, charts, output_path)

    print(
        f"Đã phân tích {meta['total_games']} ván ({meta['total_moves']} nước) từ {len(input_paths)} thư mục."
    )
    print(f"Đã xuất báo cáo & CSV vào: {output_path}")
    if plt is None:
        print("[Cảnh báo] Chưa cài matplotlib nên bỏ qua bước xuất biểu đồ PNG.")
    else:
        for c in charts:
            print(f" - Biểu đồ: {c}")


if __name__ == "__main__":
    main()