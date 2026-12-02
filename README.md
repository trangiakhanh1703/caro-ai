# Caro AI 9×9

Dự án bài tập lớn Trí tuệ nhân tạo mô phỏng trò chơi Caro trên bàn cờ 9×9. Người chơi cần tạo được ít nhất 5 quân liên tiếp theo hàng ngang, hàng dọc hoặc đường chéo để chiến thắng.

Dự án cung cấp giao diện đồ họa Tkinter, giao diện dòng lệnh, các tác nhân AI và công cụ chạy thực nghiệm để so sánh MiniMax với Alpha-Beta.

## Tính năng

- Chơi người với máy hoặc máy với máy.
- Giao diện đồ họa bằng Tkinter và giao diện dòng lệnh.
- Bốn tác nhân đã được cài đặt: `random`, `minimax`, `alpha_beta`, `mcts`.
- Cấu hình độ sâu tìm kiếm và số nước đi ứng viên.
- Chạy nhiều cặp trận, hoán đổi bên X/O và xuất kết quả CSV.
- So sánh số nút duyệt và thời gian chạy của MiniMax với Alpha-Beta.
- Nạp trạng thái bàn cờ ban đầu từ file JSON.
- Bộ kiểm thử dùng `unittest`.

## Yêu cầu

- Python 3.11 trở lên (khuyến nghị).
- Tkinter nếu sử dụng giao diện đồ họa. Tkinter thường được cài sẵn cùng Python trên Windows.
- Lõi trò chơi (`game.py`, `main.py`), các tác nhân AI và bộ chạy thực nghiệm (`experiment.py`) chỉ dùng thư viện chuẩn của Python 3.11.
- Riêng công cụ tổng hợp số liệu và xuất biểu đồ (`analyze.py`) sử dụng thêm `matplotlib>=3.9.0`. Cài đặt đầy đủ bằng lệnh:

```bash
pip install -r requirements.txt
```


## Cài đặt và chạy nhanh

Clone hoặc tải repo, sau đó chuyển vào thư mục chứa mã nguồn:

```powershell
cd caro-ai
```

Mở giao diện đồ họa:

```powershell
python gui.py
```

Trên Windows cũng có thể mở trực tiếp `Caro_AI.pyw` để chạy mà không hiện cửa sổ console:

```powershell
pythonw Caro_AI.pyw
```

## Sử dụng giao diện dòng lệnh

Mặc định, người chơi cầm X và Random AI cầm O:

```powershell
python main.py
```

Một số ví dụ:

```powershell
# Người đấu với Alpha-Beta
python main.py --x human --o alpha_beta --depth 2 --max-candidates 12

# MiniMax đấu với Alpha-Beta
python main.py --x minimax --o alpha_beta --depth 3 --max-candidates 10 --seed 42

# Truyền cấu hình riêng cho từng bên bằng JSON
python main.py --x minimax --o random --x-config '{"depth": 2, "max_candidates": 12}'

# MCTS đấu với Random (300 lượt mô phỏng, hệ số khám phá 1.4)
python main.py --x mcts --o random --iterations 300 --exploration-c 1.4 --seed 42
```

Trong chế độ dòng lệnh, nhập nước đi theo dạng `hàng cột`, đánh số từ 1 đến 9. Ví dụ, `5 5` là ô chính giữa bàn cờ.

Các lựa chọn người chơi hiện dùng được:

| Tên | Mô tả | Cấu hình |
|---|---|---|
| `human` | Người chơi | Không có |
| `random` | Chọn ngẫu nhiên một nước hợp lệ | Không có |
| `minimax` | Tìm kiếm MiniMax | `depth`, `max_candidates` |
| `alpha_beta` | MiniMax có cắt tỉa Alpha-Beta | `depth`, `max_candidates` |
| `mcts` | Monte Carlo Tree Search với UCT | `iterations` (mặc định `300`), `exploration_c` (mặc định `1.4`) |

MCTS có thể chạy đối kháng với Random hoặc Alpha-Beta. Ví dụ chạy một cặp trận MCTS đấu Random và xuất CSV riêng:

```powershell
python experiment.py --mode single --agent-a mcts --a-config '{"iterations": 300, "exploration_c": 1.4}' --agent-b random --b-config '{}' --pairs 1 --output-dir results/mcts_vs_random
```

Xem toàn bộ tùy chọn:

```powershell
python main.py --help
```

## Nạp trạng thái từ JSON

Dùng tùy chọn `--state` với file có cấu trúc:

```json
{
  "board": [
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, -1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0]
  ],
  "current_player": 1
}
```

Trong đó `0` là ô trống, `1` là X và `-1` là O:

```powershell
python main.py --state trang_thai.json --x human --o alpha_beta
```

## Thực nghiệm và kết quả CSV

Chạy mẫu 10 cặp trận Random đấu Random (20 ván):

```powershell
python experiment.py
```

Kết quả được ghi vào:

- `results/games.csv`: thông tin tổng hợp của từng ván.
- `results/moves.csv`: thời gian, cấu hình và thống kê của từng nước đi.

Để tạo một thí nghiệm khác, có thể import `run_paired_series` và `export_csv` từ `experiment.py`.

So sánh MiniMax và Alpha-Beta trên cùng các trạng thái:

```powershell
python compare_search.py
python compare_search.py --states 30 --depths 2 3 --max-candidates 12 --csv results/search_compare.csv
```

## Chạy kiểm thử

Từ thư mục `caro-ai`:

```powershell
python -m unittest discover -v
```

Kiểm thử riêng phần MiniMax/Alpha-Beta phiên bản độc lập:

```powershell
python -m unittest discover -s caro_minimax -v
```

## Cấu trúc thư mục

```text
.
├── README.md
├── AI.md                         # Quy ước và hợp đồng chung của nhóm
├── caro-ai/
│   ├── game.py                   # Trạng thái và luật Caro
│   ├── main.py                   # Giao diện dòng lệnh
│   ├── gui.py                    # Giao diện Tkinter
│   ├── Caro_AI.pyw               # Điểm chạy GUI trên Windows
│   ├── random_agent.py           # Random AI
│   ├── minimax_agent.py          # MiniMax AI
│   ├── alpha_beta_agent.py       # Alpha-Beta AI
│   ├── mcts_agent.py             # MCTS/UCT AI
│   ├── run_game.py               # Điều phối một ván tự động
│   ├── experiment.py             # Chạy chuỗi trận và xuất CSV
│   ├── compare_search.py         # So sánh hai thuật toán tìm kiếm
│   ├── caro_minimax/             # Phiên bản MiniMax/Alpha-Beta độc lập
│   ├── results/                  # Dữ liệu thực nghiệm
│   └── test_*.py                 # Bộ kiểm thử
└── *.docx                        # Đề bài và tài liệu phân công
```

## Quy ước luật chơi

- Bàn cờ có kích thước 9×9.
- X luôn đi trước.
- Một bên thắng khi có ít nhất 5 quân liên tiếp theo hàng, cột hoặc đường chéo.
- Không áp dụng luật chặn hai đầu.
- Ván hòa khi bàn cờ đầy và không có bên thắng.

