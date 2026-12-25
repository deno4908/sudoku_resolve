# Benchmark Đối Đầu: Sudoku OCR v3 vs v2

| Hạng mục đánh giá | v2 (32×32 ResNet-SE, 391 fonts) | v3 (48×48 Ensemble, 660 fonts) | Chênh lệch (v3 vs v2) |
| :--- | :---: | :---: | :---: |
| **Tập Val v3 Đa Font (6.600 mẫu) — CNN Acc** | 99.58% (28 lỗi) | **99.89% (7 lỗi)** | **+0.32%** (giảm **75.0%** số lỗi!) |
| **Lỗi nhầm `1 ↔ 7` trên Val v3** | 12 lỗi | **3 lỗi** | Giảm mạnh nhầm lẫn `1/7` |
| **Tập Val v3 Đa Font — KNN Acc** | 97.67% | **98.21%** | **+0.55%** |
| **Ảnh Sudoku.com thực tế — Ô `(5,4)` trước TTA** | 56.27% | **99.92%** | **+43.65%** |
| **Ảnh Sudoku.com thực tế — Ô `(5,4)` sau TTA** | 79.64% | **99.92%** | **+20.28%** |
| **Ảnh Sudoku.com thực tế — Mean Conf (38 ô)** | 96.48% | **99.96%** | **+3.48%** |
| **Stress Test 24 bảng Font Nét Mảnh — Solve Rate** | 91.7% (22/24) | **100.0% (24/24)** | **+8.3%** |
| **Stress Test Font Nét Mảnh — Conf trung bình số `1`** | 91.17% (min 49.5%) | **99.14% (min 93.6%)** | **+7.97%** |
| **Siêu bảng `100×100` (10.000 ô) — Cell Acc** | 99.33% (67 lỗi) | **99.33% (67 lỗi)** | **+0.00%** (giảm **0.0%** lỗi) |