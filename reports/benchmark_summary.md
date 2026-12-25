# Kết quả Thực nghiệm Toàn diện: ResNet-SE CNN (391 Fonts + Màu + MNIST) vs KNN

- **Thiết bị:** `CUDA (NVIDIA GeForce GTX 1650)`
- **Tập dữ liệu:** 161.000 mẫu (`32×32`, 11 lớp `0–9` + nhiễu), 391 font hệ thống + mô phỏng màu CIE-Lab ΔE + 60.000 MNIST

## 1. Đánh giá Tập Validation Chữ số (11 lớp: 0–9 + Noise)

| Mô hình | Validation Accuracy | Macro F1-Score | Thời gian 81 ô |
| :--- | :---: | :---: | :---: |
| **ResNet-SE CNN (PyTorch CUDA)** | **99.63%** | 99.64% | 24.4 ms |
| **KNN (580-dim HOG + Pixels)** | **96.62%** | 96.70% | 44.2 ms |

## 2. Đánh giá End-to-End 60 Ảnh (6 Kịch bản gồm Chữ số Có màu)

| Kịch bản | CNN Cell Acc | CNN Solve Rate | CNN Latency | KNN Cell Acc | KNN Solve Rate | KNN Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `light_screenshot` | 100.00% | **100%** | 361.6 ms | 100.00% | **100%** | 380.7 ms |
| `dark_screenshot` | 100.00% | **100%** | 347.6 ms | 100.00% | **100%** | 364.3 ms |
| `colored_rainbow` | 100.00% | **100%** | 413.5 ms | 100.00% | **100%** | 430.4 ms |
| `perspective_tilt` | 100.00% | **100%** | 396.0 ms | 100.00% | **100%** | 420.0 ms |
| `shadow_lowlight` | 100.00% | **100%** | 489.3 ms | 100.00% | **100%** | 494.4 ms |
| `blur_noise` | 100.00% | **100%** | 423.8 ms | 100.00% | **100%** | 440.8 ms |
| **TỔNG HỢP (60 ảnh)** | **100.00%** | **100.0%** | **405.3 ms** | **100.00%** | **100.0%** | **421.8 ms** |

## 3. Tự động Nhận diện Đa Kích thước N×N (Auto-Detect)

| Kích thước thật | Tự động nhận diện | Trạng thái giải | Độ chính xác từng ô | Thời gian |
| :--- | :---: | :---: | :---: | :---: |
| **3x3** | `3×3` | `solved` | 100.00% | 588.0 ms |
| **4x4** | `4×4` | `solved` | 100.00% | 154.8 ms |
| **6x6** | `6×6` | `solved` | 100.00% | 370.7 ms |
| **12x12** | `12×12` | `solved` | 100.00% | 625.8 ms |
| **16x16** | `16×16` | `solved` | 100.00% | 1320.2 ms |
| **25x25** | `25×25` | `solved` | 100.00% | 1456.1 ms |