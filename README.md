# Sudoku Solver — Đồ án Nhập môn Xử lý Ảnh (NMXLA)

Hệ thống giải **Sudoku tự động từ ảnh** xây dựng bằng **Core Python + OpenCV + PyTorch CNN / HOG-KNN + FastAPI**, tích hợp **Mobile Web App (PWA)** và **App Android Native (Kotlin)** có **Cửa sổ nổi (Floating Bubble + MediaProjection)** quét trực tiếp màn hình game Sudoku đang chơi và phủ đáp án AR xuyên chạm.

---

## 1. Tính năng nổi bật

1. **Core Xử lý Ảnh bám sát Chương 1–5 & Giáo trình NMXLA (`core/`):**
   - **Chương 1 (Hệ màu):** `BGR → Grayscale (Luminosity)` & trích xuất kênh `V` của hệ màu `HSV` (chống sai lệch do ô chọn màu xanh/vàng trong game Sudoku).
   - **Chương 2 (Miền không gian):**
     - *Ảnh âm bản ($s = 255 - r$):* Tự động nhận diện và chuẩn hóa **Dark Mode** (game nền tối chữ sáng).
     - *Biến đổi Gamma ($s = 255 \cdot (r/255)^\gamma$):* Cứu ảnh chụp thiếu sáng / bóng đổ.
     - *Lọc không gian:* `GaussianBlur`, `MedianBlur`, `BilateralFilter`.
     - *Thành phần liên thông ($N_8$ Connected Components):* Khử viền lưới khi cắt **81 ô**, giữ trọn vẹn nét chữ số và căn giữa theo trọng tâm (Image Moments) về `28×28`.
   - **Chương 3 (Histogram):** Cân bằng tương phản cục bộ **CLAHE** và vẽ biểu đồ **Histogram + CDF Trước/Sau** ngay trên giao diện Debug & báo cáo.
   - **Chương 4 & 5 + Giáo trình:** Phân ngưỡng **Otsu / Adaptive Gaussian**, dò biên **Canny**, tìm **Contour**, vá mép đứt bằng **Bao lồi (`cv2.convexHull`)**, xấp xỉ 4 đỉnh bằng **Douglas–Peucker (`cv2.approxPolyDP`)**, kiểm chứng cấu trúc lưới 9×9 bằng **Biến đổi Hough (`cv2.HoughLinesP`)**, và **Biến đổi phối cảnh** (`cv2.getPerspectiveTransform` + `cv2.warpPerspective`).
2. **Song song 2 Mô hình Nhận dạng Chữ số (1–9 + lớp 0 lọc nhiễu):**
   - **CNN (PyTorch, huấn luyện trên GPU CUDA):** ~99.8% Validation Accuracy.
   - **KNN (HOG 324 chiều + 14×14 Pixels, đối chiếu `cv2.ml.KNearest`):** ~99.3% Validation Accuracy.
   - Cho phép chuyển đổi nóng `CNN ↔ KNN` ngay trên API, Mobile Web và Android App.
3. **Giải bằng Thuật toán Quay lui (Backtracking) + Vẽ ngược lên Ảnh gốc:**
   - Kiểm tra hợp lệ bàn cờ đầu vào, báo tọa độ `[r, c]` xung đột nếu ảnh mờ làm OCR nhận nhầm.
   - Backtracking tối ưu **Bitmask + MRV** giải trong `< 5 ms`.
   - Vẽ ngược chữ số đáp án lên đúng góc nghiêng/phối cảnh ảnh gốc bằng ma trận nghịch đảo **`M_inv` (Inverse Perspective Transform)**.
4. **FastAPI + Mobile Web App (PWA) & Lab Đề cương:**
   - Chụp Camera / Chọn ảnh từ Bộ sưu tập, thanh trượt so sánh **Ảnh gốc ↔ Ảnh đáp án**.
   - **Lưới 9×9 tương tác:** Chạm ô bất kỳ để sửa rồi bấm **"Giải lại & Vẽ ngược lên ảnh gốc"** (`/api/re-solve`).
   - **Tab 6 Bước Xử lý Ảnh** + **Tab Lab Thuật toán Đề cương** (so sánh trực tiếp `Gaussian/Median/Bilateral`, `HSV-V/Gamma/EqualizeHist/CLAHE`, `Simple/Otsu/Adaptive`, và `Prewitt/Sobel/Canny/Laplacian/Scharr`).
5. **App Android Native (Kotlin — Cửa sổ nổi quét game Sudoku):**
   - Bong bóng nổi kéo thả (`SYSTEM_ALERT_WINDOW`) + chụp màn hình 1 chạm (`MediaProjection`, tương thích Android 8–14+).
   - **Phủ đáp án AR xuyên chạm (`FLAG_NOT_TOUCHABLE`):** Vẽ trực tiếp chữ số đáp án đúng vào từng ô trống trên màn hình game Sudoku đang chơi để bạn nhìn và điền số trực tiếp!

---

## 2. Cấu trúc Thư mục

```text
NMXLA/
├── core/                  # Lõi xử lý ảnh OpenCV, CNN/KNN, Backtracking, Overlay, Lab Visualizer
├── training/              # Sinh dữ liệu đa font + MNIST và huấn luyện CNN / KNN
├── evaluation/            # Sinh 50 ảnh kiểm thử đa điều kiện & xuất báo cáo/biểu đồ CNN vs KNN
├── backend/               # FastAPI Server & Mobile Web App (PWA) tích hợp tại backend/static/
├── android-app/           # Ứng dụng Android Native (Kotlin) có Cửa sổ nổi AR
├── saved_models/          # Trọng số đã huấn luyện (digit_cnn.pt, digit_knn.joblib)
├── reports/               # Biểu đồ Confusion Matrix, Benchmark, Pipeline Showcase cho báo cáo
├── tests/                 # Bộ kiểm thử tự động pytest
└── decuong/               # Tài liệu đề cương & giáo trình môn NMXLA
```

---

## 3. Hướng dẫn Chạy Dự án

### Bước 1: Cài đặt thư viện (nếu chạy trên máy mới)
```powershell
pip install -r requirements.txt
```

### Bước 2: (Tùy chọn) Sinh dữ liệu & Huấn luyện trên Google Colab (Khuyên dùng) hoặc Cục bộ
*(Trọng số `saved_models/digit_cnn.pt` và `saved_models/digit_knn.joblib` đã sẵn sàng.)*
- **Huấn luyện mạnh nhất trên Google Colab (GPU T4/L4/A100, 30 epochs chỉ ~2–3 phút):**
  1. Tải file `training/train_colab.ipynb` lên [Google Colab](https://colab.research.google.com/) (bật Runtime → **T4 GPU**).
  2. Tải file dữ liệu `data/sudoku_digits_v2.npz` (56 MB — gồm **161.000 mẫu trên 391 font Windows + chữ màu CIE-Lab ΔE + 60.000 MNIST**) vào Google Drive thư mục `MyDrive/Sudoku_NMXLA/` (hoặc upload trực tiếp trong Cell 2).
  3. Chạy **Run All** → tải file `digit_cnn.pt` về chép đè vào `saved_models/digit_cnn.pt`.
- **Hoặc chạy cục bộ:**
  ```powershell
  python training/generate_dataset.py
  python training/train_cnn.py
  python training/train_knn.py
  ```

### Bước 3: Khởi chạy FastAPI Server & Mobile Web App (PWA)
```powershell
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
- Mở trên **máy tính**: `http://localhost:8000`
- Mở trên **điện thoại (chung Wi-Fi)**: `http://<IP-LAN-MAY-TINH>:8000` (xem IP bằng `ipconfig`, mục IPv4 Address).
- Tài liệu Swagger API tự động: `http://localhost:8000/docs`

### Bước 4: Cài & Dùng App Android Native (`android-app/`)
1. File APK sau khi build nằm tại: `android-app/app/build/outputs/apk/debug/app-debug.apk`.
2. Cài file `.apk` lên điện thoại Android (qua cáp USB `adb install` hoặc gửi file sang điện thoại).
3. Mở **Sudoku Solver CV**:
   - Nhập địa chỉ FastAPI Server: `http://<IP-LAN-MAY-TINH>:8000` (hoặc `http://127.0.0.1:8000` nếu cắm cáp USB và chạy `adb reverse tcp:8000 tcp:8000`).
   - Bấm **Kiểm tra** để xác nhận kết nối Xanh.
   - Bấm **Bật Cửa sổ nổi** → cấp quyền *Hiển thị trên ứng dụng khác* & *Chụp màn hình* → mở game Sudoku bất kỳ → chạm **bong bóng 9×9** để quét & phủ đáp án AR trực tiếp lên bàn cờ!

---

## 4. Kiểm thử & Xuất Biểu đồ Báo cáo

```powershell
# Chạy toàn bộ unit & integration tests
pytest tests/ -v

# Chạy benchmark CNN vs KNN trên 50 ảnh và xuất biểu đồ vào reports/
python evaluation/benchmark.py
```
