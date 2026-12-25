# Hướng dẫn Biên dịch File APK (`android-app/`)

Mã nguồn App Android Native (Kotlin) có **Cửa sổ nổi (Floating Bubble + `MediaProjection`) phủ đáp án AR xuyên chạm** đã hoàn thiện đầy đủ trong thư mục `android-app/`.

Hiện tại trên máy đã có sẵn **JDK 21** (`C:\Program Files\Java\jdk-21`) và **Gradle 8.8 cache** (`D:\Download\AndroidDev\gradle-cache`), tuy nhiên thư mục `D:\Download\AndroidDev\android-sdk` (chứa Android SDK Platform 34 & Build-Tools) hiện chưa tồn tại trên ổ đĩa. Bạn có thể build ra file `app-debug.apk` theo 1 trong 2 cách sau:

---

## Cách 1: Dùng Android Studio (Nhanh & Dễ nhất)

1. Mở **Android Studio** → chọn **Open** → trỏ tới thư mục `c:\Users\The vinh\Downloads\NMXLA\android-app`.
2. Android Studio sẽ tự đồng bộ Gradle và tự tải **Android SDK Platform 34** nếu chưa có.
3. Chọn menu **Build → Build Bundle(s) / APK(s) → Build APK(s)**.
4. File cài đặt xuất ra tại:
   `android-app\app\build\outputs\apk\debug\app-debug.apk`
5. Copy file `.apk` vào điện thoại Android và cài đặt (hoặc cắm cáp USB bấm **Run ▶** trực tiếp).

---

## Cách 2: Build bằng dòng lệnh CLI (Không cần cài Android Studio)

1. Tải **Android Command-Line Tools** từ [developer.android.com/studio](https://developer.android.com/studio#command-line-tools-only) và giải nén vào:
   `D:\Download\AndroidDev\android-sdk\cmdline-tools\latest\`
2. Cài đúng 2 gói cần thiết (Platform 34 & Build-Tools 34):
   ```powershell
   D:\Download\AndroidDev\android-sdk\cmdline-tools\latest\bin\sdkmanager.bat --licenses
   D:\Download\AndroidDev\android-sdk\cmdline-tools\latest\bin\sdkmanager.bat "platforms;android-34" "build-tools;34.0.0" "platform-tools"
   ```
3. Biên dịch APK từ thư mục `android-app`:
   ```powershell
   cd c:\Users\The vinh\Downloads\NMXLA\android-app
   gradle assembleDebug
   ```
4. Cài nhanh qua cáp USB (tùy chọn):
   ```powershell
   adb install -r app\build\outputs\apk\debug\app-debug.apk
   adb reverse tcp:8000 tcp:8000
   ```
   *(Sau khi chạy `adb reverse`, bạn có thể nhập ngay `http://127.0.0.1:8000` trên điện thoại mà không cần cấu hình Wi-Fi LAN hoặc Firewall!)*
