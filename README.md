# Smart Camera

Giám sát một camera trên máy Windows: phát hiện người bằng YOLO và gửi ảnh cảnh báo về Zalo của gia đình.

## Chạy hằng ngày

1. Mở `D:\Camera\go2rtc.exe` và để cửa sổ đó chạy.
2. Mở PowerShell tại `D:\Camera\src`, chạy:

   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

3. Để thoát: nhấn `q` trên cửa sổ hình, bấm nút `X`, hoặc `Ctrl+C` trong PowerShell.

Máy phải cắm sạc, có mạng và không được vào chế độ Sleep. Nếu camera rớt kết nối, app tự thử lại mỗi 5 giây.

## Thay đổi cấu hình

Sửa `config.yaml`, lưu lại rồi chạy lại app.

### Đổi camera

Sửa `name` và `rtsp_url` trong mục `camera`:

| Camera | `rtsp_url` |
| :--- | :--- |
| Cam ngoài sân | `rtsp://localhost:8554/cam_c200_2` |
| Cam trong nhà | `rtsp://localhost:8554/cam_c200` |
| Cam tiệm | `rtsp://localhost:8554/cam_aw300` |
| Webcam laptop (để thử) | `rtsp://localhost:8554/webcam` |

Khi đổi camera, đặt lại `roi_polygon: null` vì vùng giám sát cũ không còn khớp góc nhìn mới.

### Chọn vùng giám sát (ROI)

`roi_polygon: null` là giám sát toàn khung hình. Muốn giới hạn vùng, ghi ít nhất 3 điểm `[x, y]` theo tỉ lệ từ 0 đến 1, với `[0, 0]` là góc trên bên trái và `[1, 1]` là góc dưới bên phải. Ví dụ nửa phải khung hình:

```yaml
roi_polygon: [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]
```

App chỉ báo khi **chân** của người (điểm giữa cạnh dưới khung nhận diện) nằm trong vùng này.

### Các tùy chọn khác

| Khóa | Ý nghĩa |
| :--- | :--- |
| `mode.active` | `"AWAY"`: có cảnh báo. `"HOME"`: chỉ quan sát, không cảnh báo |
| `notifier.enabled` | `false`: không gửi Zalo, vẫn nhận diện và ghi log |
| `notifier.cooldown_seconds` | Khoảng cách tối thiểu giữa hai lần báo (giây) |
| `display.show_window` | `false`: chạy không cửa sổ, thoát bằng `Ctrl+C` |

## Cảnh báo Zalo

Thông tin bot nằm trong file `.env` (mẫu: `.env.example`). Không gửi file này cho người khác và không đưa lên Git.

- `ZALO_BOT_TOKEN`: token của bot.
- `ZALO_CHAT_IDS`: ID người nhận, ngăn cách bằng dấu phẩy. Mỗi người phải nhắn cho bot một lần trước.

Gửi thử một tin **thật** tới mọi người nhận:

```powershell
.\.venv\Scripts\python.exe scripts\test_notifier.py
```

## Khi có sự cố

Xem log trong PowerShell hoặc file `logs\app.log`.

| Dấu hiệu | Cách xử lý |
| :--- | :--- |
| "Không mở được luồng" lặp lại | Kiểm tra `go2rtc.exe` đang chạy và camera có mạng |
| "Không khởi tạo được notifier" | Điền đủ biến trong `.env`, hoặc đặt `notifier.enabled: false` |
| "Không người nhận nào nhận được cảnh báo" | Kiểm tra Internet, token và ID người nhận |
| "fallback sang 'cpu'" | App vẫn chạy nhưng hình có thể giật; kiểm tra driver NVIDIA |

## Cài lại từ đầu

Cần Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Lần chạy đầu cần Internet để tải model `yolo11s.pt` (khoảng 19 MB).
