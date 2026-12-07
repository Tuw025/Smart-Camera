"""Điểm khởi chạy ứng dụng: RTSPReader -> YOLODetector -> ModeRouter -> AsyncNotifierWorker + cửa sổ OpenCV."""

from __future__ import annotations

import logging
import sys
import time
import unicodedata

import cv2
import numpy as np

from behaviors.base_behavior import BehaviorResult, ModeRouter, draw_roi
from core.detector import Detection, YOLODetector
from core.notifier import AsyncNotifierWorker, NotifierError, create_notifier_worker
from core.stream_reader import ConnectionState, FramePacket, RTSPReader
from utils.config_loader import AppConfig, ConfigError, load_config
from utils.logger import get_logger, setup_logging

WINDOW_TITLE_PREFIX: str = "Smart Camera"
PLACEHOLDER_SIZE: tuple[int, int] = (640, 360)  # (width, height)
PLACEHOLDER_REFRESH_SECONDS: float = 0.5
WAIT_KEY_MS: int = 5
HEADLESS_SLEEP_SECONDS: float = 0.02
HEADLESS_STATUS_INTERVAL_SECONDS: float = 10.0
FPS_WINDOW_SECONDS: float = 1.0
# Hai bước dừng chạy nối tiếp nên tổng phải < 2s (tiêu chí Graceful Shutdown).
NOTIFIER_STOP_TIMEOUT_SECONDS: float = 1.0
READER_STOP_TIMEOUT_SECONDS: float = 0.7
QUIT_KEYS: frozenset[int] = frozenset({ord("q"), ord("Q")})

HUD_FONT = cv2.FONT_HERSHEY_SIMPLEX
HUD_SCALE: float = 0.6
HUD_LINE_HEIGHT: int = 24
HUD_PADDING: int = 10
HUD_BG_ALPHA: float = 0.55
HUD_COLOR_OK: tuple[int, int, int] = (0, 255, 0)
HUD_COLOR_WARN: tuple[int, int, int] = (0, 200, 255)
HUD_COLOR_TEXT: tuple[int, int, int] = (255, 255, 255)
BOX_COLOR_PERSON: tuple[int, int, int] = (0, 255, 0)
BOX_COLOR_OTHER: tuple[int, int, int] = (255, 160, 0)
FOOT_COLOR_INSIDE: tuple[int, int, int] = (0, 0, 255)
FOOT_COLOR_OUTSIDE: tuple[int, int, int] = (200, 200, 200)
FOOT_RADIUS: int = 6

logger = get_logger("main")


def to_ascii(text: str) -> str:
    """Bỏ dấu tiếng Việt để hiển thị bằng font Hershey của OpenCV (chỉ hỗ trợ ASCII)."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.encode("ascii", "ignore").decode("ascii").strip()


class InferenceRunner:
    """Điều tiết suy luận theo ``inference_fps`` và giữ kết quả mới nhất để vẽ.

    Chỉ suy luận khi đã tới lượt theo chu kỳ VÀ có frame mới (không chạy lại trên
    cùng một frame), nên tải GPU tỉ lệ với ``inference_fps`` chứ không theo FPS hiển thị.
    """

    def __init__(self, detector: YOLODetector, inference_fps: float) -> None:
        self._detector = detector
        self._period = 1.0 / inference_fps
        self._next_run_at = 0.0
        self._last_frame_id = -1
        self._detections: list[Detection] = []
        self._fps = 0.0
        self._window_start = time.monotonic()
        self._window_runs = 0

    def maybe_run(self, packet: FramePacket | None) -> bool:
        """Chạy suy luận nếu tới lượt; trả về ``True`` khi vừa có kết quả mới."""
        if packet is None or packet.frame_id == self._last_frame_id:
            return False
        now = time.monotonic()
        if now < self._next_run_at:
            return False

        self._detections = self._detector.detect(packet.image)
        self._last_frame_id = packet.frame_id
        # Giữ nhịp đều theo lịch; nếu bị trễ (frame về chậm) thì đặt lại lịch từ hiện tại.
        self._next_run_at += self._period
        if self._next_run_at <= now:
            self._next_run_at = now + self._period

        self._window_runs += 1
        elapsed = now - self._window_start
        if elapsed >= FPS_WINDOW_SECONDS:
            self._fps = self._window_runs / elapsed
            self._window_start = now
            self._window_runs = 0
        return True

    def reset(self) -> None:
        """Xóa kết quả cũ (khi mất kết nối) để không vẽ bbox lỗi thời."""
        self._detections = []
        self._last_frame_id = -1
        self._fps = 0.0
        self._window_start = time.monotonic()
        self._window_runs = 0

    @property
    def detections(self) -> list[Detection]:
        """Kết quả suy luận gần nhất."""
        return self._detections

    @property
    def fps(self) -> float:
        """Số lần suy luận/giây đo trong cửa sổ ~1 giây."""
        return self._fps


def _draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    # Chỉ dùng trên nền tối (panel HUD / khung chờ). Không vẽ viền bằng thickness lớn hơn
    # vì font Hershey cộng thickness vào bước ký tự, viền sẽ lệch dần so với chữ.
    cv2.putText(image, text, origin, HUD_FONT, HUD_SCALE, color, 1, cv2.LINE_AA)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> None:
    """Vẽ bbox kèm nhãn ``class confidence`` lên ảnh (sửa trực tiếp ``image``)."""
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        color = BOX_COLOR_PERSON if det.class_name == "person" else BOX_COLOR_OTHER
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(label, HUD_FONT, HUD_SCALE, 1)
        label_top = max(0, y1 - text_h - baseline - 4)
        cv2.rectangle(image, (x1, label_top), (x1 + text_w + 6, label_top + text_h + baseline + 4), color, -1)
        cv2.putText(
            image, label, (x1 + 3, label_top + text_h + 2), HUD_FONT, HUD_SCALE, (0, 0, 0), 1, cv2.LINE_AA
        )


def draw_foot_points(image: np.ndarray, result: BehaviorResult) -> None:
    """Vẽ chấm điểm chân đang kiểm tra: đỏ = trong ROI, xám = ngoài ROI."""
    for point in result.foot_points:
        color = FOOT_COLOR_INSIDE if point.inside_roi else FOOT_COLOR_OUTSIDE
        center = (int(round(point.x)), int(round(point.y)))
        cv2.circle(image, center, FOOT_RADIUS, color, -1, cv2.LINE_AA)
        cv2.circle(image, center, FOOT_RADIUS, (0, 0, 0), 1, cv2.LINE_AA)


def mode_hud_line(router: ModeRouter, result: BehaviorResult) -> str:
    """Dòng HUD hiển thị mode và tiến độ bộ đếm frame liên tiếp (AWAY)."""
    behavior = router.behavior
    threshold = getattr(behavior, "consecutive_frames", None)
    if threshold is None:
        return f"Mode: {router.mode} | No alerts"
    return f"Mode: {router.mode} | Streak: {result.consecutive_count}/{threshold}"


def process_inference(
    packet: FramePacket | None,
    runner: InferenceRunner,
    router: ModeRouter,
    last_result: BehaviorResult,
    notifier: AsyncNotifierWorker | None,
) -> tuple[bool, BehaviorResult]:
    """Suy luận (nếu tới lượt), chạy bộ luật hành vi rồi giao ``AlertEvent`` cho notifier (không chặn)."""
    if packet is None or not runner.maybe_run(packet):
        return False, last_result
    result = router.process(packet.image, runner.detections)
    if result.alert is not None:
        logger.warning("CẢNH BÁO [%s] %s", router.mode, result.alert.message)
        if notifier is not None:
            notifier.submit(result.alert)
    return True, result


def draw_hud_panel(image: np.ndarray, lines: list[str], color: tuple[int, int, int]) -> None:
    """Vẽ khối HUD ở góc DƯỚI-trái trên nền tối mờ (tránh đè OSD ngày giờ góc trên của camera)."""
    height, width = image.shape[:2]
    text_width = max(cv2.getTextSize(line, HUD_FONT, HUD_SCALE, 1)[0][0] for line in lines)
    panel_w = min(width, text_width + 2 * HUD_PADDING)
    panel_h = min(height, len(lines) * HUD_LINE_HEIGHT + HUD_PADDING)
    top = height - panel_h
    region = image[top:height, 0:panel_w]
    region[:] = cv2.addWeighted(region, 1.0 - HUD_BG_ALPHA, np.zeros_like(region), HUD_BG_ALPHA, 0)
    for index, line in enumerate(lines):
        y = top + HUD_PADDING + (index + 1) * HUD_LINE_HEIGHT - 8
        _draw_text(image, line, (HUD_PADDING, y), color)


def render_view(
    reader: RTSPReader,
    packet: FramePacket | None,
    camera_label: str,
    runner: InferenceRunner,
    device: str,
    router: ModeRouter,
    result: BehaviorResult,
) -> np.ndarray:
    """Tạo khung hiển thị: frame kèm ROI + bbox + điểm chân + HUD, hoặc khung chờ khi mất kết nối."""
    state = reader.state
    if state is ConnectionState.CONNECTED and packet is not None:
        view = packet.image.copy()
        draw_roi(view, router.behavior.roi_polygon)
        draw_detections(view, runner.detections)
        draw_foot_points(view, result)
        draw_hud_panel(
            view,
            [
                camera_label,
                mode_hud_line(router, result),
                f"Stream FPS: {reader.fps:.1f} | Infer FPS: {runner.fps:.1f}",
                f"Device: {device} | Objects: {len(runner.detections)}",
                f"Status: {state.value}",
            ],
            HUD_COLOR_OK,
        )
        return view

    width, height = PLACEHOLDER_SIZE
    view = np.zeros((height, width, 3), dtype=np.uint8)
    message = "Dang ket noi..." if state is ConnectionState.CONNECTING else "Mat ket noi - dang thu lai..."
    _draw_text(view, message, (20, height // 2), HUD_COLOR_WARN)
    draw_hud_panel(view, [camera_label, f"Mode: {router.mode}", f"Status: {state.value}"], HUD_COLOR_WARN)
    return view


def run_window_loop(
    reader: RTSPReader,
    runner: InferenceRunner,
    router: ModeRouter,
    notifier: AsyncNotifierWorker | None,
    camera_label: str,
    device: str,
) -> None:
    """Hiển thị cửa sổ OpenCV cho tới khi nhấn ``q`` hoặc đóng cửa sổ bằng nút X."""
    title = f"{WINDOW_TITLE_PREFIX} - {camera_label}"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    last_frame_id = -1
    last_placeholder_at = 0.0
    result = BehaviorResult()

    while True:
        packet = reader.get_latest_frame()
        frame_id = packet.frame_id if packet is not None else -1
        now = time.monotonic()
        if reader.is_connected:
            inferred, result = process_inference(packet, runner, router, result, notifier)
            # Chỉ vẽ lại khi có frame mới hoặc kết quả AI mới.
            if frame_id != last_frame_id or inferred:
                view = render_view(reader, packet, camera_label, runner, device, router, result)
                cv2.imshow(title, view)
                last_frame_id = frame_id
        else:
            # Mất luồng: bỏ kết quả cũ và đưa bộ đếm frame liên tiếp về 0.
            runner.reset()
            router.reset()
            result = BehaviorResult()
            if now - last_placeholder_at >= PLACEHOLDER_REFRESH_SECONDS:
                view = render_view(reader, packet, camera_label, runner, device, router, result)
                cv2.imshow(title, view)
                last_placeholder_at = now

        key = cv2.waitKey(WAIT_KEY_MS) & 0xFF
        if key in QUIT_KEYS:
            logger.info("Nhận phím 'q' — đang thoát")
            return
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            logger.info("Cửa sổ OpenCV đã bị đóng — đang thoát")
            return


def run_headless_loop(
    reader: RTSPReader,
    runner: InferenceRunner,
    router: ModeRouter,
    notifier: AsyncNotifierWorker | None,
    device: str,
) -> None:
    """Vòng lặp nền không cửa sổ: vẫn suy luận + chạy bộ luật hành vi, log trạng thái định kỳ."""
    logger.info("show_window=false — chạy nền, nhấn Ctrl+C để thoát")
    next_status = time.monotonic()
    result = BehaviorResult()
    while True:
        if reader.is_connected:
            _, result = process_inference(reader.get_latest_frame(), runner, router, result, notifier)
        else:
            runner.reset()
            router.reset()
            result = BehaviorResult()
        now = time.monotonic()
        if now >= next_status:
            packet = reader.get_latest_frame()
            logger.info(
                "Trạng thái '%s': %s | mode: %s | FPS đọc luồng: %.1f | FPS suy luận: %.1f (%s) "
                "| đối tượng: %d | frame liên tiếp: %d | frame_id: %s",
                reader.name, reader.state.value, router.mode, reader.fps, runner.fps, device,
                len(runner.detections), result.consecutive_count,
                packet.frame_id if packet is not None else "-",
            )
            next_status = now + HEADLESS_STATUS_INTERVAL_SECONDS
        time.sleep(HEADLESS_SLEEP_SECONDS)


def run(config: AppConfig) -> int:
    """Khởi tạo notifier + model, chạy reader và vòng lặp chính; luôn dọn dẹp tài nguyên khi thoát."""
    try:
        notifier = create_notifier_worker(config)
    except NotifierError as exc:
        logger.error("Không khởi tạo được notifier: %s (hoặc đặt notifier.enabled: false)", exc)
        return 1
    try:
        detector = YOLODetector(config.detector)
    except Exception:
        logger.exception("Không nạp được model '%s'", config.detector.model_path)
        return 1

    runner = InferenceRunner(detector, config.detector.inference_fps)
    router = ModeRouter(config)
    reader = RTSPReader(config.camera)
    camera_label = to_ascii(config.camera.name) or "Camera"
    try:
        if notifier is not None:
            notifier.start()
        reader.start()
        if config.display.show_window:
            run_window_loop(reader, runner, router, notifier, camera_label, detector.device)
        else:
            run_headless_loop(reader, runner, router, notifier, detector.device)
    except KeyboardInterrupt:
        logger.info("Nhận Ctrl+C — đang thoát")
    finally:
        shutdown_started = time.monotonic()
        if notifier is not None:
            notifier.stop(timeout=NOTIFIER_STOP_TIMEOUT_SECONDS)
        reader.stop(timeout=READER_STOP_TIMEOUT_SECONDS)
        if config.display.show_window:
            cv2.destroyAllWindows()
            cv2.waitKey(1)  # Cho HighGUI trên Windows xử lý sự kiện đóng cửa sổ.
        logger.info("Đã thoát sạch sau %.2fs", time.monotonic() - shutdown_started)
    return 0


def main() -> int:
    """Nạp cấu hình, bật logging và chạy ứng dụng. Trả về exit code."""
    try:
        config = load_config()
    except ConfigError as exc:
        logging.basicConfig(level=logging.ERROR)
        logging.getLogger("main").error("Cấu hình không hợp lệ: %s", exc)
        return 1

    setup_logging(
        level=config.logging.level,
        log_dir=config.logging.log_dir,
        max_bytes=config.logging.max_bytes,
        backup_count=config.logging.backup_count,
    )
    logger.info(
        "Khởi động | camera='%s' | mode=%s | show_window=%s | inference_fps=%s",
        config.camera.name, config.mode.active, config.display.show_window, config.detector.inference_fps,
    )
    try:
        return run(config)
    except KeyboardInterrupt:
        # Ctrl+C rơi vào lúc đang nạp model hoặc đang dọn dẹp — vẫn coi là thoát bình thường.
        logger.info("Nhận Ctrl+C — thoát")
        return 0


if __name__ == "__main__":
    sys.exit(main())
