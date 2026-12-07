"""Cảnh báo bất đồng bộ: BaseNotifier, ZaloBotNotifier và AsyncNotifierWorker (Queue + Cooldown).

Zalo đặt token ngay trong URL, nên nội dung exception của ``requests`` và log của ``urllib3``
đều chứa token. Module này chỉ log TÊN LOẠI lỗi, không log nội dung exception hay traceback.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import requests

from utils.config_loader import AppConfig, Secrets
from utils.logger import get_logger

if TYPE_CHECKING:
    # Chỉ dùng cho type hint: tầng core không phụ thuộc tầng behaviors lúc chạy.
    from behaviors.base_behavior import AlertEvent

logger = get_logger(__name__)

# Log DEBUG/WARNING của urllib3 in cả đường dẫn request (chứa token).
logging.getLogger("urllib3").setLevel(logging.ERROR)

ZALO_API_BASE_URL: str = "https://bot-api.zaloplatforms.com"
ZALO_MAX_TEXT_LENGTH: int = 2000
REQUEST_TIMEOUT_SECONDS: float = 15.0
JPEG_QUALITY: int = 85
QUEUE_MAX_SIZE: int = 10
QUEUE_POLL_SECONDS: float = 0.2
DEFAULT_STOP_TIMEOUT_SECONDS: float = 1.5
FAILURE_BACKOFF_SECONDS: float = 5.0


class NotifierError(ValueError):
    """Không khởi tạo được notifier (thiếu secret bắt buộc)."""


class BaseNotifier(ABC):
    """Giao diện chung cho mọi kênh gửi cảnh báo."""

    @abstractmethod
    def send(self, event: AlertEvent) -> int:
        """Gửi đồng bộ một cảnh báo; trả về SỐ người đã nhận được ảnh hoặc văn bản (0 = thất bại toàn bộ)."""


class ZaloBotNotifier(BaseNotifier):
    """Gửi ảnh cảnh báo qua Zalo Bot (``docs/zalo_bot_api.md``), dự phòng bằng tin văn bản."""

    def __init__(self, secrets: Secrets, timeout_seconds: float = REQUEST_TIMEOUT_SECONDS) -> None:
        missing = [
            name
            for name, value in (
                ("ZALO_BOT_TOKEN", secrets.zalo_bot_token),
                ("ZALO_CHAT_IDS", secrets.zalo_chat_ids),
            )
            if not value
        ]
        if missing:
            raise NotifierError(f"Thiếu biến bắt buộc trong .env: {', '.join(missing)}")
        self._token = secrets.zalo_bot_token
        self._chat_ids = secrets.zalo_chat_ids
        self._timeout = timeout_seconds

    @property
    def recipient_count(self) -> int:
        """Số người nhận đã cấu hình."""
        return len(self._chat_ids)

    def send(self, event: AlertEvent) -> int:
        """Gửi lần lượt tới từng ``chat_id``; một người lỗi không chặn những người còn lại."""
        text = event.message[:ZALO_MAX_TEXT_LENGTH]
        jpeg = self._encode_jpeg(event.image)
        delivered = 0
        for index, chat_id in enumerate(self._chat_ids, start=1):
            # Log theo số thứ tự, không ghi chat_id của người nhà ra file log.
            recipient = f"{index}/{len(self._chat_ids)}"
            if jpeg is not None and self._send_photo(chat_id, jpeg, text):
                logger.info("Đã gửi ảnh cảnh báo tới người nhận %s", recipient)
                delivered += 1
                continue
            logger.warning("Không gửi được ảnh tới người nhận %s — chuyển sang tin văn bản", recipient)
            if self._send_message(chat_id, text):
                logger.info("Đã gửi tin văn bản dự phòng tới người nhận %s", recipient)
                delivered += 1
            else:
                logger.error("Gửi cảnh báo THẤT BẠI tới người nhận %s", recipient)
        return delivered

    @staticmethod
    def _encode_jpeg(image: np.ndarray) -> bytes | None:
        try:
            ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        except cv2.error:
            ok = False
        if not ok:
            logger.error("Không nén được ảnh cảnh báo sang JPEG")
            return None
        return buffer.tobytes()

    def _send_photo(self, chat_id: str, jpeg: bytes, caption: str) -> bool:
        return self._call(
            "sendPhoto",
            data={"chat_id": chat_id, "caption": caption},
            files={"photo": ("alert.jpg", jpeg, "image/jpeg")},
        )

    def _send_message(self, chat_id: str, text: str) -> bool:
        return self._call("sendMessage", json={"chat_id": chat_id, "text": text})

    def _call(self, function_name: str, **kwargs: Any) -> bool:
        """POST tới Zalo Bot API; ``True`` chỉ khi response JSON có ``ok: true``."""
        url = f"{ZALO_API_BASE_URL}/bot{self._token}/{function_name}"
        try:
            response = requests.post(url, timeout=self._timeout, **kwargs)
        except requests.RequestException as exc:
            logger.warning("%s: lỗi mạng (%s)", function_name, type(exc).__name__)
            return False
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            logger.warning("%s: response không hợp lệ (HTTP %s)", function_name, response.status_code)
            return False
        if body.get("ok") is True:
            return True
        logger.warning(
            "%s: Zalo từ chối (HTTP %s, error_code=%s): %s",
            function_name,
            response.status_code,
            body.get("error_code"),
            str(body.get("description")).replace(self._token, "<token>"),
        )
        return False


class AsyncNotifierWorker:
    """Nhận ``AlertEvent`` không chặn và gửi ở luồng nền, có cooldown chống spam.

    Cooldown tính từ lúc một sự kiện được nhận vào hàng đợi. Sự kiện đến trong lúc cooldown
    bị bỏ qua (không gửi bù) và chỉ log INFO một lần mỗi chu kỳ (Spec Addendum v1.1).
    Nếu không người nhận nào nhận được tin, cooldown của lần gửi đó được thay bằng khoảng chờ
    ngắn ``failure_backoff_seconds`` (tính từ lúc gửi lỗi xong) rồi mới thử lại.
    """

    def __init__(
        self,
        notifier: BaseNotifier,
        cooldown_seconds: float,
        failure_backoff_seconds: float = FAILURE_BACKOFF_SECONDS,
    ) -> None:
        self._notifier = notifier
        self._cooldown = cooldown_seconds
        self._failure_backoff = failure_backoff_seconds
        # Mỗi phần tử kèm mốc cooldown do chính nó tạo ra, để chỉ hủy đúng cooldown của lần gửi lỗi.
        self._queue: queue.Queue[tuple[AlertEvent, float]] = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self._lock = threading.Lock()
        self._closing = threading.Event()  # Ngừng nhận sự kiện, gửi nốt hàng đợi
        self._abort = threading.Event()  # Hết thời gian chờ, bỏ phần còn lại
        self._cooldown_until = 0.0
        self._skip_logged = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Khởi động luồng gửi nền (gọi lại khi đang chạy sẽ bị bỏ qua)."""
        if self.is_running:
            return
        self._closing.clear()
        self._abort.clear()
        self._thread = threading.Thread(target=self._run, name="AsyncNotifierWorker", daemon=True)
        self._thread.start()
        logger.info("Khởi động AsyncNotifierWorker (cooldown %ss)", self._cooldown)

    def submit(self, event: AlertEvent) -> bool:
        """Đưa sự kiện vào hàng đợi và trả về ngay; ``False`` nếu bị bỏ qua."""
        with self._lock:
            if self._closing.is_set():
                return False
            now = time.monotonic()
            if now < self._cooldown_until:
                if not self._skip_logged:
                    logger.info(
                        "Đang cooldown (còn %.0fs) — bỏ qua các cảnh báo tiếp theo trong chu kỳ này",
                        self._cooldown_until - now,
                    )
                    self._skip_logged = True
                return False
            cooldown_until = now + self._cooldown
            try:
                self._queue.put_nowait((event, cooldown_until))
            except queue.Full:
                logger.warning("Hàng đợi cảnh báo đã đầy (%d) — bỏ qua sự kiện", QUEUE_MAX_SIZE)
                return False
            self._cooldown_until = cooldown_until
            self._skip_logged = False
            return True

    def stop(self, timeout: float = DEFAULT_STOP_TIMEOUT_SECONDS) -> None:
        """Ngừng nhận sự kiện, chờ gửi nốt hàng đợi tối đa ``timeout`` giây rồi dừng.

        Request HTTP đang chạy không ngắt được; nếu quá ``timeout`` thì bỏ qua, luồng là
        daemon nên không chặn tiến trình thoát.
        """
        with self._lock:
            self._closing.set()
        thread = self._thread
        if thread is None:
            return
        thread.join(timeout=timeout)
        if thread.is_alive():
            self._abort.set()
            logger.warning("AsyncNotifierWorker chưa gửi xong sau %.1fs — bỏ qua phần còn lại", timeout)
        else:
            logger.info("Đã dừng AsyncNotifierWorker")

    @property
    def is_running(self) -> bool:
        """``True`` khi luồng gửi nền còn sống."""
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        while not self._abort.is_set():
            try:
                event, cooldown_until = self._queue.get(timeout=QUEUE_POLL_SECONDS)
            except queue.Empty:
                if self._closing.is_set():
                    return
                continue
            try:
                delivered = self._notifier.send(event)
            except Exception as exc:  # Luồng gửi phải sống sót qua mọi lỗi của một sự kiện.
                logger.error("Lỗi không mong đợi khi gửi cảnh báo (%s)", type(exc).__name__)
                delivered = 0
            if delivered == 0:
                self._replace_cooldown_with_backoff(cooldown_until)

    def _replace_cooldown_with_backoff(self, cooldown_until: float) -> None:
        with self._lock:
            # Gửi lỗi có thể kéo dài hơn cooldown; khi đó mốc hiện tại thuộc về sự kiện mới hơn.
            if self._cooldown_until != cooldown_until:
                return
            self._cooldown_until = time.monotonic() + self._failure_backoff
            self._skip_logged = True  # Dòng WARNING bên dưới đã báo khoảng chờ này.
        logger.warning(
            "Không người nhận nào nhận được cảnh báo — hủy cooldown, thử lại sau %.0fs nếu còn cảnh báo",
            self._failure_backoff,
        )


def create_notifier_worker(config: AppConfig) -> AsyncNotifierWorker | None:
    """Tạo worker Zalo theo cấu hình (chưa ``start()``); ``None`` khi ``notifier.enabled: false``.

    Raises:
        NotifierError: Notifier đang bật nhưng thiếu secret bắt buộc trong ``.env``.
    """
    if not config.notifier.enabled:
        logger.info("notifier.enabled=false — không gửi cảnh báo Zalo")
        return None
    return AsyncNotifierWorker(ZaloBotNotifier(config.secrets), config.notifier.cooldown_seconds)
