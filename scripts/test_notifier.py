"""Kiểm thử độc lập kênh Zalo Bot: GỬI THẬT tới mọi người trong ZALO_CHAT_IDS.

Gửi 2 sự kiện cách nhau 2 giây: sự kiện 1 phải tới điện thoại, sự kiện 2 phải bị cooldown chặn.

    python scripts/test_notifier.py                          # gửi ảnh
    python scripts/test_notifier.py --simulate-photo-error   # giả lập lỗi ảnh -> tin văn bản dự phòng
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from behaviors.base_behavior import AlertEvent
from behaviors.security_behavior import TIMESTAMP_FORMAT
from core.notifier import REQUEST_TIMEOUT_SECONDS, AsyncNotifierWorker, NotifierError, ZaloBotNotifier
from utils.config_loader import AppConfig, ConfigError, Secrets, load_config
from utils.logger import get_logger, setup_logging

EVENT_GAP_SECONDS: float = 2.0

logger = get_logger("test_notifier")


class RecordingZaloNotifier(ZaloBotNotifier):
    """ZaloBotNotifier ghi lại kết quả gửi và có thể giả lập lỗi bước gửi ảnh."""

    def __init__(self, secrets: Secrets, simulate_photo_error: bool) -> None:
        super().__init__(secrets)
        self._simulate_photo_error = simulate_photo_error
        self.results: list[int] = []

    def send(self, event: AlertEvent) -> int:
        """Gửi như bình thường và lưu kết quả để script kết luận PASS/FAIL."""
        delivered = super().send(event)
        self.results.append(delivered)
        return delivered

    def _send_photo(self, chat_id: str, jpeg: bytes, caption: str) -> bool:
        if self._simulate_photo_error:
            logger.info("Giả lập lỗi gửi ảnh (không gọi sendPhoto)")
            return False
        return super()._send_photo(chat_id, jpeg, caption)


def build_sample_event(config: AppConfig) -> AlertEvent:
    """Tạo sự kiện mẫu với ảnh tổng hợp có bbox, nội dung theo ``message_template``."""
    image = np.full((720, 1280, 3), 60, dtype=np.uint8)
    cv2.rectangle(image, (520, 160), (760, 640), (0, 0, 255), 3)
    cv2.putText(image, "person 0.90", (520, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(
        image, "TEST - Smart Camera", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA
    )
    now = datetime.now()
    message = config.notifier.message_template.format(
        camera_name=config.camera.name, timestamp=now.strftime(TIMESTAMP_FORMAT), count=1
    )
    return AlertEvent(
        image=image,
        person_count=1,
        camera_name=config.camera.name,
        timestamp=now,
        message=f"[TIN THỬ NGHIỆM] {message}",
    )


def main() -> int:
    """Chạy kịch bản 2 sự kiện; trả về 0 khi PASS."""
    parser = argparse.ArgumentParser(description="Gửi thử cảnh báo thật qua Zalo Bot")
    parser.add_argument(
        "--simulate-photo-error", action="store_true", help="giả lập lỗi gửi ảnh để kiểm tra tin văn bản dự phòng"
    )
    args = parser.parse_args()

    setup_logging()
    try:
        config = load_config()
        notifier = RecordingZaloNotifier(config.secrets, args.simulate_photo_error)
    except (ConfigError, NotifierError) as exc:
        logger.error("Không khởi tạo được notifier: %s", exc)
        return 1

    logger.info("Gửi thử tới %d người nhận", notifier.recipient_count)
    worker = AsyncNotifierWorker(notifier, config.notifier.cooldown_seconds)
    worker.start()
    first_accepted = worker.submit(build_sample_event(config))
    time.sleep(EVENT_GAP_SECONDS)
    second_accepted = worker.submit(build_sample_event(config))
    # Mỗi người nhận tối đa 2 request (ảnh + văn bản dự phòng).
    worker.stop(timeout=2 * REQUEST_TIMEOUT_SECONDS * notifier.recipient_count + 5.0)

    passed = first_accepted and not second_accepted and notifier.results == [notifier.recipient_count]
    logger.info(
        "Sự kiện 1: %d/%d người nhận | Sự kiện 2: %s | Kết quả: %s",
        notifier.results[0] if notifier.results else 0,
        notifier.recipient_count,
        "LỌT QUA cooldown" if second_accepted else "bị cooldown chặn",
        "PASS" if passed else "FAIL",
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
