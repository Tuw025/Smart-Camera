"""Bộ luật hành vi Release 1.0: AwaySecurityBehavior (logic thật) và HomeStubBehavior (khung chờ)."""

from __future__ import annotations

import time
from datetime import datetime

import cv2
import numpy as np

from behaviors.base_behavior import (
    AlertEvent,
    BaseBehavior,
    BehaviorResult,
    FootPoint,
    Point,
    draw_roi,
    roi_to_pixels,
)
from core.detector import Detection
from utils.config_loader import AwayBehaviorConfig
from utils.logger import get_logger

logger = get_logger(__name__)

TIMESTAMP_FORMAT: str = "%H:%M:%S %d/%m/%Y"
ALERT_BOX_COLOR: tuple[int, int, int] = (0, 0, 255)
ALERT_FONT = cv2.FONT_HERSHEY_SIMPLEX
ALERT_FONT_SCALE: float = 0.6
HOME_STATUS_INTERVAL_SECONDS: float = 30.0


def foot_point(detection: Detection) -> tuple[float, float]:
    """Điểm giữa cạnh đáy bbox — đại diện vị trí chân người (Q4)."""
    x1, _, x2, y2 = detection.bbox
    return (x1 + x2) / 2.0, y2


class AwaySecurityBehavior(BaseBehavior):
    """Chế độ vắng nhà: phát ``AlertEvent`` khi có người trong ROI đủ N inference frame liên tiếp.

    - Chỉ xét ``target_classes`` với ``confidence >= confidence_threshold`` (Q3).
    - "Trong vùng" = điểm giữa cạnh đáy bbox nằm trong ``roi_polygon`` (Q4); ``None`` = toàn khung.
    - Frame không có người trong vùng -> bộ đếm về 0 (Q3).
    - Khi bộ đếm ``>= consecutive_frames``, phát sự kiện ở MỖI inference frame thỏa điều kiện;
      Notifier sẽ lọc theo cooldown (Spec Addendum v1.1).
    """

    mode_name = "AWAY"

    def __init__(
        self,
        away_config: AwayBehaviorConfig,
        confidence_threshold: float,
        camera_name: str,
        message_template: str,
    ) -> None:
        self._target_classes = frozenset(away_config.target_classes)
        self._consecutive_frames = away_config.consecutive_frames
        self._roi = away_config.roi_polygon
        self._confidence_threshold = confidence_threshold
        self._camera_name = camera_name
        self._message_template = message_template
        self._count = 0
        self._roi_px_cache: tuple[tuple[int, int], np.ndarray] | None = None
        logger.info(
            "AWAY: target=%s | conf>=%.2f | consecutive_frames=%d | ROI=%s",
            sorted(self._target_classes),
            confidence_threshold,
            self._consecutive_frames,
            "toàn khung hình" if self._roi is None else f"{len(self._roi)} điểm",
        )

    @property
    def roi_polygon(self) -> tuple[Point, ...] | None:
        """ROI chuẩn hóa đang áp dụng."""
        return self._roi

    @property
    def consecutive_count(self) -> int:
        """Số inference frame liên tiếp hiện có người trong vùng."""
        return self._count

    @property
    def consecutive_frames(self) -> int:
        """Ngưỡng số frame liên tiếp để phát cảnh báo."""
        return self._consecutive_frames

    def reset(self) -> None:
        """Đưa bộ đếm về 0."""
        self._count = 0

    def _roi_pixels(self, width: int, height: int) -> np.ndarray | None:
        if self._roi is None:
            return None
        # Kích thước frame có thể đổi sau reconnect/đổi camera nên cache theo (width, height).
        if self._roi_px_cache is None or self._roi_px_cache[0] != (width, height):
            self._roi_px_cache = ((width, height), roi_to_pixels(self._roi, width, height))
        return self._roi_px_cache[1]

    def process(self, frame: np.ndarray, detections: list[Detection]) -> BehaviorResult:
        """Cập nhật bộ đếm theo kết quả suy luận và phát ``AlertEvent`` khi đủ điều kiện."""
        height, width = frame.shape[:2]
        roi_px = self._roi_pixels(width, height)

        foot_points: list[FootPoint] = []
        intruders: list[Detection] = []
        for det in detections:
            if det.class_name not in self._target_classes or det.confidence < self._confidence_threshold:
                continue
            fx, fy = foot_point(det)
            inside = roi_px is None or cv2.pointPolygonTest(roi_px, (fx, fy), False) >= 0
            foot_points.append(FootPoint(fx, fy, inside))
            if inside:
                intruders.append(det)

        self._count = self._count + 1 if intruders else 0

        alert: AlertEvent | None = None
        if self._count >= self._consecutive_frames:
            alert = self._build_alert(frame, intruders)
        return BehaviorResult(alert=alert, foot_points=tuple(foot_points), consecutive_count=self._count)

    def _build_alert(self, frame: np.ndarray, intruders: list[Detection]) -> AlertEvent:
        now = datetime.now()
        image = frame.copy()
        draw_roi(image, self._roi)
        for det in intruders:
            x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), ALERT_BOX_COLOR, 3)
            label = f"{det.class_name} {det.confidence:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(label, ALERT_FONT, ALERT_FONT_SCALE, 1)
            top = max(0, y1 - text_h - baseline - 4)
            cv2.rectangle(image, (x1, top), (x1 + text_w + 6, top + text_h + baseline + 4), ALERT_BOX_COLOR, -1)
            cv2.putText(
                image, label, (x1 + 3, top + text_h + 2), ALERT_FONT, ALERT_FONT_SCALE,
                (255, 255, 255), 1, cv2.LINE_AA,
            )
        count = len(intruders)
        message = self._message_template.format(
            camera_name=self._camera_name,
            timestamp=now.strftime(TIMESTAMP_FORMAT),
            count=count,
        )
        return AlertEvent(
            image=image, person_count=count, camera_name=self._camera_name, timestamp=now, message=message
        )


class HomeStubBehavior(BaseBehavior):
    """Chế độ ở nhà (khung chờ Release 1.0): chỉ quan sát và log định kỳ, không phát cảnh báo."""

    mode_name = "HOME"

    def __init__(self, camera_name: str) -> None:
        self._camera_name = camera_name
        self._next_status_at = 0.0
        logger.info("HOME: chế độ quan sát cho '%s' — không phát cảnh báo ở Release 1.0", camera_name)

    def reset(self) -> None:
        """Không có trạng thái tích lũy; chỉ đặt lại nhịp log."""
        self._next_status_at = 0.0

    def process(self, frame: np.ndarray, detections: list[Detection]) -> BehaviorResult:
        """Ghi log trạng thái mỗi ``HOME_STATUS_INTERVAL_SECONDS``; luôn trả về kết quả không có alert."""
        now = time.monotonic()
        if now >= self._next_status_at:
            persons = sum(1 for det in detections if det.class_name == "person")
            logger.info(
                "HOME '%s': đang quan sát | %d đối tượng (%d person) — không cảnh báo",
                self._camera_name, len(detections), persons,
            )
            self._next_status_at = now + HOME_STATUS_INTERVAL_SECONDS
        return BehaviorResult()
