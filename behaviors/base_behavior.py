"""Lớp trừu tượng tầng hành vi: AlertEvent, BaseBehavior, ModeRouter và tiện ích ROI dùng chung."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

import cv2
import numpy as np

from core.detector import Detection
from utils.logger import get_logger

if TYPE_CHECKING:
    from utils.config_loader import AppConfig

logger = get_logger(__name__)

ROI_COLOR: tuple[int, int, int] = (0, 255, 255)
ROI_THICKNESS: int = 2

Point = tuple[float, float]


@dataclass(frozen=True)
class AlertEvent:
    """Sự kiện cảnh báo do tầng hành vi phát ra (Task 1.5–1.6 sẽ giao cho Notifier)."""

    image: np.ndarray  # Ảnh đã vẽ bbox đối tượng vi phạm + khung ROI (nếu bật)
    person_count: int  # Số đối tượng mục tiêu nằm trong ROI (toàn khung khi roi_polygon = null)
    camera_name: str
    timestamp: datetime
    message: str  # message_template đã điền {camera_name}, {timestamp}, {count}


@dataclass(frozen=True)
class FootPoint:
    """Điểm giữa cạnh đáy bbox (vị trí chân) và kết quả kiểm tra trong ROI."""

    x: float
    y: float
    inside_roi: bool


@dataclass(frozen=True)
class BehaviorResult:
    """Kết quả xử lý 1 inference frame: sự kiện (nếu có) + dữ liệu để vẽ debug."""

    alert: AlertEvent | None = None
    foot_points: tuple[FootPoint, ...] = field(default_factory=tuple)
    consecutive_count: int = 0


class BaseBehavior(ABC):
    """Giao diện chung cho bộ luật hành vi theo từng mode."""

    mode_name: str = ""

    @abstractmethod
    def process(self, frame: np.ndarray, detections: list[Detection]) -> BehaviorResult:
        """Xử lý kết quả suy luận của 1 frame; trả về ``BehaviorResult``."""

    @abstractmethod
    def reset(self) -> None:
        """Xóa trạng thái tích lũy (ví dụ khi mất kết nối luồng)."""

    @property
    def roi_polygon(self) -> tuple[Point, ...] | None:
        """ROI chuẩn hóa [0..1] mà behavior đang dùng (``None`` = toàn khung hình)."""
        return None


def roi_to_pixels(roi: tuple[Point, ...], width: int, height: int) -> np.ndarray:
    """Đổi ROI chuẩn hóa [0..1] sang tọa độ pixel (mảng int32 shape (N, 1, 2) cho OpenCV)."""
    points = np.array([[x * (width - 1), y * (height - 1)] for x, y in roi], dtype=np.float64)
    return np.round(points).astype(np.int32).reshape(-1, 1, 2)


def draw_roi(image: np.ndarray, roi: tuple[Point, ...] | None) -> None:
    """Vẽ đa giác ROI lên ảnh (bỏ qua khi ``roi`` là ``None``)."""
    if roi is None:
        return
    height, width = image.shape[:2]
    cv2.polylines(image, [roi_to_pixels(roi, width, height)], True, ROI_COLOR, ROI_THICKNESS, cv2.LINE_AA)


class ModeRouter:
    """Chọn behavior theo ``mode.active`` trong ``config.yaml`` và ủy quyền xử lý cho nó."""

    def __init__(self, config: AppConfig) -> None:
        # Import tại chỗ để tránh vòng import (security_behavior import base_behavior).
        from behaviors.security_behavior import AwaySecurityBehavior, HomeStubBehavior

        self._mode = config.mode.active
        if self._mode == "AWAY":
            self._behavior: BaseBehavior = AwaySecurityBehavior(
                away_config=config.behavior.away,
                confidence_threshold=config.detector.confidence_threshold,
                camera_name=config.camera.name,
                message_template=config.notifier.message_template,
            )
        elif self._mode == "HOME":
            self._behavior = HomeStubBehavior(camera_name=config.camera.name)
        else:  # config_loader đã validate; nhánh này chỉ phòng thủ.
            raise ValueError(f"Mode không hỗ trợ: {self._mode}")
        logger.info("ModeRouter: mode=%s -> %s", self._mode, type(self._behavior).__name__)

    def process(self, frame: np.ndarray, detections: list[Detection]) -> BehaviorResult:
        """Ủy quyền cho behavior đang hoạt động."""
        return self._behavior.process(frame, detections)

    def reset(self) -> None:
        """Ủy quyền reset trạng thái cho behavior đang hoạt động."""
        self._behavior.reset()

    @property
    def mode(self) -> str:
        """Mode đang hoạt động (``AWAY`` | ``HOME``)."""
        return self._mode

    @property
    def behavior(self) -> BaseBehavior:
        """Behavior đang hoạt động."""
        return self._behavior
