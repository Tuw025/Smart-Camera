"""Wrapper Ultralytics YOLO: nạp trọng số, chọn thiết bị (fallback CPU) và chuẩn hóa kết quả."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from utils.config_loader import DetectorConfig
from utils.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    """Một đối tượng phát hiện được, tọa độ bbox theo pixel của frame gốc."""

    class_name: str
    confidence: float
    bbox: BBox  # (x1, y1, x2, y2)


def resolve_device(requested: str) -> str:
    """Trả về thiết bị thực tế; fallback ``cpu`` kèm WARNING nếu CUDA không khả dụng."""
    if requested == "cpu":
        return "cpu"
    device = "cuda:0" if requested == "cuda" else requested
    if not torch.cuda.is_available():
        logger.warning("Không tìm thấy CUDA — fallback sang 'cpu' (yêu cầu: '%s')", requested)
        return "cpu"
    index = int(device.split(":", 1)[1])
    if index >= torch.cuda.device_count():
        logger.warning(
            "Không có GPU '%s' (chỉ có %d GPU) — fallback sang 'cpu'", device, torch.cuda.device_count()
        )
        return "cpu"
    return device


def resolve_model_path(model_path: str) -> Path:
    """Đường dẫn tương đối được tính từ thư mục ``src`` (không phụ thuộc thư mục chạy lệnh)."""
    path = Path(model_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


class YOLODetector:
    """Bọc Ultralytics YOLO, nhận frame BGR và trả về danh sách ``Detection``.

    Đổi trọng số chỉ cần đổi ``detector.model_path`` trong ``config.yaml``; nếu file
    chính thức của Ultralytics (ví dụ ``yolo11s.pt``) chưa có, thư viện tự tải về.
    """

    def __init__(self, config: DetectorConfig) -> None:
        self._imgsz = config.imgsz
        self._confidence = config.confidence_threshold
        self._device = resolve_device(config.device)
        self._model_path = resolve_model_path(config.model_path)

        started = time.monotonic()
        self._model = YOLO(str(self._model_path))
        self._class_names: dict[int, str] = dict(self._model.names)
        self._warmup()
        logger.info(
            "Đã nạp model '%s' trên '%s'%s | imgsz=%d | conf>=%.2f | %d lớp | %.2fs",
            self._model_path.name,
            self._device,
            f" ({torch.cuda.get_device_name(self._device)})" if self._device.startswith("cuda") else "",
            self._imgsz,
            self._confidence,
            len(self._class_names),
            time.monotonic() - started,
        )

    def _warmup(self) -> None:
        # Lần suy luận đầu trên CUDA mất 1–3s (khởi tạo kernel); chạy trước để frame thật không bị khựng.
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        self.detect(dummy)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Suy luận trên 1 frame BGR, trả về các đối tượng có ``confidence >= confidence_threshold``."""
        results = self._model.predict(
            source=frame,
            imgsz=self._imgsz,
            conf=self._confidence,
            device=self._device,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, classes):
                detections.append(
                    Detection(
                        class_name=self._class_names.get(int(cls), str(cls)),
                        confidence=float(conf),
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                    )
                )
        return detections

    @property
    def device(self) -> str:
        """Thiết bị suy luận thực tế (``cuda:N`` hoặc ``cpu``)."""
        return self._device

    @property
    def model_path(self) -> Path:
        """Đường dẫn tuyệt đối tới file trọng số."""
        return self._model_path

    @property
    def class_names(self) -> dict[int, str]:
        """Bảng ánh xạ class id -> tên lớp của model."""
        return dict(self._class_names)
