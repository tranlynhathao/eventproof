"""Reads a video and finds the vehicles in its frames with an ONNX detector."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from .tracking import Detection

LABELS = ("two-wheeler", "bicycle", "car", "bus", "truck", "three-wheeler")

Image = npt.NDArray[np.uint8]


class VideoError(ValueError):
    """The file is not a video that can be read."""


@dataclass(frozen=True, slots=True)
class VideoInfo:
    path: Path
    fps: float
    width: int
    height: int
    frames: int

    @property
    def seconds(self) -> float:
        return self.frames / self.fps


def _open(path: Path) -> Any:
    capture = cv2.VideoCapture(str(path))
    if not path.is_file() or not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) <= 0:
        raise VideoError(f"{path} is not a readable video")
    return capture


def probe(path: Path) -> VideoInfo:
    capture = _open(path)
    try:
        return VideoInfo(
            path=path,
            fps=capture.get(cv2.CAP_PROP_FPS),
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()


def sample(path: Path, rate: float) -> Iterator[tuple[float, Image]]:
    """Yield (seconds, BGR frame) about `rate` times per second of video."""
    capture = _open(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        due, n = 0.0, 0
        while capture.grab():
            t = n / fps
            n += 1
            if t + 1e-6 < due:
                continue
            due += 1 / rate
            ok, frame = capture.retrieve()
            if not ok:
                raise VideoError(f"{path}: frame {n - 1} does not decode")
            yield t, frame
    finally:
        capture.release()


def frames_at(path: Path, times: list[float]) -> list[Image]:
    """The frames nearest to the given seconds, in ascending order of time."""
    info = probe(path)
    wanted = sorted({min(max(round(t * info.fps), 0), info.frames - 1) for t in times})
    capture, found = _open(path), []
    try:
        # Seeking lands on key frames in some files; reading through is always exact.
        for n in range(wanted[-1] + 1):
            if not capture.grab():
                break
            if n in wanted:
                ok, frame = capture.retrieve()
                if ok:
                    found.append(frame)
    finally:
        capture.release()
    if not found:
        raise VideoError(f"{path} has no frame at {times}")
    return found


class Detector:
    """A D-FINE style model: `pixel_values` in, `logits` and `pred_boxes` out."""

    def __init__(self, model: Path, *, floor: float = 0.1, nms: float = 0.7, threads: int = 4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        self._side = int(self._session.get_inputs()[0].shape[-1])
        self.floor, self.nms = floor, nms

    def __call__(self, frame: Image) -> list[Detection]:
        rgb = cv2.cvtColor(cv2.resize(frame, (self._side, self._side)), cv2.COLOR_BGR2RGB)
        pixels = (rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        logits, boxes = self._session.run(["logits", "pred_boxes"], {"pixel_values": pixels})
        height, width = frame.shape[:2]
        return select(logits[0], boxes[0], width, height, floor=self.floor, nms=self.nms)


def select(
    logits: npt.NDArray[np.float32],
    boxes: npt.NDArray[np.float32],
    width: int,
    height: int,
    *,
    floor: float = 0.1,
    nms: float = 0.7,
) -> list[Detection]:
    """One box per vehicle, best first. `boxes` are cx, cy, w, h as shares of the frame.

    Suppression runs across classes: a van seen as both car and truck is one vehicle.
    """
    labels = logits.argmax(1)
    scores = 1 / (1 + np.exp(-logits.max(1).astype(np.float64)))
    order = np.argsort(-scores, kind="stable")
    order = order[scores[order] >= floor]
    corners = np.concatenate([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1)
    area = boxes[:, 2] * boxes[:, 3]
    kept: list[int] = []
    for q in order:
        if kept:
            span = np.minimum(corners[q, 2:], corners[kept, 2:]) - np.maximum(
                corners[q, :2], corners[kept, :2]
            )
            shared = np.clip(span, 0, None).prod(1)
            if (shared / (area[q] + area[kept] - shared) > nms).any():
                continue
        kept.append(int(q))
    scale = np.array([width, height, width, height])
    return [
        Detection(
            box=tuple((boxes[q] * scale).tolist()),
            score=float(scores[q]),
            label=LABELS[labels[q]],
        )
        for q in kept
    ]
