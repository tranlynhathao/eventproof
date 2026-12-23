"""Multi-object tracking in the ByteTrack style, with time in seconds instead of frames.

A port of the tracker behind the Traffic Line Counter page; `tests/test_parity.py` holds
the two to the same output. Limits are in seconds because videos are sampled at any rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

FPS = 30  # ByteTrack publishes its noise values per frame, at about 30 fps
POSITION_NOISE = 1 / 20
VELOCITY_NOISE = FPS / 160

Box = tuple[float, float, float, float]  # cx, cy, width, height in pixels


@dataclass(frozen=True, slots=True)
class Detection:
    box: Box
    score: float
    label: str


@dataclass(frozen=True, slots=True)
class TrackerSettings:
    high: float = 0.45
    """Detections above this may start or continue a track."""
    low: float = 0.1
    """Weaker ones may only continue a track, which keeps half-hidden vehicles."""
    min_iou: float = 0.2
    min_iou_low: float = 0.4
    buffer: float = 0.3
    """Boxes grow by this share before matching; small, fast motorbikes need it."""
    min_hits: int = 3
    max_lost: float = 1.0
    """Seconds a track survives without a detection."""


def buffered_iou(a: Sequence[float], b: Sequence[float], buffer: float = 0.0) -> float:
    """IoU of two boxes after growing both by `buffer` on every side."""
    grow = 1 + 2 * buffer
    aw, ah, bw, bh = a[2] * grow, a[3] * grow, b[2] * grow, b[3] * grow
    w = min(a[0] + aw / 2, b[0] + bw / 2) - max(a[0] - aw / 2, b[0] - bw / 2)
    h = min(a[1] + ah / 2, b[1] + bh / 2) - max(a[1] - ah / 2, b[1] - bh / 2)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (aw * ah + bw * bh - w * h)


@dataclass(slots=True)
class Track:
    """One vehicle: a constant-velocity Kalman filter per box coordinate, and class votes."""

    id: int
    box: list[float]
    seen: float
    velocity: list[float] = field(default_factory=lambda: [0.0] * 4)
    covariance: list[tuple[float, float, float]] = field(default_factory=list)
    votes: dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    hits: int = 0
    confirmed: bool = False

    @classmethod
    def start(cls, id: int, detection: Detection, t: float) -> Track:
        track = cls(id=id, box=list(detection.box), seen=t)
        size = detection.box[3]
        spread = ((2 * POSITION_NOISE * size) ** 2, 0.0, (10 * VELOCITY_NOISE * size) ** 2)
        track.covariance = [spread] * 4
        track._accept(detection, t)
        return track

    @property
    def label(self) -> str:
        """The class with the most summed confidence: one bad frame cannot rename a vehicle."""
        return max(self.votes, key=self.votes.__getitem__)

    @property
    def certainty(self) -> float:
        """Share of the votes that agree with the label."""
        return self.votes[self.label] / sum(self.votes.values())

    def predict(self, dt: float) -> None:
        size, steps = self.box[3], dt * FPS
        noise = (POSITION_NOISE * size) ** 2 * steps
        drift = (VELOCITY_NOISE * size) ** 2 * steps
        for i, (a, b, c) in enumerate(self.covariance):
            # Size is not extrapolated: a half-hidden vehicle would keep shrinking.
            move = dt if i < 2 else 0.0
            self.box[i] += self.velocity[i] * move
            self.covariance[i] = (
                a + 2 * move * b + move * move * c + noise,
                b + move * c,
                c + drift,
            )

    def correct(self, detection: Detection, t: float) -> None:
        noise = (POSITION_NOISE * self.box[3]) ** 2
        for i, (a, b, c) in enumerate(self.covariance):
            k0, k1 = a / (a + noise), b / (a + noise)
            gap = detection.box[i] - self.box[i]
            self.box[i] += k0 * gap
            self.velocity[i] += k1 * gap
            self.covariance[i] = ((1 - k0) * a, (1 - k0) * b, c - k1 * b)
        self._accept(detection, t)

    def _accept(self, detection: Detection, t: float) -> None:
        self.votes[detection.label] = self.votes.get(detection.label, 0.0) + detection.score
        self.score = detection.score
        self.hits += 1
        self.seen = t


class Tracker:
    """Links detections over time. Feed it every sampled frame in order."""

    def __init__(self, settings: TrackerSettings | None = None) -> None:
        self.settings = settings or TrackerSettings()
        self.tracks: list[Track] = []
        self._next_id = 1
        self._time: float | None = None

    def update(self, detections: Sequence[Detection], t: float) -> list[Track]:
        """Advance to time `t` in seconds; return the confirmed tracks seen in this frame."""
        if self._time is not None and t < self._time:
            raise ValueError(f"frames must be in order: {t} s after {self._time} s")
        dt = 0.0 if self._time is None else t - self._time
        self._time = t
        s = self.settings
        for track in self.tracks:
            track.predict(dt)

        strong = [d for d in detections if d.score >= s.high]
        weak = [d for d in detections if s.low <= d.score < s.high]
        unmatched, new = self._match(self.tracks, strong, s.min_iou, t)
        # A weak box may continue a track that was just seen, never revive an old one.
        recent = [k for k in unmatched if k.confirmed and t - k.seen <= dt * 1.5 + 1e-6]
        self._match(recent, weak, s.min_iou_low, t)

        for detection in new:
            self.tracks.append(Track.start(self._next_id, detection, t))
            self._next_id += 1
        for track in self.tracks:
            track.confirmed = track.confirmed or track.hits >= s.min_hits
        self.tracks = [
            k for k in self.tracks if (t - k.seen <= s.max_lost if k.confirmed else k.seen == t)
        ]
        return [k for k in self.tracks if k.confirmed and k.seen == t]

    def _match(
        self, tracks: list[Track], detections: list[Detection], min_iou: float, t: float
    ) -> tuple[list[Track], list[Detection]]:
        """Pair tracks with detections; return the tracks and the detections left over."""
        if not tracks or not detections:
            return tracks, detections
        buffer = self.settings.buffer
        iou = np.array([[buffered_iou(k.box, d.box, buffer) for d in detections] for k in tracks])
        rows, columns = linear_sum_assignment(np.where(iou >= min_iou, 1 - iou, 2.0))
        pairs = {i: j for i, j in zip(rows, columns, strict=True) if iou[i, j] >= min_iou}
        for i, j in pairs.items():
            tracks[i].correct(detections[j], t)
        used = set(pairs.values())
        return (
            [k for i, k in enumerate(tracks) if i not in pairs],
            [d for j, d in enumerate(detections) if j not in used],
        )
