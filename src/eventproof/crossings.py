"""Turns tracks into events: a vehicle crossed a line, in a direction, at a time."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .tracking import Box, Track

Point = tuple[float, float]
Direction = Literal["forward", "backward"]


@dataclass(frozen=True, slots=True)
class Crossing:
    t: float
    track: int
    label: str
    direction: Direction
    box: Box
    """Where the vehicle was when it was counted: cx, cy, width, height in pixels."""
    certainty: float
    """Share of the track's class votes that agree with the label."""
    hits: int
    """Frames in which the vehicle had been detected by then."""


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_meet(p: Point, q: Point, a: Point, b: Point) -> bool:
    """True when segment p-q meets segment a-b."""
    return _cross(a, b, p) * _cross(a, b, q) <= 0 and _cross(p, q, a) * _cross(p, q, b) <= 0


class LineCounter:
    """Counts each track once per direction when it crosses the segment a-b.

    A crossing counts once the vehicle has cleared the line by `margin` box heights, since a
    box that trembles on the line would otherwise be counted again and again. The time noted
    is still the moment it touched the line.
    """

    def __init__(self, a: Point, b: Point, margin: float = 0.15) -> None:
        self.a, self.b, self.margin = a, b, margin
        self.events: list[Crossing] = []
        self._length = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
        self._settled: dict[int, tuple[bool, Point]] = {}  # last point clearly on one side
        self._latest: dict[int, tuple[float, Point]] = {}
        self._touched: dict[int, float] = {}
        self._counted: set[tuple[int, Direction]] = set()

    def update(self, tracks: Iterable[Track], t: float) -> list[Crossing]:
        """Call once per frame; returns the crossings completed in it."""
        fresh = []
        for track in tracks:
            cx, cy, w, h = track.box
            point = (cx, cy + h / 2)  # where the vehicle touches the road
            side = _cross(self.a, self.b, point)
            before = self._latest.get(track.id)
            self._latest[track.id] = (t, point)
            if before:
                was = _cross(self.a, self.b, before[1])
                if was * side < 0:
                    self._touched[track.id] = before[0] + (t - before[0]) * was / (was - side)
            if abs(side) / self._length < self.margin * h:
                continue
            last = self._settled.get(track.id)
            self._settled[track.id] = (side > 0, point)
            if last is None or last[0] == (side > 0):
                continue
            if not segments_meet(last[1], point, self.a, self.b):
                continue  # passed beside the line
            direction: Direction = "forward" if side > 0 else "backward"
            if (track.id, direction) in self._counted:
                continue
            self._counted.add((track.id, direction))
            fresh.append(
                Crossing(
                    t=self._touched.get(track.id, t),
                    track=track.id,
                    label=track.label,
                    direction=direction,
                    box=(cx, cy, w, h),
                    certainty=track.certainty,
                    hits=track.hits,
                )
            )
        self.events += fresh
        return fresh
