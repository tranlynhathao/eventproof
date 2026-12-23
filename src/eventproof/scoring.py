"""Compares events with a reference count, one vehicle at a time.

A missed vehicle and a false one do not cancel out here, as they would in a plain total.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

TOLERANCE = 0.7  # seconds between a hand-noted crossing and an automatic one


class Event(Protocol):
    @property
    def t(self) -> float: ...
    @property
    def label(self) -> str: ...
    @property
    def direction(self) -> str: ...


@dataclass(frozen=True, slots=True)
class Expected:
    t: float
    label: str
    direction: str


@dataclass(frozen=True, slots=True)
class Score:
    matched: list[tuple[int, int]]
    """Pairs of (index of the reference crossing, index of the event)."""
    missed: list[int]
    """Reference crossings without an event."""
    extra: list[int]
    """Events without a reference crossing."""
    right_label: int

    @property
    def precision(self) -> float:
        return len(self.matched) / max(len(self.matched) + len(self.extra), 1)

    @property
    def recall(self) -> float:
        return len(self.matched) / max(len(self.matched) + len(self.missed), 1)

    @property
    def f1(self) -> float:
        total = 2 * len(self.matched) + len(self.extra) + len(self.missed)
        return 2 * len(self.matched) / max(total, 1)


def compare(events: Sequence[Event], truth: Sequence[Expected], start: float, end: float) -> Score:
    """Match events between `start` and `end` seconds one to one with the reference."""
    inside = [i for i, e in enumerate(events) if start <= e.t <= end]
    impossible = 1e3
    cost = np.full((len(truth), len(inside)), impossible)
    for row, want in enumerate(truth):
        for column, i in enumerate(inside):
            gap = abs(events[i].t - want.t)
            if events[i].direction == want.direction and gap <= TOLERANCE:
                # Of two close vehicles, take the one of the same class.
                cost[row, column] = gap + (0 if events[i].label == want.label else TOLERANCE)
    rows, columns = linear_sum_assignment(cost)
    matched = [
        (int(r), inside[c]) for r, c in zip(rows, columns, strict=True) if cost[r, c] < impossible
    ]
    seen, used = {r for r, _ in matched}, {i for _, i in matched}
    return Score(
        matched=matched,
        missed=[r for r in range(len(truth)) if r not in seen],
        extra=[i for i in inside if i not in used],
        right_label=sum(events[i].label == truth[r].label for r, i in matched),
    )
