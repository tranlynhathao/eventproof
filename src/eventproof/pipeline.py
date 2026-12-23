"""From a video and a configuration to a saved run."""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .config import Config, ConfigError
from .crossings import LineCounter
from .detector import Detector, probe, sample
from .runs import Event, Input, Run, RunStore, Trail
from .tracking import Detection, Tracker
from .verify import find_doubts


def find_events(
    frames: Iterable[tuple[float, list[Detection]]], config: Config
) -> tuple[list[Event], dict[int, Trail]]:
    """Track and count. Returns the events in order of time and the counted vehicles' paths."""
    tracker = Tracker()
    counters = {name: LineCounter(line.a, line.b) for name, line in config.lines.items()}
    trails: dict[int, Trail] = defaultdict(list)
    for t, detections in frames:
        tracks = tracker.update(detections, t)
        for track in tracks:
            cx, cy, w, h = (round(v, 1) for v in track.box)
            trails[track.id].append((round(t, 3), cx, cy, w, h))
        for counter in counters.values():
            counter.update(tracks, t)
    found = sorted(
        ((name, c) for name, counter in counters.items() for c in counter.events),
        key=lambda pair: pair[1].t,
    )
    events = [
        Event(
            id=f"e{n}",
            t=round(c.t, 3),
            line=name,
            label=c.label,
            direction=c.direction,
            track=c.track,
            box=c.box,
            certainty=round(c.certainty, 3),
            hits=c.hits,
        )
        for n, (name, c) in enumerate(found, 1)
    ]
    find_doubts(events, config.verify)
    return events, {k: trails[k] for k in sorted({e.track for e in events})}


def count(
    video: Path,
    config: Config,
    store: RunStore,
    *,
    progress: Callable[[float], None] = lambda _: None,
) -> Run:
    """Count the vehicles in a video and save the run. `progress` gets the share done."""
    if not config.lines:
        raise ConfigError("lines: draw at least one to count on")
    info = probe(video)
    for name, line in config.lines.items():
        for x, y in (line.a, line.b):
            if x > info.width or y > info.height:
                raise ConfigError(
                    f"line {name!r} ends at ({x:g}, {y:g}), outside the "
                    f"{info.width}x{info.height} video"
                )
    if not config.detector.is_file():
        raise ConfigError(f"detector {config.detector} does not exist; run `eventproof fetch`")
    detect = Detector(config.detector)
    began, frames = time.perf_counter(), 0

    def detections() -> Iterable[tuple[float, list[Detection]]]:
        nonlocal frames
        for t, frame in sample(video, config.rate):
            frames += 1
            yield t, detect(frame)
            progress(min(t / info.seconds, 1))

    events, trails = find_events(detections(), config)
    run = Run(
        id=store.new_id(),
        created=datetime.now(UTC),
        version=version("eventproof"),
        input=Input(
            path=str(video.resolve()),
            sha256=sha256(video),
            seconds=round(info.seconds, 3),
            fps=info.fps,
            width=info.width,
            height=info.height,
        ),
        config=config,
        detector_sha256=sha256(config.detector),
        frames=frames,
        elapsed=round(time.perf_counter() - began, 3),
        events=events,
    )
    store.save(run, trails)
    return run


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
