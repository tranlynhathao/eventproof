"""The same detections must give the same events as Traffic Line Counter's JavaScript.

`eval/detections/` holds the detector's output for five street clips at 10 frames a second, and
the events the browser version counts from it. The scores are against a count made by hand.
"""

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from eventproof.config import parse
from eventproof.detector import LABELS
from eventproof.pipeline import find_events
from eventproof.scoring import Expected, Score, compare
from eventproof.tracking import Detection

EVAL = Path(__file__).parent.parent / "eval"
TRUTH = json.loads((EVAL / "truth.json").read_text(encoding="utf-8"))
LINES = json.loads((EVAL / "lines.json").read_text(encoding="utf-8"))
CLIPS = [*TRUTH["tuning"], *TRUTH["final"]]


def replay(clip: str) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    record = json.loads(gzip.decompress((EVAL / "detections" / f"{clip}.json.gz").read_bytes()))
    frames = [
        (f["t"], [Detection((d[0], d[1], d[2], d[3]), d[4], LABELS[d[5]]) for d in f["dets"]])
        for f in record["frames"]
    ]
    events, _ = find_events(frames, parse({"lines": LINES[clip]}))
    return record, {name: [e for e in events if e.line == name] for name in LINES[clip]}


def score(clip: str) -> list[Score]:
    _, events = replay(clip)
    return [
        compare(events[n], [Expected(*e) for e in want["events"]], want["from"], want["until"])
        for n, want in TRUTH[clip].items()
    ]


@pytest.mark.parametrize("clip", CLIPS)
def test_events_equal_the_browser_version(clip: str) -> None:
    record, events = replay(clip)
    for name, unordered in record["events"].items():
        # The browser lists events as they are confirmed, a run by when the wheels met the line.
        want = sorted(unordered, key=lambda e: float(e["t"]))
        got = [(e.track, e.label, e.direction) for e in events[name]]
        assert got == [(w["id"], w["label"], w["direction"]) for w in want]
        assert [e.t for e in events[name]] == pytest.approx([w["t"] for w in want], abs=1e-3)


@pytest.mark.parametrize(
    ("clips", "matched", "missed", "extra"),
    [("tuning", 31, 1, 0), ("final", 42, 8, 8)],
)
def test_counts_against_the_hand_count(clips: str, matched: int, missed: int, extra: int) -> None:
    scores = [s for clip in TRUTH[clips] for s in score(clip)]
    assert (
        sum(len(s.matched) for s in scores),
        sum(len(s.missed) for s in scores),
        sum(len(s.extra) for s in scores),
    ) == (matched, missed, extra)
