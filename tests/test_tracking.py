import random

import numpy as np
import pytest

from eventproof.crossings import LineCounter, segments_meet
from eventproof.detector import LABELS, select
from eventproof.scoring import Expected, compare
from eventproof.tracking import Detection, Tracker, buffered_iou

LINE = ((0.0, 300.0), (1000.0, 300.0))


def bike(x: float, y: float, score: float = 0.9, label: str = "two-wheeler") -> Detection:
    return Detection((x, y, 40, 80), score, label)


def count(frames: list[tuple[float, list[Detection]]]) -> tuple[set[int], LineCounter]:
    tracker, counter, ids = Tracker(), LineCounter(*LINE), set()
    for t, detections in frames:
        tracks = tracker.update(detections, t)
        ids |= {k.id for k in tracks}
        counter.update(tracks, t)
    return ids, counter


def test_buffer_links_small_boxes_that_no_longer_overlap() -> None:
    a, b = (0, 0, 10, 10), (12, 0, 10, 10)
    assert buffered_iou(a, b) == 0
    assert buffered_iou(a, b, 0.3) > 0.1
    assert buffered_iou(a, a) == 1


def test_one_vehicle_is_counted_once() -> None:
    ids, counter = count([(i / 20, [bike(500, 100 + i * 10)]) for i in range(40)])
    assert len(ids) == 1
    assert [(e.label, e.direction) for e in counter.events] == [("two-wheeler", "forward")]
    # The bottom of the box, 40 px below its centre, meets y = 300 at frame 16.
    assert counter.events[0].t == pytest.approx(0.8, abs=0.05)


def test_dropped_frames_do_not_change_the_count() -> None:
    frames = [(i / 30, [bike(500, 100 + i * 6)]) for i in range(70)]
    for seed in range(50):
        keep = random.Random(seed)
        ids, counter = count([f for f in frames if keep.random() < 0.5])
        assert (len(ids), len(counter.events)) == (1, 1), f"seed {seed}"


def test_a_box_trembling_on_the_line_is_not_counted() -> None:
    wobble = random.Random(1)
    _, counter = count([(i / 20, [bike(500, 260 + wobble.uniform(-9, 9))]) for i in range(200)])
    assert counter.events == []


def test_passing_beside_the_line_is_not_a_crossing() -> None:
    assert not segments_meet((1100, 200), (1100, 400), *LINE)
    _, counter = count([(i / 20, [bike(1200, 100 + i * 10)]) for i in range(40)])
    assert counter.events == []


def test_frames_out_of_order_are_refused() -> None:
    tracker = Tracker()
    tracker.update([], 1.0)
    with pytest.raises(ValueError, match="in order"):
        tracker.update([], 0.5)


def test_a_vehicle_seen_as_two_classes_stays_one() -> None:
    logits = np.full((3, len(LABELS)), -9.0, np.float32)
    logits[0, LABELS.index("car")] = 2
    logits[1, LABELS.index("truck")] = 1
    logits[2, LABELS.index("bus")] = 0
    boxes = np.array(
        [[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.21], [0.1, 0.1, 0.1, 0.1]], np.float32
    )
    found = select(logits, boxes, 1000, 500)
    assert [d.label for d in found] == ["car", "bus"]
    assert found[0].box == pytest.approx((500, 250, 200, 100))


def test_a_miss_and_a_false_event_do_not_cancel_out() -> None:
    truth = [Expected(1, "car", "forward"), Expected(5, "car", "forward")]
    events = [Expected(1.2, "truck", "forward"), Expected(3, "car", "forward")]
    score = compare(events, truth, 0, 10)
    assert (score.matched, score.missed, score.extra) == ([(0, 0)], [1], [1])
    assert score.right_label == 0
    assert score.f1 == 0.5
