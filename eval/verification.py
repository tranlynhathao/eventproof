"""What the model's recorded answers do to the counts. Run: uv run python eval/verification.py"""

import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median

from eventproof.config import parse
from eventproof.detector import LABELS
from eventproof.pipeline import find_events
from eventproof.scoring import Expected, compare
from eventproof.tracking import Detection
from eventproof.verify import parse_answer

EVAL = Path(__file__).parent


def read(name: str) -> dict:
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def counts(clips: list[str], rejected: set[tuple[str, str]], doubted_only: bool) -> Counter:
    """Right, extra and missed vehicles when the rejected events are left out."""
    truth, lines, total = read("truth.json"), read("lines.json"), Counter()
    for clip in clips:
        record = json.loads(gzip.decompress((EVAL / f"detections/{clip}.json.gz").read_bytes()))
        frames = [
            (f["t"], [Detection(tuple(d[:4]), d[4], LABELS[d[5]]) for d in f["dets"]])
            for f in record["frames"]
        ]
        events, _ = find_events(frames, parse({"lines": lines[clip]}))
        kept = [
            e for e in events if (clip, e.id) not in rejected or (doubted_only and not e.doubts)
        ]
        for name, want in truth[clip].items():
            expected = [Expected(*e) for e in want["events"]]
            on_line = [e for e in kept if e.line == name]
            score = compare(on_line, expected, want["from"], want["until"])
            total["right"] += len(score.matched)
            total["extra"] += len(score.extra)
            total["missed"] += len(score.missed)
    return total


def main() -> None:
    record, truth = read("cosmos-reason2-2b.json"), read("truth.json")
    answers = [a | {"outcome": parse_answer(a["text"])[0]} for a in record["answers"]]
    rejected = {
        (a["clip"], a["event"])
        for a in answers
        if a["kind"] == "event" and a["outcome"] == "rejected"
    }
    for part in ("tuning", "final"):
        for name, gone, doubted_only in (
            ("counter alone", set(), False),
            ("without rejected doubtful events", rejected, True),
            ("without any rejected event", rejected, False),
        ):
            n = counts(truth[part], gone, doubted_only)
            f1 = 2 * n["right"] / (2 * n["right"] + n["extra"] + n["missed"])
            print(f"{part:7} {name:33} {dict(n)} F1 {f1:.3f}")
    known = Counter(a["outcome"] for a in answers if a["kind"] == "known-different")
    print("two different vehicles:", dict(known))
    print("seconds per question:", median(a["seconds"] for a in answers))


if __name__ == "__main__":
    main()
