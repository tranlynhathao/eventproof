"""Builds the demo page: the counts, the photos the model compared and its recorded answers.

Run: uv run python demo/build.py <folder with the clips> <output folder>
"""

import asyncio
import gzip
import json
import shutil
import sys
from pathlib import Path

import cv2
from mcp import Client

from eventproof.config import Config, parse
from eventproof.detector import LABELS, probe
from eventproof.pipeline import find_events
from eventproof.runs import RunStore
from eventproof.scoring import Expected, compare
from eventproof.server import build as build_server
from eventproof.tracking import Detection
from eventproof.verify import parse_answer, take_photos

PAGE = Path(__file__).parent
EVAL = PAGE.parent / "eval"
NAMES = {
    "13275193": "Busy crossing",
    "13275194": "Left turn, rush hour",
    "31934337": "Avenue, night",
    "39119259": "Roundabout, day",
    "36135626": "Junction, night",
}


def read(name: str) -> dict:
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def build(clip: str, video: Path, out: Path) -> dict:
    lines, truth = read("lines.json")[clip], read("truth.json")
    answers = {
        a["event"]: a
        for a in read("cosmos-reason2-2b.json")["answers"]
        if a["clip"] == clip and a["kind"] == "event"
    }
    config = parse({"lines": lines})
    record = json.loads(gzip.decompress((EVAL / f"detections/{clip}.json.gz").read_bytes()))
    frames = [
        (f["t"], [Detection(tuple(d[:4]), d[4], LABELS[d[5]]) for d in f["dets"]])
        for f in record["frames"]
    ]
    events, trails = find_events(frames, config)
    right, scored, missed = set(), set(), []
    for name, want in truth[clip].items():
        on_line = [e for e in events if e.line == name]
        expected = [Expected(*e) for e in want["events"]]
        score = compare(on_line, expected, want["from"], want["until"])
        right |= {on_line[i].id for _, i in score.matched}
        scored |= {on_line[i].id for i in [i for _, i in score.matched] + score.extra}
        missed += [
            {"line": name, "t": expected[i].t, "label": expected[i].label} for i in score.missed
        ]
    photos = out / "photos" / clip
    photos.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in events:
        row = {
            "id": e.id,
            "t": e.t,
            "line": e.line,
            "label": e.label,
            "direction": e.direction,
            "track": e.track,
            "doubts": e.doubts,
            "real": (e.id in right) if e.id in scored else None,
        }
        # The tool asks about doubtful events only; the measurement asked about all of them.
        if e.doubts and (answer := answers.get(e.id)):
            outcome, reason = parse_answer(answer["text"])
            row |= {"outcome": outcome, "reason": reason, "seconds": answer["seconds"]}
            # The measurement compared the first and the last sight of the vehicle.
            near = [p for p in trails[e.track] if abs(p[0] - e.t) <= config.verify.seconds]
            pair, row["gap"] = take_photos(video, e, [near[0], near[-1]], config.verify)
            for side, photo in zip(("before", "after"), pair, strict=True):
                jpeg = [cv2.IMWRITE_JPEG_QUALITY, 82]
                cv2.imwrite(str(photos / f"{e.id}-{side}.jpg"), photo, jpeg)
        rows.append(row)
    size = probe(video)
    return {
        "clip": clip,
        "name": NAMES[clip],
        "part": "tuning" if clip in truth["tuning"] else "final",
        "size": [size.width, size.height],
        "seconds": round(size.seconds, 2),
        "lines": lines,
        "events": rows,
        "missed": missed,
        "trails": {str(k): [[round(v, 1) for v in p] for p in t] for k, t in trails.items()},
    }


async def tools(clips: Path, out: Path) -> list[dict]:
    server = build_server(clips, RunStore(out), Config())
    async with Client(server) as agent:
        listed = (await agent.list_tools()).tools
    return [{"name": t.name, "does": (t.description or "").split("\n")[0]} for t in listed]


def main(clips: Path, out: Path) -> None:
    for name in ("index.html", "app.js", "app.css"):
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(PAGE / name, out)
    shutil.copytree(PAGE / "fonts", out / "fonts", dirs_exist_ok=True)
    (out / "clips").mkdir(exist_ok=True)
    runs = []
    for clip in NAMES:
        for kind in ("mp4", "jpg"):
            shutil.copy(clips / f"{clip}.{kind}", out / "clips")
        runs.append(build(clip, clips / f"{clip}.mp4", out))
        print(clip, len(runs[-1]["events"]), "events")
    recorded = {k: v for k, v in read("cosmos-reason2-2b.json").items() if k != "answers"}
    data = {"runs": runs, "model": recorded, "tools": asyncio.run(tools(clips, out / "runs"))}
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
