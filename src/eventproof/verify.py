"""A second look at doubtful events by a vision language model.

The detector is fast and sees every frame, but it miscounts when vehicles hide each other.
A vision language model is slow, so it is only shown the events that look doubtful: the
frames around the crossing, with the line and the vehicle in question drawn in.
"""

from __future__ import annotations

import base64
import json
import re
import time
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

import cv2
import httpx
import numpy as np

from .config import Line, Verify
from .detector import Image, frames_at
from .runs import Event, Run, RunStore, Trail, Verdict

PROMPT = """\
These {count} frames are {seconds:.1f} seconds of a fixed street camera, in order of time.
A yellow line is drawn across the road. A tracker reports that the vehicle in the red box, \
a {label}, crossed the yellow line {motion}.

Follow the vehicle in the red box through the frames. Judge only that vehicle:
- "crossed": it is one real vehicle and its wheels pass from one side of the line to the other.
- "not_crossed": it stays on one side, or the box jumps from one vehicle to another, or there \
is no vehicle in it.
- "unclear": it is hidden too much to tell.

Answer with JSON only: {{"answer": "crossed" | "not_crossed" | "unclear", \
"reason": "<one short sentence about what you see>"}}"""

OUTCOMES = {"crossed": "confirmed", "not_crossed": "rejected", "unclear": "unsure"}


class VerifierError(RuntimeError):
    """The model could not be asked. The event keeps its old state and can be tried again."""


class VisionModel(Protocol):
    name: str

    def ask(self, prompt: str, frames: Sequence[bytes]) -> tuple[str, int, int]:
        """Return the reply, the prompt tokens and the completion tokens."""
        ...


class ChatModel:
    """Any server with the OpenAI chat API, such as `vllm serve nvidia/Cosmos-Reason2-2B`."""

    def __init__(self, settings: Verify, client: httpx.Client | None = None) -> None:
        self.name = settings.model
        self._url = settings.endpoint.rstrip("/") + "/chat/completions"
        self._client = client or httpx.Client(timeout=settings.timeout)

    def ask(self, prompt: str, frames: Sequence[bytes]) -> tuple[str, int, int]:
        images = [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f).decode()},
            }
            for f in frames
        ]
        body = {
            "model": self.name,
            "messages": [{"role": "user", "content": [*images, {"type": "text", "text": prompt}]}],
            "temperature": 0,
            "max_tokens": 300,
        }
        try:
            response = self._client.post(self._url, json=body)
            response.raise_for_status()
            reply = response.json()
            text = reply["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise VerifierError(f"{self._url}: {type(e).__name__}: {e}") from e
        usage = reply.get("usage") or {}
        return text or "", usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


def find_doubts(events: Sequence[Event], settings: Verify) -> None:
    """Note on each event why it deserves a second look, if it does."""
    for e in events:
        e.doubts = []
        if e.certainty < settings.max_certainty:
            e.doubts.append(f"class votes agree only {e.certainty:.0%}")
        if e.hits < settings.min_hits:
            e.doubts.append(f"seen in only {e.hits} frames")
    ordered = sorted(events, key=lambda e: (e.line, e.t))
    for first, second in pairwise(ordered):
        gap = second.t - first.t
        if first.line == second.line and gap < settings.max_gap:
            first.doubts.append(f"{gap:.2f} s before {second.id}")
            second.doubts.append(f"{gap:.2f} s after {first.id}")


def parse_answer(text: str) -> tuple[str, str]:
    """The outcome and the reason in a reply. A reply that breaks the format counts as unsure.

    Reasoning models may think aloud first, so the last JSON object is the answer.
    """
    for found in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            answer = json.loads(found)
        except ValueError:
            continue
        outcome = OUTCOMES.get(str(answer.get("answer")))
        if outcome:
            return outcome, str(answer.get("reason", "")).strip()[:300]
    return "unsure", "the model's reply was not in the requested form"


def draw_evidence(
    video: Path, event: Event, line: Line, trail: Trail, settings: Verify, duration: float
) -> tuple[list[Image], float]:
    """Frames around the event, cropped to the vehicle's path, with line and vehicle drawn."""
    start = max(event.t - settings.seconds, 0)
    end = min(event.t + settings.seconds, duration)
    times = np.linspace(start, end, settings.frames).tolist()
    frames = frames_at(video, times)
    height, width = frames[0].shape[:2]
    near = [p for p in trail if start - 0.5 <= p[0] <= end + 0.5] or [(event.t, *event.box)]
    path = np.array(near)
    half = path[:, 3:5].max(0)  # room for one more vehicle on every side of the path
    low = (path[:, 1:3] - path[:, 3:5] / 2).min(0) - half
    high = (path[:, 1:3] + path[:, 3:5] / 2).max(0) + half
    x0, y0 = np.maximum(low, 0).astype(int)
    x1, y1 = np.minimum(high, [width, height]).astype(int)
    out = []
    for t, frame in zip(times, frames, strict=False):
        shown = frame.copy()
        a, b = (tuple(round(v) for v in end) for end in (line.a, line.b))
        cv2.line(shown, a, b, (0, 230, 255), 3, cv2.LINE_AA)
        at = path[np.abs(path[:, 0] - t).argmin()]
        if abs(at[0] - t) <= 0.15:
            _, cx, cy, w, h = at
            corner = (round(cx - w / 2), round(cy - h / 2))
            cv2.rectangle(shown, corner, (round(cx + w / 2), round(cy + h / 2)), (40, 40, 255), 2)
        out.append(shown[y0:y1, x0:x1])
    return out, end - start


def verify_event(run: Run, event: Event, store: RunStore, model: VisionModel) -> Verdict:
    settings, folder = run.config.verify, store.folder(run.id)
    line = run.config.lines[event.line]
    trail = store.trails(run.id).get(event.track, [])
    frames, seconds = draw_evidence(
        Path(run.input.path), event, line, trail, settings, run.input.seconds
    )
    (folder / "evidence").mkdir(exist_ok=True)
    names, images = [], []
    for n, frame in enumerate(frames, 1):
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise VerifierError(f"frame {n} of {event.id} does not encode")
        names.append(f"evidence/{event.id}-{n:02d}.jpg")
        images.append(encoded.tobytes())
        (folder / names[-1]).write_bytes(images[-1])
    prompt = PROMPT.format(
        count=len(images), seconds=seconds, label=event.label, motion=_motion(line, event)
    )
    began = time.perf_counter()
    text, prompt_tokens, completion_tokens = model.ask(prompt, images)
    outcome, reason = parse_answer(text)
    return Verdict.model_validate(
        {
            "outcome": outcome,
            "reason": reason,
            "model": model.name,
            "seconds": round(time.perf_counter() - began, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "evidence": names,
        }
    )


def _motion(line: Line, event: Event) -> str:
    """The direction in words: "forward" means nothing to someone looking at the picture."""
    dx, dy = line.b[0] - line.a[0], line.b[1] - line.a[1]
    sign = 1 if event.direction == "forward" else -1
    x, y = -dy * sign, dx * sign  # the normal that points to the side it moves to
    if abs(x) > abs(y):
        return "from left to right" if x > 0 else "from right to left"
    return "moving down the picture" if y > 0 else "moving up the picture"


def verify_run(
    run: Run, store: RunStore, model: VisionModel, *, only: Sequence[str] = ()
) -> dict[str, Any]:
    """Check the doubtful events of a run, or the ones named in `only`, and save each verdict.

    Saving after every answer keeps finished work when the server goes away half-way.
    """
    known: dict[str, Event] = {e.id: e for e in run.events}
    if unknown := [i for i in only if i not in known]:
        raise LookupError(f"run {run.id} has no event {', '.join(unknown)}")
    wanted = [known[i] for i in only] or [e for e in run.events if e.doubts and not e.verdict]
    for event in wanted:
        event.verdict = verify_event(run, event, store, model)
        store.save(run)
    outcomes = [e.verdict.outcome for e in wanted if e.verdict]
    return {"checked": len(wanted), **{o: outcomes.count(o) for o in dict.fromkeys(outcomes)}}
