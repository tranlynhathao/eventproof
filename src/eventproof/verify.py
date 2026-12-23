"""A second look at doubtful events by a vision language model.

Whether a path crosses a line is geometry, and the tracker computes it exactly. What it cannot
know is whether the path belongs to one vehicle: when vehicles hide each other, a box can jump
from one to the next and draw a crossing that nobody made. So the model is asked only that. It
sees the vehicle before and after the line, and says whether the two are the same.

The question does not mention the event. Told that a tracker had reported a crossing, the model
agreed, also when the line was drawn where the vehicle never went.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

import cv2
import httpx
import numpy as np

from .config import Line, Verify
from .detector import Image, frames_at, probe
from .runs import Event, Run, RunStore, Trail, Verdict

PROMPT = """\
Two photos from the same street camera, {gap:.1f} seconds apart. Each shows one vehicle in the \
middle. They may be the same vehicle seen twice, or two different vehicles.
Compare the type, the colour, the rider's clothes and helmet, and the load.
Answer with JSON only, each description in at most eight words:
{{"first": "<vehicle in photo 1>", "second": "<vehicle in photo 2>", \
"answer": "same" | "different" | "unclear"}}"""

OUTCOMES = {"same": "confirmed", "different": "rejected", "unclear": "unsure"}
PHOTO = 336  # pixels along the longer side
EDGE = 4  # pixels; a box this close to the edge of the picture is cut off by it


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
            "max_tokens": 160,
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


def in_words(value: object) -> str:
    """A description as text. Models often nest one, such as {"type": "car", "colour": "red"}."""
    if isinstance(value, dict):
        parts = [
            in_words(v) if isinstance(v, dict) else f"{k} {in_words(v)}" for k, v in value.items()
        ]
        return ", ".join(parts)
    if isinstance(value, list):
        return ", ".join(map(in_words, value))
    return str(value)


def parse_answer(text: str) -> tuple[str, str]:
    """The outcome and the reason in a reply. A reply that breaks the format counts as unsure.

    Reasoning models may think aloud first, so the last object with an answer is the one.
    """
    decoder, found = json.JSONDecoder(), {}
    for start in (i for i, c in enumerate(text) if c == "{"):
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if "answer" in value:
            found = value
    outcome = OUTCOMES.get(str(found.get("answer")))
    if outcome is None:
        return "unsure", "the model's reply was not in the requested form"
    first, second = (in_words(found.get(k, "not described"))[:150] for k in ("first", "second"))
    return outcome, f"before: {first}; after: {second}"


def take_photos(
    video: Path, event: Event, trail: Trail, settings: Verify
) -> tuple[list[Image], float]:
    """The vehicle before and after the line, and the seconds between the two photos.

    Empty when the vehicle was followed on one side only: there is nothing to compare.
    """
    before = [p for p in trail if event.t - settings.seconds <= p[0] <= event.t]
    after = [p for p in trail if event.t < p[0] <= event.t + settings.seconds]
    if not before or not after:
        return [], 0
    size = probe(video)

    def whole(point: tuple[float, float, float, float, float]) -> bool:
        """Not cut off by the edge of the picture, where little of a vehicle is left to compare."""
        _, cx, cy, w, h = point
        return (
            min(cx - w / 2, cy - h / 2) > EDGE
            and cx + w / 2 < size.width - EDGE
            and cy + h / 2 < size.height - EDGE
        )

    ends = (
        next(filter(whole, before), before[0]),
        next(filter(whole, reversed(after)), after[-1]),
    )
    photos = []
    for (_, cx, cy, w, h), frame in zip(ends, frames_at(video, [p[0] for p in ends]), strict=True):
        height, width = frame.shape[:2]
        reach = 0.65 * max(w, h)
        x0, y0 = int(max(cx - reach, 0)), int(max(cy - reach, 0))
        x1, y1 = int(min(cx + reach, width)), int(min(cy + reach, height))
        photo = frame[y0:y1, x0:x1]
        scale = PHOTO / max(photo.shape[:2])
        how = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        resized = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=how)
        photos.append(np.asarray(resized, np.uint8))
    return photos, ends[1][0] - ends[0][0]


def draw_context(
    video: Path, event: Event, line: Line, trail: Trail, settings: Verify, duration: float
) -> list[Image]:
    """The event for a person: frames around it, with the line and the followed box drawn in."""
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
    return out


def verify_event(run: Run, event: Event, store: RunStore, model: VisionModel) -> Verdict:
    settings, video = run.config.verify, Path(run.input.path)
    trail = store.trails(run.id).get(event.track, [])
    folder = store.folder(run.id) / "evidence"
    folder.mkdir(exist_ok=True)

    def save(images: Sequence[Image], kind: str) -> list[tuple[str, bytes]]:
        out = []
        for n, image in enumerate(images, 1):
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise VerifierError(f"{kind} {n} of {event.id} does not encode")
            name = f"{event.id}-{kind}-{n}.jpg"
            (folder / name).write_bytes(encoded.tobytes())
            out.append((f"evidence/{name}", encoded.tobytes()))
        return out

    line = run.config.lines[event.line]
    context = save(draw_context(video, event, line, trail, settings, run.input.seconds), "context")
    images, gap = take_photos(video, event, trail, settings)
    photos = save(images, "photo")
    outcome, reason = "unsure", "the vehicle was followed on one side of the line only"
    prompt_tokens = completion_tokens = 0
    began = time.perf_counter()
    if photos:
        text, prompt_tokens, completion_tokens = model.ask(
            PROMPT.format(gap=gap), [data for _, data in photos]
        )
        outcome, reason = parse_answer(text)
    return Verdict.model_validate(
        {
            "outcome": outcome,
            "reason": reason,
            "model": model.name,
            "seconds": round(time.perf_counter() - began, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "evidence": [name for name, _ in photos],
            "context": [name for name, _ in context],
        }
    )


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
