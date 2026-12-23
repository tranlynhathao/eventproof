"""Records of what was run, so that a person or an agent can check or repeat it.

runs/<id>/run.json      settings, input, events, verdicts, timings
runs/<id>/tracks.json   the path of every counted vehicle
runs/<id>/evidence/     the frames a verdict was based on
"""

from __future__ import annotations

import json
import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import Config

Trail = list[tuple[float, float, float, float, float]]
"""Seconds, then the box: cx, cy, width, height in pixels."""

_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")


class RunNotFoundError(LookupError):
    pass


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Verdict(Record):
    outcome: Literal["confirmed", "rejected", "unsure"]
    reason: str
    model: str
    seconds: float = Field(description="Time the model took to answer")
    prompt_tokens: int = 0
    completion_tokens: int = 0
    evidence: list[str] = Field(description="Photos the model compared, relative to the run")
    context: list[str] = Field(default=[], description="Frames of the event, for people")


class Event(Record):
    id: str
    t: float = Field(description="Seconds into the video")
    line: str
    label: str
    direction: Literal["forward", "backward"]
    track: int
    box: tuple[float, float, float, float]
    certainty: float
    hits: int
    doubts: list[str] = Field(default=[], description="Why the event deserves a second look")
    verdict: Verdict | None = None

    @property
    def counted(self) -> bool:
        """An event stands unless a check rejected it."""
        return self.verdict is None or self.verdict.outcome != "rejected"


class Input(Record):
    path: str
    sha256: str
    seconds: float
    fps: float
    width: int
    height: int


class Run(Record):
    id: str
    created: datetime
    version: str
    input: Input
    config: Config
    detector_sha256: str
    frames: int = Field(description="Frames examined")
    elapsed: float = Field(description="Seconds spent on detection, tracking and counting")
    events: list[Event]

    def totals(self) -> dict[str, dict[str, dict[str, int]]]:
        """Standing events per line, direction and class."""
        out: dict[str, dict[str, dict[str, int]]] = {
            line: {"forward": {}, "backward": {}} for line in self.config.lines
        }
        for e in self.events:
            if e.counted:
                bucket = out[e.line][e.direction]
                bucket[e.label] = bucket.get(e.label, 0) + 1
        return out


class RunStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def new_id(now: datetime | None = None) -> str:
        return f"{now or datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"

    def folder(self, run_id: str) -> Path:
        # Ids reach this from agents: anything but an id could point outside the store.
        if not _ID.fullmatch(run_id):
            raise RunNotFoundError(f"{run_id!r} is not a run id")
        return self.root / run_id

    def save(self, run: Run, trails: dict[int, Trail] | None = None) -> None:
        folder = self.folder(run.id)
        folder.mkdir(parents=True, exist_ok=True)
        if trails is not None:
            _write(folder / "tracks.json", json.dumps(trails, separators=(",", ":")))
        _write(folder / "run.json", run.model_dump_json(indent=2))

    def load(self, run_id: str) -> Run:
        path = self.folder(run_id) / "run.json"
        if not path.is_file():
            raise RunNotFoundError(f"no run {run_id} in {self.root}")
        return Run.model_validate_json(path.read_text(encoding="utf-8"))

    def trails(self, run_id: str) -> dict[int, Trail]:
        raw = json.loads((self.folder(run_id) / "tracks.json").read_text(encoding="utf-8"))
        return {int(k): v for k, v in raw.items()}

    def list(self) -> list[Run]:
        """Every run, newest first."""
        if not self.root.is_dir():
            return []
        ids = sorted((p.name for p in self.root.iterdir() if _ID.fullmatch(p.name)), reverse=True)
        return [self.load(i) for i in ids if (self.root / i / "run.json").is_file()]


def _write(path: Path, text: str) -> None:
    """Replace the file in one step: a reader never sees half a record."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
