"""Configuration, run records, verification and the MCP server, on a small synthetic video."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from mcp import Client, StdioServerParameters
from typer.testing import CliRunner

from eventproof import pipeline
from eventproof.cli import app
from eventproof.config import Config, ConfigError, Verify, parse
from eventproof.runs import Run, RunNotFoundError, RunStore
from eventproof.server import build
from eventproof.tracking import Detection
from eventproof.verify import ChatModel, VerifierError, parse_answer, take_photos, verify_run

LINES = {"road": {"a": [0, 120], "b": [320, 120]}}


class SquareDetector:
    """Finds the white squares of the synthetic video, so tests need no model file."""

    def __init__(self, model: Path) -> None: ...

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        mask = (frame.min(2) > 200).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        return [
            Detection((x + w / 2, y + h / 2, float(w), float(h)), 0.9, "car")
            for x, y, w, h, area in stats[1:].tolist()
            if area > 100
        ]


class Scripted:
    """A vision model that gives prepared replies and remembers what it was shown."""

    name = "scripted"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.shown: list[int] = []

    def ask(self, prompt: str, frames: Sequence[bytes]) -> tuple[str, int, int]:
        self.prompts.append(prompt)
        self.shown.append(len(frames))
        if not self.replies:
            raise VerifierError("server went away")
        return self.replies.pop(0), 100, 20


YES = '{"first": "white car", "second": "white car", "answer": "same"}'
NO = '{"first": "white car", "second": "red bus", "answer": "different"}'


@pytest.fixture
def video(tmp_path: Path) -> Path:
    """Two squares drive down the picture and cross y = 120, 0.2 s apart."""
    path = tmp_path / "videos" / "street.mp4"
    path.parent.mkdir()
    out = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 20, (320, 240))
    for n in range(60):
        frame = np.zeros((240, 320, 3), np.uint8)
        for x, start in ((60, 0), (200, -12)):
            y = start + n * 3
            cv2.rectangle(frame, (x, y), (x + 40, y + 40), (255, 255, 255), -1)
        out.write(frame)
    out.release()
    return path


@pytest.fixture
def config(tmp_path: Path) -> Config:
    detector = tmp_path / "model.onnx"
    detector.write_bytes(b"stand-in")
    return parse({"lines": LINES, "detector": str(detector), "rate": 20})


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "runs")


@pytest.fixture
def run(video: Path, config: Config, store: RunStore, monkeypatch: pytest.MonkeyPatch) -> Run:
    monkeypatch.setattr(pipeline, "Detector", SquareDetector)
    return pipeline.count(video, config, store)


@pytest.mark.parametrize(
    ("raw", "problem"),
    [
        ({"lines": {"x": {"a": [1, 1], "b": [1, 1]}}}, "two different ends"),
        ({"lines": LINES, "rat": 5}, "rat"),
        ({"lines": LINES, "verify": {"frames": 1}}, "verify.frames"),
        ("lines", "file"),
    ],
)
def test_a_bad_configuration_says_what_is_wrong(raw: object, problem: str) -> None:
    with pytest.raises(ConfigError, match=problem):
        parse(raw)


def test_counting_needs_a_line(video: Path, store: RunStore) -> None:
    with pytest.raises(ConfigError, match="lines"):
        pipeline.count(video, Config(), store)


def test_info_prints_the_size_lines_are_placed_by(video: Path) -> None:
    result = CliRunner().invoke(app, ["info", str(video)])
    assert result.stdout == "320x240  3.0 s  20 frames/s\n"


def test_a_run_is_saved_and_read_back(run: Run, store: RunStore, video: Path) -> None:
    assert [(e.id, e.label, e.direction) for e in run.events] == [
        ("e1", "car", "forward"),
        ("e2", "car", "forward"),
    ]
    assert run.totals() == {"road": {"forward": {"car": 2}, "backward": {}}}
    assert store.load(run.id) == run
    assert store.list() == [run]
    assert run.input.sha256 == pipeline.sha256(video)
    assert set(store.trails(run.id)) == {e.track for e in run.events}


def test_a_line_outside_the_picture_is_refused(
    video: Path, config: Config, store: RunStore
) -> None:
    wide = parse({**config.model_dump(), "lines": {"x": {"a": [0, 10], "b": [999, 10]}}})
    with pytest.raises(ConfigError, match="outside the 320x240 video"):
        pipeline.count(video, wide, store)


@pytest.mark.parametrize("run_id", ["../../etc", "20260101-000000-abcd/..", "", "last"])
def test_run_ids_cannot_leave_the_store(store: RunStore, run_id: str) -> None:
    with pytest.raises(RunNotFoundError):
        store.load(run_id)


def test_close_events_are_doubtful(run: Run) -> None:
    assert run.events[0].doubts == ["0.20 s before e2"]
    assert run.events[1].doubts == ["0.20 s after e1"]


def test_a_rejected_event_is_marked_and_still_counts(run: Run, store: RunStore) -> None:
    model = Scripted(YES, NO)
    assert verify_run(run, store, model) == {"checked": 2, "confirmed": 1, "rejected": 1}
    assert run.totals()["road"]["forward"] == {"car": 2}
    strict = parse({"lines": LINES, "verify": {"exclude_rejected": True}})
    without = run.model_copy(update={"config": strict})
    assert without.totals()["road"]["forward"] == {"car": 1}
    assert model.shown == [2, 2]
    # A question that mentions the event is answered with a yes.
    assert not any(word in model.prompts[0] for word in ("cross", "line", "track"))
    saved = store.load(run.id)
    assert saved == run
    verdict = saved.events[1].verdict
    assert verdict is not None
    assert verdict.reason == "before: white car; after: red bus"
    kept = [*verdict.evidence, *verdict.context]
    assert len(kept) == 2 + 8
    assert all((store.folder(run.id) / name).stat().st_size > 0 for name in kept)


def test_nothing_to_compare_is_unsure_without_asking(run: Run, store: RunStore) -> None:
    event = run.events[0]
    trails = store.trails(run.id)
    trails[event.track] = [p for p in trails[event.track] if p[0] <= event.t]
    store.save(run, trails)
    model = Scripted()
    verify_run(run, store, model, only=[event.id])
    assert event.verdict is not None
    assert event.verdict.outcome == "unsure"
    assert model.prompts == []


def test_photos_show_the_whole_vehicle_where_there_is_one(run: Run, video: Path) -> None:
    event = run.events[0].model_copy(update={"t": 1.0})
    whole = [(0.4, 80.0, 60.0, 40.0, 40.0), (1.6, 80.0, 150.0, 40.0, 40.0)]
    cut_off = [(0.1, 80.0, 10.0, 40.0, 40.0), (2.0, 80.0, 230.0, 40.0, 40.0)]
    _, gap = take_photos(video, event, sorted(whole + cut_off), Verify())
    assert gap == pytest.approx(1.2)
    photos, gap = take_photos(video, event, cut_off, Verify())
    assert len(photos) == 2
    assert gap == pytest.approx(1.9)


def test_finished_verdicts_survive_a_lost_server(run: Run, store: RunStore) -> None:
    with pytest.raises(VerifierError):
        verify_run(run, store, Scripted(YES))
    saved = store.load(run.id)
    assert [e.verdict is not None for e in saved.events] == [True, False]
    # The next attempt asks only about what is left.
    assert verify_run(saved, store, Scripted(YES))["checked"] == 1


def test_nested_descriptions_become_words() -> None:
    car = '{"type": "car", "driver": {"helmet": "none"}, "load": ["box", "bag"]}'
    _, reason = parse_answer(f'{{"first": {car}, "second": "red bus", "answer": "different"}}')
    assert reason == "before: type car, helmet none, load box, bag; after: red bus"


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        (YES, "confirmed"),
        (f"<think>maybe {NO}</think>\n```json\n{YES}\n```", "confirmed"),
        (
            '{"first": {"type": "car"}, "second": {"type": "bus"}, "answer": "different"}',
            "rejected",
        ),
        ('{"answer": "unclear"}', "unsure"),
        ('{"answer": "definitely"}', "unsure"),
        ('{"answer": ["same"]}', "unsure"),
        ("They are the same.", "unsure"),
        ("", "unsure"),
    ],
)
def test_only_a_clear_answer_changes_a_count(reply: str, outcome: str) -> None:
    assert parse_answer(reply)[0] == outcome


def test_the_chat_request_carries_the_frames() -> None:
    seen: dict[str, Any] = {}

    def answer(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content), url=str(request.url))
        usage = {"prompt_tokens": 7, "completion_tokens": 3}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": YES}}], "usage": usage}
        )

    client = httpx.Client(transport=httpx.MockTransport(answer))
    assert ChatModel(Verify(), client).ask("The same?", [b"a", b"b"]) == (YES, 7, 3)
    assert seen["url"] == "http://localhost:8000/v1/chat/completions"
    assert [p["type"] for p in seen["messages"][0]["content"]] == ["image_url", "image_url", "text"]


@pytest.mark.parametrize(
    "response", [httpx.Response(500), httpx.Response(200, json={"choices": []})]
)
def test_a_failing_server_is_reported(response: httpx.Response) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: response))
    with pytest.raises(VerifierError):
        ChatModel(Verify(), client).ask("?", [])


@pytest.mark.anyio
async def test_an_agent_can_count_verify_and_see_the_evidence(
    video: Path, config: Config, store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "Detector", SquareDetector)
    server = build(video.parent, store, config, model=lambda _: Scripted(YES, NO))
    async with Client(server) as agent:
        videos = await agent.call_tool("list_videos")
        assert videos.structured_content is not None
        assert videos.structured_content["result"][0]["name"] == "street.mp4"

        shares: list[float] = []

        async def progress(
            progress: float, total: float | None = None, message: str | None = None
        ) -> None:
            shares.append(progress)

        counted = await agent.call_tool(
            "count_crossings", {"video": "street.mp4", "lines": LINES}, progress_callback=progress
        )
        assert not counted.is_error, counted.content
        result = counted.structured_content
        assert result is not None
        assert result["doubtful"] == ["e1", "e2"]
        assert shares

        checked = await agent.call_tool("verify_events", {"run_id": result["run_id"]})
        assert checked.structured_content is not None
        assert checked.structured_content["totals"]["road"]["forward"] == {"car": 2}

        evidence = await agent.call_tool(
            "get_evidence", {"run_id": result["run_id"], "event_id": "e2"}
        )
        assert [c.type for c in evidence.content] == ["image"] * 10


@pytest.mark.anyio
async def test_an_agent_cannot_leave_the_video_folder(
    video: Path, config: Config, store: RunStore
) -> None:
    secret = video.parent.parent / "secret.mp4"
    secret.write_bytes(video.read_bytes())
    async with Client(build(video.parent, store, config)) as agent:
        for name in ("../secret.mp4", str(secret), "missing.mp4"):
            reply = await agent.call_tool("count_crossings", {"video": name, "lines": LINES})
            assert reply.is_error


@pytest.mark.anyio
async def test_the_command_serves_an_agent_over_stdio(video: Path, tmp_path: Path) -> None:
    command = StdioServerParameters(
        command=str(Path(sys.executable).with_name("eventproof")),
        args=["mcp", str(video.parent), "--runs", str(tmp_path / "runs")],
    )
    async with Client(command) as agent:
        names = {tool.name for tool in (await agent.list_tools()).tools}
        assert {"list_videos", "count_crossings", "verify_events", "get_evidence"} <= names
        videos = await agent.call_tool("list_videos")
        assert videos.structured_content is not None
        assert videos.structured_content["result"][0]["name"] == "street.mp4"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
