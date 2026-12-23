"""The same tools over the Model Context Protocol.

An agent chooses the video, the lines and the events to check. It does not choose where files
are read from or where frames are sent: both are fixed when the server starts.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import anyio.from_thread
import anyio.to_thread
from mcp.server.mcpserver import Context, Image, MCPServer
from pydantic import BaseModel, Field

from . import pipeline
from .config import Config, Line
from .detector import probe
from .runs import Event, Run, RunStore
from .verify import ChatModel, VisionModel, verify_run

INSTRUCTIONS = """\
Count vehicles that cross a line in a fixed-camera video, and check the doubtful counts.
Start with list_videos. Draw lines across the lane with count_crossings, ending where the wheels
pass, not at the roofs. Read `doubts` on the events, check those with verify_events, and look at
the frames with get_evidence before you contradict a verdict. Cite event ids and times."""


class Video(BaseModel):
    name: str
    seconds: float
    width: int
    height: int


class Summary(BaseModel):
    run_id: str
    video: str
    totals: dict[str, dict[str, dict[str, int]]] = Field(
        description="Vehicles per line, direction and class"
    )
    doubtful: list[str] = Field(description="Ids of events worth checking with verify_events")
    events: list[Event]


def summarize(run: Run) -> Summary:
    return Summary(
        run_id=run.id,
        video=Path(run.input.path).name,
        totals=run.totals(),
        doubtful=[e.id for e in run.events if e.doubts and e.verdict is None],
        events=run.events,
    )


def build(
    videos: Path,
    store: RunStore,
    config: Config,
    model: Callable[[Config], VisionModel] = lambda config: ChatModel(config.verify),
) -> MCPServer:
    root = videos.resolve()
    server = MCPServer("eventproof", instructions=INSTRUCTIONS)

    def find(name: str) -> Path:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"no video {name!r}; list_videos shows what there is")
        return path

    @server.tool()
    def list_videos() -> list[Video]:
        """The videos that can be analysed, with their length and size in pixels."""
        found = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".mkv"})
        out = []
        for path in found:
            info = probe(path)
            out.append(
                Video(
                    name=str(path.relative_to(root)),
                    seconds=round(info.seconds, 1),
                    width=info.width,
                    height=info.height,
                )
            )
        return out

    @server.tool()
    async def count_crossings(
        video: Annotated[str, Field(description="A name from list_videos")],
        lines: Annotated[
            dict[str, Line], Field(description="Counting lines by name, in pixels of the video")
        ],
        ctx: Context,
    ) -> Summary:
        """Count the vehicles that cross each line. Takes about as long as the video, or longer.

        "forward" is towards larger x for a line drawn upwards, and towards larger y for a line
        drawn from left to right. The run is saved and can be read again with get_run.
        """
        path = find(video)
        chosen = Config.model_validate({**config.model_dump(), "lines": lines})

        def report(share: float) -> None:
            anyio.from_thread.run(ctx.report_progress, share, 1.0)

        run = await anyio.to_thread.run_sync(
            lambda: pipeline.count(path, chosen, store, progress=report)
        )
        return summarize(run)

    @server.tool()
    def list_runs() -> list[str]:
        """Earlier runs, newest first, each as "<run id> <video>: <events> events"."""
        return [f"{r.id} {Path(r.input.path).name}: {len(r.events)} events" for r in store.list()]

    @server.tool()
    def get_run(run_id: str) -> Summary:
        """The totals, the events and the verdicts of a saved run."""
        return summarize(store.load(run_id))

    @server.tool()
    async def verify_events(
        run_id: str,
        event_ids: Annotated[
            list[str] | None, Field(description="Events to check; every doubtful one if left out")
        ] = None,
    ) -> Summary:
        """Ask a vision language model whether each event is one vehicle, not a mix of two.

        The model is often wrong, so a rejected event is one to look at with get_evidence, and
        the totals stay as they are. This is slow: name only the events that matter.
        """
        run = store.load(run_id)
        await anyio.to_thread.run_sync(
            lambda: verify_run(run, store, model(run.config), only=event_ids or [])
        )
        return summarize(run)

    @server.tool()
    def get_evidence(run_id: str, event_id: str) -> list[Image]:
        """The two photos the model compared, then frames of the event with line and box drawn."""
        for event in store.load(run_id).events:
            if event.id == event_id and event.verdict:
                folder = store.folder(run_id)
                shown = [*event.verdict.evidence, *event.verdict.context]
                return [Image(path=folder / name) for name in shown]
        raise ValueError(f"run {run_id} has no checked event {event_id}; use verify_events first")

    return server
