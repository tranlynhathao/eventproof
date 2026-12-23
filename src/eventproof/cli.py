"""Command line. Results go to stdout, as JSON with --json; everything else goes to stderr."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import httpx
import typer

from . import pipeline
from .config import Config, ConfigError, load
from .detector import VideoError, probe
from .runs import Run, RunNotFoundError, RunStore
from .verify import ChatModel, VerifierError, verify_run

DETECTOR_URL = (
    "https://raw.githubusercontent.com/tranlynhathao/Traffic-Line-Counter/109c4fb/web/models/s.onnx"
)
DETECTOR_SHA256 = "2334581d8b618ebe55b8c5bc1ce61ac17fa7a9022e18c47e1d0008c88e1b504b"

app = typer.Typer(
    help="Count vehicles crossing a line in a video, and check the doubtful counts.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

ConfigOption = Annotated[
    Path, typer.Option("--config", "-c", help="Configuration file", envvar="EVENTPROOF_CONFIG")
]
OptionalConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Configuration file", envvar="EVENTPROOF_CONFIG"),
]
RunsOption = Annotated[
    Path, typer.Option("--runs", help="Folder of saved runs", envvar="EVENTPROOF_RUNS")
]
JsonOption = Annotated[bool, typer.Option("--json", help="Print the whole run as JSON")]
RunArgument = Annotated[str, typer.Argument(help="A run id, or `last`")]

DEFAULT_CONFIG = Path("eventproof.yaml")
DEFAULT_RUNS = Path("runs")


@contextmanager
def readable_errors() -> Iterator[None]:
    """Expected problems become one line and exit code 1; a traceback means a bug."""
    try:
        yield
    except (
        ConfigError,
        VideoError,
        RunNotFoundError,
        LookupError,
        VerifierError,
        httpx.HTTPError,
    ) as e:
        typer.secho(f"error: {e}", fg="red", err=True)
        raise typer.Exit(1) from e


def show(run: Run, as_json: bool) -> None:
    if as_json:
        typer.echo(run.model_dump_json(indent=2))
        return
    typer.echo(f"run {run.id}  {Path(run.input.path).name}  {run.input.seconds:.1f} s")
    for line, directions in run.totals().items():
        for direction, labels in directions.items():
            if labels:
                parts = ", ".join(f"{n} {label}" for label, n in sorted(labels.items()))
                typer.echo(f"  {line}, {direction}: {parts}")
    for e in run.events:
        if e.verdict:
            typer.echo(f"  {e.id} {e.t:6.2f} s  {e.verdict.outcome}: {e.verdict.reason}")
        elif e.doubts:
            typer.echo(f"  {e.id} {e.t:6.2f} s  doubtful: {'; '.join(e.doubts)}")


def pick(store: RunStore, run_id: str) -> Run:
    if run_id != "last":
        return store.load(run_id)
    if runs := store.list():
        return runs[0]
    raise RunNotFoundError(f"no runs in {store.root}")


@app.command()
def fetch(
    to: Annotated[Path, typer.Option(help="Where to put it")] = Path("models/dfine-s.onnx"),
) -> None:
    """Download the vehicle detector (21 MB, Apache 2.0) and check its digest."""
    with readable_errors():
        if to.is_file() and pipeline.sha256(to) == DETECTOR_SHA256:
            typer.echo(f"{to} is already there", err=True)
            return
        data = httpx.get(DETECTOR_URL, follow_redirects=True, timeout=120).raise_for_status()
        if hashlib.sha256(data.content).hexdigest() != DETECTOR_SHA256:
            raise ConfigError(f"{DETECTOR_URL} is not the expected file; nothing was saved")
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(data.content)
        typer.echo(f"saved {to}", err=True)


@app.command()
def info(video: Annotated[Path, typer.Argument()]) -> None:
    """Print a video's size in pixels, length and frame rate, to place lines by."""
    with readable_errors():
        v = probe(video)
        typer.echo(f"{v.width}x{v.height}  {v.seconds:.1f} s  {v.fps:.0f} frames/s")


@app.command()
def count(
    video: Annotated[Path, typer.Argument(help="A video from a camera that stands still")],
    config: ConfigOption = DEFAULT_CONFIG,
    runs: RunsOption = DEFAULT_RUNS,
    as_json: JsonOption = False,
) -> None:
    """Count the vehicles that cross each line, and save the run."""
    with readable_errors():
        settings = load(config)
        stderr = typer.get_text_stream("stderr")
        # In a log or a pipe the bar would only leave its label behind.
        with typer.progressbar(
            length=1000, label=video.name, file=stderr, hidden=not stderr.isatty()
        ) as bar:
            done = 0

            def progress(share: float) -> None:
                nonlocal done
                bar.update(int(share * 1000) - done)
                done = int(share * 1000)

            run = pipeline.count(video, settings, RunStore(runs), progress=progress)
        show(run, as_json)


@app.command()
def verify(
    run_id: RunArgument = "last",
    event: Annotated[
        list[str] | None, typer.Option("--event", "-e", help="Check this event; repeatable")
    ] = None,
    runs: RunsOption = DEFAULT_RUNS,
    as_json: JsonOption = False,
) -> None:
    """Have a vision language model check the doubtful events of a run."""
    with readable_errors():
        store = RunStore(runs)
        run = pick(store, run_id)
        verify_run(run, store, ChatModel(run.config.verify), only=event or [])
        show(run, as_json)


@app.command("runs")
def list_runs(runs: RunsOption = DEFAULT_RUNS) -> None:
    """List the saved runs, newest first."""
    for run in RunStore(runs).list():
        checked = sum(e.verdict is not None for e in run.events)
        name = Path(run.input.path).name
        typer.echo(f"{run.id}  {name}  {len(run.events)} events, {checked} checked")


@app.command("show")
def show_run(
    run_id: RunArgument = "last", runs: RunsOption = DEFAULT_RUNS, as_json: JsonOption = False
) -> None:
    """Show a saved run."""
    with readable_errors():
        show(pick(RunStore(runs), run_id), as_json)


@app.command()
def schema() -> None:
    """Print the JSON Schema of the configuration file."""
    typer.echo(json.dumps(Config.model_json_schema(), indent=2))


@app.command()
def mcp(
    videos: Annotated[Path, typer.Argument(help="The only folder agents may read videos from")],
    config: OptionalConfigOption = None,
    runs: RunsOption = DEFAULT_RUNS,
) -> None:
    """Serve the tools to an agent over MCP, on stdin and stdout."""
    from .server import build

    with readable_errors():
        # Agents draw their own lines, so a configuration only changes the defaults.
        settings = load(config) if config else Config()
        build(videos, RunStore(runs), settings).run("stdio")
