"""The configuration file: what to watch, and which events deserve a second look.

It is plain YAML that an agent can read and edit. Unknown keys are refused, so a typo is an
error and not a setting that silently does nothing. `eventproof schema` prints the schema.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Coordinate = Annotated[float, Field(ge=0)]


class ConfigError(ValueError):
    """The configuration cannot be used; the message says where and why."""


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Line(Model):
    """A segment vehicles are counted on when the bottom of their box crosses it."""

    a: tuple[Coordinate, Coordinate] = Field(description="Start: x, y in pixels")
    b: tuple[Coordinate, Coordinate] = Field(description="End: x, y in pixels")

    @model_validator(mode="after")
    def _has_length(self) -> Self:
        if self.a == self.b:
            raise ValueError("a line needs two different ends")
        return self


class Verify(Model):
    """Which crossings a vision language model checks, and where that model is served."""

    endpoint: str = Field(
        "http://localhost:8000/v1", description="An OpenAI-compatible server, such as vLLM"
    )
    model: str = "nvidia/Cosmos-Reason2-2B"
    max_certainty: float = Field(
        0.9, ge=0, le=1, description="Check events whose class votes agree less than this"
    )
    min_hits: int = Field(8, ge=0, description="Check events seen in fewer frames than this")
    max_gap: float = Field(
        0.5, ge=0, description="Check events this close in seconds to another on the same line"
    )
    seconds: float = Field(1.5, gt=0, le=10, description="Video shown on each side of the event")
    frames: int = Field(8, ge=2, le=32, description="Frames kept per event for people to look at")
    timeout: float = Field(60, gt=0, description="Seconds to wait for one answer")
    exclude_rejected: bool = Field(
        False, description="Leave events the model rejects out of the totals, unseen by a person"
    )


class Config(Model):
    lines: dict[str, Line] = Field({}, description="Counting lines by name")
    detector: Path = Field(Path("models/dfine-s.onnx"), description="ONNX vehicle detector")
    rate: float = Field(10, gt=0, le=60, description="Frames examined per second of video")
    verify: Verify = Verify()


def load(path: Path) -> Config:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"{path}: {e.strerror}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: not valid YAML: {e}") from e
    return parse(raw, str(path))


def parse(raw: object, source: str = "configuration") -> Config:
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(map(str, p['loc'])) or 'file'}: {p['msg']}" for p in e.errors()
        )
        raise ConfigError(f"{source}: {problems}") from e
