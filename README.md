# eventproof

Video counting tools for AI agents, where every count can be checked. eventproof counts the vehicles that cross a
line in front of a fixed camera, keeps each one as an event with its evidence, and has a vision language model
compare photos of the doubtful ones.

**[Replay a count in the browser](https://tranlynhathao.github.io/eventproof/)**: five street clips, every event, and
what the model said about it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/tools.dark.svg">
  <img src="docs/tools.light.svg" width="880" alt="Frames of a video from a fixed camera go to a vehicle detector, its boxes to a tracker, and the paths to a line counter, which writes events into a run. An agent or a person reads the run through MCP tools or the command line. For a doubtful event, two photos go to a vision model, which answers whether they show the same vehicle.">
</picture>

- **A count is a list of events.** Each has a time, a line, a direction, a class and the reasons to doubt it. The
  run also keeps the settings and the digests of the video and the detector.
- **Agents get typed tools.** An MCP server and a command line do the same things. Agents can read videos from one
  folder only, and a [skill](skills/eventproof/SKILL.md) tells them how to place a line and what to report.
- **The model marks, it does not decide.** Measured on street clips, letting it remove events made the counts
  worse, so a rejected event is shown for review and still counts.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/tranlynhathao/eventproof && cd eventproof && uv sync
uv run eventproof fetch                                      # the detector, 21 MB
uv run eventproof info street.mp4                            # its size in pixels
uv run eventproof count street.mp4 -c examples/street.yaml   # count, and save the run
uv run eventproof mcp videos/                                # the same tools for an agent
```

`eventproof verify last` asks the model about the doubtful events. It needs an OpenAI-compatible server, such as
`vllm serve nvidia/Cosmos-Reason2-2B`; `eventproof schema` lists every setting.

## How good it is

Three street clips with 50 vehicles, counted by hand and not used to adjust anything. An event is right when its
time and direction match a vehicle of the hand count.

| Counts from | Right | Extra | Missed | F1 |
|---|--:|--:|--:|--:|
| **Tracker and line counter (default)** | 42 | 8 | 8 | **0.840** |
| Without the doubtful events the model rejects | 31 | 1 | 19 | 0.756 |
| Without any event the model rejects | 27 | 1 | 23 | 0.692 |

- All 8 extra events were among the 36 marked as doubtful. The model rejected 7 of them, and 11 correct ones too.
- On the two clips used for adjustment, five of its six wrong rejections compared a photo in which the edge of the
  picture cut the vehicle off. Photos are now taken where the whole vehicle is visible. That change came after the
  measurement and has not been measured.
- The model is Cosmos-Reason2-2B in vLLM 0.35 on one NVIDIA L4: 2.0 s for one question, or 8.5 s for all 112 sent
  together.
- 50 vehicles, mostly motorbikes, are enough to show large effects only.

`uv run python eval/verification.py` computes the table from the detections and the model's recorded answers in
[`eval/`](eval).

## Where things are

| Path | What |
|---|---|
| `src/eventproof/tracking.py`, `crossings.py` | the tracker and the line counter |
| `src/eventproof/verify.py` | choosing doubtful events, the photos and the question |
| `src/eventproof/server.py`, `cli.py` | MCP tools and the command line |
| `src/eventproof/runs.py` | what a saved run holds |
| `eval` | hand counts, detections and the model's answers |
| `demo` | the page that replays recorded runs |

The tracker and counter are ported from [Traffic Line Counter](https://github.com/tranlynhathao/Traffic-Line-Counter),
which also provides the detector; a test checks that both give the same events.

## License

[Apache 2.0](LICENSE). The detector is D-FINE Small, also Apache 2.0. The clips are from Pexels and are not included.
The demo uses the Barlow typeface ([OFL](demo/fonts/OFL.txt)). Icons are from [Lucide](https://lucide.dev) (ISC).

Built on NVIDIA Cosmos. The model is not included and has
[its own licence](https://huggingface.co/nvidia/Cosmos-Reason2-2B).
