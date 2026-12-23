# eventproof

Typed video tools for AI agents. It counts the vehicles that cross a line in a video from a fixed
camera, keeps every count as a list of events, and has a vision language model check the doubtful ones.

```sh
uv sync
uv run eventproof fetch                                      # the detector, 21 MB
uv run eventproof count street.mp4 -c examples/street.yaml   # count, and save the run
uv run eventproof verify last                                # ask the model about doubtful events
uv run eventproof mcp videos/ -c examples/street.yaml        # the same tools for an agent
```

The tracker and the line counter are a port of
[Traffic Line Counter](https://github.com/tranlynhathao/Traffic-Line-Counter), checked event by event
against it.

Apache 2.0. The detector is D-FINE Small, also Apache 2.0.
