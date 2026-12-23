---
name: eventproof
description: Count vehicles that cross a line in a video from a fixed camera, and check the doubtful counts with a vision language model. Use for questions such as "how many motorbikes turn left here?", for traffic counts from a clip, or to review why a count is what it is. Not for moving cameras, speed measurement, or identifying people or number plates.
---

# Counting with eventproof

Every count is a list of events you can check: each has an id, a time, a line, a direction and a
class. Answer from events, never from an impression of the video.

## Steps

1. **Look first.** Get the size and length of the video: `list_videos`, or `eventproof info VIDEO`
   on the command line. Coordinates are pixels, origin at the top left.
2. **Draw the line where wheels touch the road.** A vehicle counts when the bottom centre of its
   box crosses the segment. Put the line across one lane or movement, away from places where
   vehicles stop or hide each other, and let it end where the lane ends.
3. **Count.** `count_crossings` (MCP) or `eventproof count VIDEO -c eventproof.yaml --json`. Keep
   the run id: the run is saved with its settings, input digest and events.
4. **Read `doubts`.** An event has doubts when its class votes disagree, it was seen in few frames,
   or it is close in time to another one. No doubts means nothing to check.
5. **Verify what matters.** `verify_events` or `eventproof verify RUN -e e4`. A model compares the
   vehicle before and after the line and says whether it is the same one. It is slow, so name the
   events the question depends on. The totals do not change: the model rejects many correct events
   too, so `rejected` means "look at this one". It cannot find vehicles that were never counted.
6. **Look at the evidence before you repeat a verdict.** `get_evidence`, or the pictures in
   `runs/<id>/evidence/`.

## Directions

`forward` is towards larger x for a line drawn upwards, and towards larger y (nearer the camera)
for a line drawn from left to right. Swap `a` and `b` to swap the two.

## Reporting

Give the total per line, direction and class, then the run id, how many events were checked and
which ones were rejected, by id and time, as events to review. Say which video and which part of it
was counted; do not scale a short clip up to an hourly rate without saying so.

## When it fails

| Message | What to do |
|---|---|
| `line ... outside the ... video` | The coordinates are for another size. Read the size again. |
| `detector ... does not exist` | Run `eventproof fetch` once. |
| `.../chat/completions: ConnectError` | No model is being served. Report the count as unverified. |
| No events | Check the direction of travel and whether the line reaches the wheels, not the roofs. |
