# Camera capacity on EX3

With video outputs off, one EX3 (Orin Nano 8 GB) sustained **5 cameras with
YOLO26n, 5 with YOLOv10n and 3 with YOLOv7-tiny** at 720p; 1080p inputs were
not tested. With one camera, the [matched output comparison](../capacity/matched.md)
measured near-30 FPS detection and **15.90–29.40 delivered FPS**, depending
on the output size and model. Missing the near-30 FPS target does not mean
visualization is unavailable.

## Measured no-output limits

| Model | 720p30 cameras, no output | 1080p30 cameras, no output |
|---|---:|---:|
| YOLO26n | **5†** | Not tested |
| YOLOv10n | **5** | Not tested |
| YOLOv7-tiny | **3** | Not tested |

Every camera must average at least 29 processed FPS over 120 seconds after a
45-second warm-up, with no reconnects or inference stalls. A count is reported
when it passed at least two attempts and failed none, every lower count tested
also passed, and at least one attempt at the next count failed. † means a
higher count passed in some attempts and failed in others; the table keeps the
lower count.

† YOLO26n: six 720p cameras passed 3 of 7 attempts.

These are near-real-time experimental limits for one pipeline, not guarantees
of lossless 30 FPS. Do not divide idle inference throughput by 30 to infer a
camera limit.

### Why YOLO26n is rated for five cameras, not six

At five cameras, the slowest camera averaged **30.18** and **30.15 FPS** in
the two runs. At six, only **3 of 7 attempts passed**.
Each value below is the lowest of the six per-camera means over its own
120-second window, not an instantaneous minimum or a pipeline average.

| Six-camera attempts, in run order | Slowest camera (processed FPS) | Passed |
|---|---|---:|
| [First campaign](capacity-protocol-v2.jsonl) | 28.81 fail, 28.22 fail | 0/2 |
| [Second campaign](capacity-protocol-v2-recheck.jsonl) | 29.24 pass, 27.85 fail | 1/2 |
| [Boundary-only repeat](capacity-boundary-v2.jsonl) | 29.17 pass, 28.77 fail, 29.28 pass | 2/3 |

The last three runs used fresh pipelines with OSD and all outputs off. Each
yielded 24 samples with all six inputs streaming and no reconnects or inference stalls. In the failed repeat, **all six**
camera means were below 29 FPS (28.77–28.94). Six can pass, but not
repeatably under the same conditions; **five is the qualified limit**.

The first two JSONL files contain 44 records each. Both six-camera attempts
from each campaign are in the search trial's `attempts` array; the
`capacity` record summarizes the same search and is not another trial.
The boundary-only file contains three independent `fixed` records with
per-camera means, observation labels, verdicts and aggregate telemetry.

## One-camera visualization and recording

These results use the [same source and settings as EX5](../capacity/matched.md#conditions),
not the earlier different-scene output screens. With WebRTC alone, OSD on and a
2 Mbps target, the measured publisher rates were:

| Model | 640×360 FPS | 1280×720 FPS | 1920×1080 FPS |
|---|---:|---:|---:|
| YOLO26n | 29.40 | 22.54 | 16.63 |
| YOLOv10n | 28.80 | 22.74 | 15.90 |
| YOLOv7-tiny | 28.80 | 22.04 | 16.63 |

Input remained 720p30. Each value is a 20-second publisher observation after
a 45-second warm-up, not browser playback. **29.40 FPS is the highest observed
rate in the screen**, not a proven maximum sustainable rate. The 28.80 FPS
YOLOv10n and YOLOv7-tiny previews still produced video; they missed only the
FPS check at 640×360, with 67 and 100 ms maximum gaps. At 720p, the OSD-on
publishers delivered about 22 FPS with 100–167 ms gaps; with OSD off they
delivered 24.49–25.24 FPS. At 1080p, gaps reached 200–233 ms.

The original near-30 FPS qualification remains separate from achieved rates:

WebRTC must deliver at least 29 FPS, measured at the publisher for the first 20
seconds of sampling. Every Smart Video clip must be H.264 at the mosaic size,
last 9 seconds (±2 seconds), decode at 29 FPS or more and start on a keyframe.
Neither output may have a packet gap over 100 ms (plus 5 ms timing tolerance).

Only YOLO26n met every check at 640×360 with WebRTC alone, at 29.40 FPS; the
other two models delivered 28.80 FPS there, just below the threshold, so one
short run does not settle whether that size qualifies. The other output cases
missed at least one check, not necessarily FPS alone. The
[full measurements](../capacity/matched.md#target-qualification) retain all
rates, gaps and clip results, including WebRTC + Smart Video. Multi-camera
output limits and deliberately lower frame-rate targets were not qualified.

### What the recording failures mean

For Smart Video alone with OSD on (`evt-osd`), the matched run contains
four clips per model. Detection and saved-video rate differ:

| Model | Processed FPS | Decoded clip FPS | Clips below 29 FPS |
|---|---:|---:|---:|
| YOLO26n | 30.01 | 27.01-28.56 | 4/4 |
| YOLOv10n | 30.05 | 24.55-29.67 | 3/4 |
| YOLOv7-tiny | 30.10 | 25.08-28.34 | 4/4 |

Rates in the table are rounded; pass/fail uses the full-precision values.
YOLOv10n's 29.67 FPS clip, with a 67 ms maximum gap, was the only one to
qualify. Across the three models, **11 of 12 clips** were below target. In the
[matched YOLO26n run](../capacity/matched-ex3.jsonl), detection ran at
30.01 FPS while four 9.0–9.03-second clips decoded to 244, 252, 251 and 258
pictures, against 270–271 expected at 30 FPS. Every clip
started on a keyframe; the largest gap was 167 ms. In the YOLOv7-tiny and
YOLOv10n runs, the largest gaps were 933 and 867 ms. Decoded FPS is the frame
count divided by clip duration, not the speed at which the validation computer
decodes it.

These measurements show that the saved clips contain fewer frames than
expected. They do not identify where in the recording pipeline the frames
were lost.

## No-output test conditions

The trials used Orin Nano 8 GB in 15 W power mode, the highest mode L4T R36.3
offers on this module, with JetPack 6.0 / L4T R36.3.0. The records do not
include DeepStream or TensorRT versions. Batch size was `min(cameras, 8)`;
NvDCF tracking was on, ROI/LCC analytics off, and inference ran on every frame.
TCP RTSP cameras looped copies of one 720p30 street clip. Node-RED and
WebSocket metadata outputs remained on.

The EX3 has no hardware video encoder, so output profiles include software
encoding. The [matched output conditions](../capacity/matched.md#conditions)
give the separate source, software versions and per-profile settings.

The isolated test AIPs were version 7.0.0. Per-trial records retain AIP
identity and version, not engine build settings or hashes.

## Limitations

The no-output trials used repeated copies of one street scene at 720p; the
matched output screen used another shared source. Neither represents varied
or busy scenes. 1080p inputs, connected WebRTC viewers,
multiple simultaneous pipelines and long thermal soak were not tested. Searches
stopped at the AIP's maximum of eight inputs.

## Evidence

- [Protocol v2, first campaign](capacity-protocol-v2.jsonl) and
  [second campaign](capacity-protocol-v2-recheck.jsonl): searches, search
  summaries and the WebRTC sweep for the three models.
- [YOLO26n six-camera repeats](capacity-boundary-v2.jsonl): three independent
  no-output checks.
- [Matched output evidence](../capacity/matched-ex3.jsonl): 33 one-camera
  observations, used for the visualization and recording tables above.
- [Earlier protocol v1 trials](capacity.jsonl): 81 pilot, search, and boundary
  records retained for traceability, not the current output reference.
- [Capacity matrix](../capacity/README.md): these results next to EX5.

Records include per-camera mean FPS, CPU/GPU utilization, output settings,
clip properties and failure reasons.

To print the summary tables for one campaign file:

```sh
python3 tools/capacity.py summarize doc/benchmarks/orin-nano-8gb-jp6.0/capacity-protocol-v2.jsonl
```
