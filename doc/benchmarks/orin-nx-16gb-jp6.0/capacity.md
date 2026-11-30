# Camera capacity on EX5

With video outputs off, one EX5 (Orin NX 16 GB) sustained **7 cameras with
YOLO26n, 6 with YOLOv10n and 4 with YOLOv7-tiny** at both input resolutions.
In the [matched one-camera comparison](../capacity/matched.md), all three
models delivered **29.95–30.00 WebRTC FPS** at every tested output size. Three
recording cases missed the clip-quality checks. Multi-camera output limits
have not been established.

## Measured no-output limits

| Model | 720p30 cameras, no output | 1080p30 cameras, no output |
|---|---:|---:|
| YOLO26n | **7** | **7** |
| YOLOv10n | **6†** | **6** |
| YOLOv7-tiny | **4** | **4** |

Every camera must average at least 29 processed FPS over 120 seconds after a
45-second warm-up, with no reconnects or inference stalls. A count is reported
when it passed at least two attempts and failed none, every lower count tested
also passed, and at least one attempt at the next count failed. † means a
higher count passed in some attempts and failed in others; the table keeps the
lower count.

† YOLOv10n: seven 720p cameras passed 1 of 2 attempts.

These are near-real-time experimental limits for one pipeline, not guarantees
of lossless 30 FPS. Do not divide idle inference throughput by 30 to infer a
camera limit.

## One-camera visualization and recording

These results use the [same source and settings as EX3](../capacity/matched.md#conditions).
With WebRTC alone, OSD on and a 2 Mbps target, the measured publisher rates were:

| Model | 640×360 FPS | 1280×720 FPS | 1920×1080 FPS |
|---|---:|---:|---:|
| YOLO26n | 30.00 | 30.00 | 30.00 |
| YOLOv10n | 30.00 | 30.00 | 29.95 |
| YOLOv7-tiny | 30.00 | 30.00 | 30.00 |

The input stayed 720p30. These are 20-second publisher observations, not
browser playback or a search for a maximum sustainable frame rate. All 24
WebRTC-enabled cases delivered 29.95–30.00 FPS and met the gap check,
including the OSD-off, bitrate and combined-recording variants. Every case had
a 33 ms maximum gap except YOLOv10n at 1920×1080 (29.95 FPS, 67 ms).

The original near-30 FPS qualification remains separate from achieved rates:

WebRTC must deliver at least 29 FPS, measured at the publisher for the first 20
seconds of sampling. Every Smart Video clip must be H.264 at the mosaic size,
last 9 seconds (±2 seconds), decode at 29 FPS or more and start on a keyframe.
Neither output may have a packet gap over 100 ms (plus 5 ms timing tolerance).

Processing and every requested output met all checks in 27 of 30 output
cases. Three recording cases qualified fewer than four clips: YOLO26n with
WebRTC + Smart Video, OSD off (3 of 4); YOLOv7-tiny with Smart Video alone,
OSD on (3 of 4); and YOLOv7-tiny with WebRTC + Smart Video, OSD off (2 of 4).
Three affected clips decoded at 27.29 FPS with a 933 ms gap and one at
28.83 FPS with a 400 ms gap, despite near-30 FPS processing. These recording
gaps are not a lower-rate visualization result.
See [all per-profile rates and checks](../capacity/matched.md#target-qualification).

## No-output test conditions

The trials used Orin NX 16 GB in MAXN power mode, the highest mode L4T R36.3
offers on this module, with JetPack 6.0 / L4T R36.3, DeepStream 7.0 and
TensorRT 8.6.2.3.
Engines were FP16-enabled, 640x640, with batch size
`min(cameras, 8)`; NvDCF tracking was on, ROI/LCC analytics off, and inference
ran on every frame. TCP RTSP cameras looped staggered copies of one street
clip at 720p30 and 1080p30. Node-RED and WebSocket metadata outputs remained on.

The EX5 encodes output video in hardware. The [matched output conditions](../capacity/matched.md#conditions)
give the separate source and per-profile settings.

The isolated test AIPs were version 7.0.0, built on this target with min/opt/max
batch 1/8/8. FP16 is enabled, not forced for every layer; YOLOv7-tiny includes
EfficientNMS. Engine SHA-256 values captured after these tests:

| Model | SHA-256 |
|---|---|
| YOLO26n | `0cb26f248c60759893471f9966d293b62faa812a7d98bd69183d0c99a7f96802` |
| YOLOv10n | `8add86b6a31ec672381cf5b23d56f62c8cfcb0f30812d1591d039cc67300c85f` |
| YOLOv7-tiny | `c9da0f95ec3f10cc2d5cd213dbfc364a932478a4e884b1d873cf69919842fa5c` |

Per-trial records retain AIP identity/version, not a per-trial engine hash.
These EX5 engines must be rebuilt or independently validated on another GPU.

## Limitations

The no-output tests used repeated copies of one street scene; the matched
output screen used another shared source at one camera. No viewer fan-out, varied/busy
scenes, long thermal soak, multi-camera output limit or multi-pipeline load was
qualified. Junction temperature reached 85.8 °C in the no-output
trials; those tests did not isolate temperature as a cause of the mixed
YOLOv10n results at seven cameras.

## Evidence

- [Trials and samples](capacity.jsonl): 41 trials (43 attempts and 977
  samples), plus 5 search summaries.
- [Matched output evidence](../capacity/matched-ex5.jsonl): 33 one-camera
  observations, used for the output results above.
- Earlier [output checks](capacity-output-v2.jsonl) and
  [WebRTC diagnostics](capacity-outputs.json) are retained for traceability,
  not as the current output reference.
- [Model comparison](comparison.md): accuracy and inference time on this EX5.

To regenerate the capacity summary:

```sh
python3 tools/capacity.py summarize doc/benchmarks/orin-nx-16gb-jp6.0/capacity.jsonl
```
