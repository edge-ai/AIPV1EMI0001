# Same-camera video output on EX3 and EX5

This test asks whether one camera can sustain both detection and the requested
video output. Both stations read the same 120-second loop of traffic footage,
with the same settings for each of three models and eleven profiles.
**Both processed about 30 FPS in every run.** Visualization throughput is
reported separately from the near-30 FPS qualification: slower video is not
the same as no video.

**What rate can EX3 deliver?** With WebRTC alone, overlays on and a 2 Mbps
target, the three models delivered **28.80–29.40 FPS at 640×360**,
**22.04–22.74 FPS at 1280×720**, and **15.90–16.63 FPS at 1920×1080**.
The highest observed EX3 rate in the screen was **29.40 FPS**, with YOLO26n at
640×360; YOLOv10n and YOLOv7-tiny reached 28.80 FPS at that size. At 720p,
turning overlays off raised the rate to 24.49–25.24 FPS; a 1 or 4 Mbps target
instead of 2 Mbps gave 21.54–24.48 FPS. These are averages over a 20-second
publisher probe, not proven maximum sustainable rates. The input stayed
720p30; only the output settings changed.

For example, YOLOv10n's 28.80 FPS preview at 640×360 missed the 29 FPS
qualification threshold, but still delivered video, with a 67 ms maximum gap.
At 720p, YOLO26n delivered 24.49 FPS with overlays off (100 ms maximum gap)
and 22.54 FPS with them on (167 ms): the first missed only the rate check,
the second both the rate and continuity checks. A lower FPS target might suit
an application, but average FPS alone does not prove smooth playback.
Lower-rate operation was not separately qualified.

**What missed on EX5?** WebRTC delivered 29.95–30.00 FPS in all 24 publisher
runs and met every check. The three misses were recordings, each with one or
two affected clips out of four: YOLO26n with WebRTC and Smart Video, OSD off
(3 of 4 clips passed); YOLOv7-tiny with Smart Video alone, OSD on (3 of 4);
and YOLOv7-tiny with WebRTC and Smart Video, OSD off (2 of 4). Three affected
clips decoded at 27.29 FPS with a 933 ms gap, and the fourth at 28.83 FPS with
a 400 ms gap. These are recording-quality defects in the measured clips, not
a slower visualization rate.

The original qualification thresholds remain unchanged:

| What met the threshold | EX3 | EX5 |
|---|---:|---:|
| Input processing (all runs) | 33/33 | 33/33 |
| WebRTC publisher (runs with WebRTC enabled) | 1/24 | 24/24 |
| Smart Video (individual clips) | 3/48 | 44/48 |
| Processing and every requested output (runs with video output) | 1/30 | 27/30 |

These are one-camera observations, **not camera limits**. The
[multi-camera capacity searches](README.md#cameras-per-pipeline) used
different scenes and are reported separately.

## Conditions

| | Shared setting |
|---|---|
| Input | One TCP RTSP publisher, streaming an H.264 High, yuv420p, 1280×720 file at 30 FPS in real time, without re-encoding |
| Source identity | File video bitrate 2,161,488 bits/s; SHA-256 `1b8bcc7b27fba4806be975f1ab96517a7f4b2cc0be67272a44f39368414048a5` |
| Inference | AIP 7.0.0, batch size 1 requested, inference every frame, tracking on, analytics off, Node-RED and WebSocket metadata on |
| Software | JetPack 6.0 / L4T R36.3.0, DeepStream 7.0, TensorRT 8.6.2.3, GStreamer 1.20.3, ffprobe 4.4.2 |
| Sampling | 45-second warm-up, then 120 seconds per run; processed FPS sampled every 5 seconds |
| Outputs | [Exact per-profile settings](README.md#matched-one-camera-test); bitrate is the encoder target, not measured network throughput |

MS3 0.32.0 application code ran on both stations: EX3 used the
`ms3-36.3.0-v0.32.0` release image; EX5 used an `ms3-36.3.0-develop` image
whose application source matched v0.32.0 apart from its version string. Each
station's MS3 container ran the same image throughout its screen. These
measurements must not be relabeled as results for a different software
release without a new run.

The source clip is not distributed with this repository. Its hash identifies
the workload but does not provide a way to obtain it. The per-trial evidence
also does not include an immutable container digest or the engine SHA-256;
the `develop` tag is mutable. The tables can be regenerated from the published
JSONL, and the method can be repeated with a suitable clip of your own, but
exact-workload reproduction is not possible from these artifacts alone.
Record the source file, container digest and engine hashes for any independent
comparison rather than assuming that matching version labels imply identical builds.

The EX3 is an Orin Nano 8 GB at 15 W with software video encoding; the EX5 is
an Orin NX 16 GB in MAXN mode with hardware video encoding. The source file and
settings match, but the runs do not start on a synchronized frame: the
20-second publisher probes and triggered clips can cover different parts of
the same loop. This
comparison does not isolate the effect of the encoder or of any single hardware
difference. The station API returned the saved input, processor and output
settings, but not the effective batch size.

## Measurements

33 of 33 matched one-camera cases; one run per station in each case.

### Visualization throughput

WebRTC only, OSD on, 2 Mbps target; input stays 1280x720 at 30 FPS. These are publisher rates over the first 20 seconds of sampling, not browser playback or proven maximum sustainable rates.

| Model | Output size | ex3-orin-nano-8gb-15w delivered FPS | ex5-orin-nx-16gb-maxn delivered FPS |
|---|---|---:|---:|
| YOLOv7-tiny | 1280x720 | 22.04 | 30.00 |
| YOLOv7-tiny | 640x360 | 28.80 | 30.00 |
| YOLOv7-tiny | 1920x1080 | 16.63 | 30.00 |
| YOLOv10n | 1280x720 | 22.74 | 30.00 |
| YOLOv10n | 640x360 | 28.80 | 30.00 |
| YOLOv10n | 1920x1080 | 15.90 | 29.95 |
| YOLO26n | 1280x720 | 22.54 | 30.00 |
| YOLO26n | 640x360 | 29.40 | 30.00 |
| YOLO26n | 1920x1080 | 16.63 | 30.00 |

### Target qualification

The 30 FPS target allows a 29 FPS minimum and a 100 ms maximum packet gap (+5 ms tolerance). Every requested output must meet its checks; clips must also start on a keyframe. A target miss does not mean no video was produced. Read the achieved rate and gaps separately.

| Model | Profile | ex3-orin-nano-8gb-15w | ex5-orin-nx-16gb-maxn |
|---|---|---|---|
| YOLOv7-tiny | `base` | 30.09 processed FPS; Target met | 30.08 processed FPS; Target met |
| YOLOv7-tiny | `webrtc` | 30.15 processed FPS; 25.24 delivered FPS, 133 ms max gap; Target missed | 30.05 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv7-tiny | `webrtc-osd` | 30.15 processed FPS; 22.04 delivered FPS, 167 ms max gap; Target missed | 30.15 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv7-tiny | `evt` | 30.12 processed FPS; 1/4 clips qualified, 27.01-29.34 decoded FPS, 100 ms max gap, 4/4 keyframe starts; Target missed | 30.15 processed FPS; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLOv7-tiny | `evt-osd` | 30.10 processed FPS; 0/4 clips qualified, 25.08-28.34 decoded FPS, 933 ms max gap, 4/4 keyframe starts; Target missed | 30.14 processed FPS; 3/4 clips qualified, 27.29-30.00 decoded FPS, 933 ms max gap, 4/4 keyframe starts; Target missed |
| YOLOv7-tiny | `webrtc+evt-osd` | 30.14 processed FPS; 23.44 delivered FPS, 133 ms max gap; 0/4 clips qualified, 26.01-28.45 decoded FPS, 133 ms max gap, 4/4 keyframe starts; Target missed | 30.02 processed FPS; 30.00 delivered FPS, 33 ms max gap; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLOv7-tiny | `webrtc-osd-1M` | 30.14 processed FPS; 24.48 delivered FPS, 133 ms max gap; Target missed | 30.15 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv7-tiny | `webrtc-osd-4M` | 30.13 processed FPS; 22.27 delivered FPS, 167 ms max gap; Target missed | 30.15 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv7-tiny | `webrtc-osd-640x360` | 30.15 processed FPS; 28.80 delivered FPS, 100 ms max gap; Target missed | 30.13 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv7-tiny | `webrtc-osd-1920x1080` | 30.15 processed FPS; 16.63 delivered FPS, 233 ms max gap; Target missed | 30.12 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv7-tiny | `webrtc+evt` | 30.15 processed FPS; 24.59 delivered FPS, 167 ms max gap; 0/4 clips qualified, 27.68-28.23 decoded FPS, 100 ms max gap, 4/4 keyframe starts; Target missed | 30.08 processed FPS; 30.00 delivered FPS, 33 ms max gap; 2/4 clips qualified, 27.29-30.00 decoded FPS, 933 ms max gap, 4/4 keyframe starts; Target missed |
| YOLOv10n | `base` | 30.09 processed FPS; Target met | 30.11 processed FPS; Target met |
| YOLOv10n | `webrtc` | 30.14 processed FPS; 24.98 delivered FPS, 100 ms max gap; Target missed | 30.15 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv10n | `webrtc-osd` | 30.14 processed FPS; 22.74 delivered FPS, 100 ms max gap; Target missed | 30.08 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv10n | `evt` | 30.12 processed FPS; 0/4 clips qualified, 27.67-28.56 decoded FPS, 133 ms max gap, 4/4 keyframe starts; Target missed | 30.00 processed FPS; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLOv10n | `evt-osd` | 30.05 processed FPS; 1/4 clips qualified, 24.55-29.67 decoded FPS, 867 ms max gap, 4/4 keyframe starts; Target missed | 30.00 processed FPS; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLOv10n | `webrtc+evt-osd` | 30.15 processed FPS; 22.79 delivered FPS, 200 ms max gap; 0/4 clips qualified, 26.57-28.89 decoded FPS, 133 ms max gap, 4/4 keyframe starts; Target missed | 29.99 processed FPS; 30.00 delivered FPS, 33 ms max gap; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLOv10n | `webrtc-osd-1M` | 30.14 processed FPS; 22.69 delivered FPS, 133 ms max gap; Target missed | 29.99 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv10n | `webrtc-osd-4M` | 30.13 processed FPS; 21.54 delivered FPS, 167 ms max gap; Target missed | 30.05 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv10n | `webrtc-osd-640x360` | 30.13 processed FPS; 28.80 delivered FPS, 67 ms max gap; Target missed | 30.00 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLOv10n | `webrtc-osd-1920x1080` | 30.07 processed FPS; 15.90 delivered FPS, 200 ms max gap; Target missed | 30.02 processed FPS; 29.95 delivered FPS, 67 ms max gap; Target met |
| YOLOv10n | `webrtc+evt` | 30.14 processed FPS; 24.39 delivered FPS, 133 ms max gap; 1/4 clips qualified, 26.90-29.23 decoded FPS, 667 ms max gap, 4/4 keyframe starts; Target missed | 30.00 processed FPS; 30.00 delivered FPS, 33 ms max gap; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLO26n | `base` | 30.07 processed FPS; Target met | 30.01 processed FPS; Target met |
| YOLO26n | `webrtc` | 30.15 processed FPS; 24.49 delivered FPS, 100 ms max gap; Target missed | 30.02 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLO26n | `webrtc-osd` | 30.14 processed FPS; 22.54 delivered FPS, 167 ms max gap; Target missed | 30.15 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLO26n | `evt` | 30.14 processed FPS; 0/4 clips qualified, 24.48-28.78 decoded FPS, 933 ms max gap, 4/4 keyframe starts; Target missed | 30.00 processed FPS; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLO26n | `evt-osd` | 30.01 processed FPS; 0/4 clips qualified, 27.01-28.56 decoded FPS, 167 ms max gap, 4/4 keyframe starts; Target missed | 30.03 processed FPS; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLO26n | `webrtc+evt-osd` | 30.14 processed FPS; 21.44 delivered FPS, 133 ms max gap; 0/4 clips qualified, 26.01-28.34 decoded FPS, 733 ms max gap, 4/4 keyframe starts; Target missed | 30.00 processed FPS; 30.00 delivered FPS, 33 ms max gap; 4/4 clips qualified, 30.00-30.00 decoded FPS, 33 ms max gap, 4/4 keyframe starts; Target met |
| YOLO26n | `webrtc-osd-1M` | 30.14 processed FPS; 22.44 delivered FPS, 133 ms max gap; Target missed | 30.07 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLO26n | `webrtc-osd-4M` | 30.14 processed FPS; 22.93 delivered FPS, 167 ms max gap; Target missed | 30.08 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLO26n | `webrtc-osd-640x360` | 30.14 processed FPS; 29.40 delivered FPS, 100 ms max gap; Target met | 30.14 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLO26n | `webrtc-osd-1920x1080` | 30.06 processed FPS; 16.63 delivered FPS, 200 ms max gap; Target missed | 30.13 processed FPS; 30.00 delivered FPS, 33 ms max gap; Target met |
| YOLO26n | `webrtc+evt` | 30.14 processed FPS; 24.09 delivered FPS, 133 ms max gap; 0/4 clips qualified, 27.45-28.89 decoded FPS, 100 ms max gap, 4/4 keyframe starts; Target missed | 30.02 processed FPS; 30.00 delivered FPS, 33 ms max gap; 3/4 clips qualified, 27.29-30.00 decoded FPS, 933 ms max gap, 4/4 keyframe starts; Target missed |

## Reading the results

**Processed FPS** is the camera's mean processing rate, not the frame rate of
the resulting video. **Delivered FPS** measures packets at the WebRTC
publisher over 20 seconds, not playback in a browser. **Clips qualified** counts
the Smart Video clips that met the decoded-frame-rate, keyframe and gap checks;
the table also gives their decoded FPS range and largest gap.
**Target met** requires every enabled output and the processing check to pass.
It is not a separate verdict on whether a slower preview is useful. See the
[thresholds](README.md#one-camera-output-checks).

Each row is one valid observation on each station, not a repeatability claim.
Each has 24 processing samples; each recording run has four clips.

Measured FPS and gap misses in valid runs count as results. On EX3, the
640×360 rates sit at the 29 FPS threshold, so one short run cannot settle
whether that size qualifies. A repeatable visualization rate requires
independent runs and longer publisher and browser measurements; this screen
does not establish one.

## Reproduce the table

The [EX3 evidence](matched-ex3.jsonl) and [EX5 evidence](matched-ex5.jsonl)
contain the source fingerprint, checked pipeline settings, processing summary
and enabled video measurements for each row. No station access is required
to compare them:

```sh
python3 tools/capacity.py compare-matched \
  doc/benchmarks/capacity/matched-ex3.jsonl \
  doc/benchmarks/capacity/matched-ex5.jsonl
```
