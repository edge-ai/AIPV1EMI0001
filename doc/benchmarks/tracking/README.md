# EX5 tracker comparison

The same YOLO26n pipeline on an EX5 with six tracker configurations: NvDCF with its visual tracking on the GPU or on the PVA, NvSORT, IOU, and a check that requesting the PVA keeps the CUDA file while the PVA path is not qualified. The [tracking lesson](../../../notebooks/05-tracking.ipynb) explains the trackers and how to read these results.

## Result at a glance

Attempts passed per arm and camera count (– means not tested):

| Arm | 1 camera | 3 cameras | 4 cameras | 5 cameras | 7 cameras | 8 cameras |
|---|---:|---:|---:|---:|---:|---:|
| A | 2/2 | – | 2/2 | – | 2/2 | 2/2 |
| B | 2/2 | – | 2/2 | – | 2/2 | – |
| C | 2/2 | 2/2 | 2/2 | 1/2 | 0/2 | 0/2 |
| D | 2/2 | – | 2/2 | – | 2/2 | – |
| E | 2/2 | – | 2/2 | – | 2/2 | – |

With NvDCF's visual tracking on the PVA (arm C), the pipeline kept 30 FPS in every attempt up to 4 cameras, passed 1 of 2 attempts with 5 cameras and fell below it in every attempt from 7 cameras up; in those attempts the cameras shared 121–162 processed frames per second in total while the GPU had headroom. With 4 cameras, where every arm kept 30 FPS, arm C drew 2.02 W more board power than arm B, the same tracker settings on the GPU, and 1.86 W more than the default arm A, while its GPU load stayed within 2 points of both. No power or GPU saving from the PVA was observed in this workload. Arm A also passed 2/2 with 8 cameras on this clip, while the [EX5 capacity report](../orin-nx-16gb-jp6.0/capacity.md) failed 8 cameras at about 28 FPS with another street clip and analytics off: 8 cameras sit at the edge of an EX5's YOLO26n capacity and depend on the scene, so the published count stays 7.

## Arms

| Arm | Tracker configuration | Visual tracking runs on | Backend requested |
|---|---|---|---|
| A | NvDCF, package default (CUDA): `configs/config_tracker_NvDCF_perf.yml` | GPU | `cuda` |
| B | NvDCF, PVA feature set on CUDA: `configs/config_tracker_NvDCF_pva.yml` with `vpiBackend4DcfTracker: 1` | GPU | `cuda` |
| C | NvDCF, PVA feature set on PVA: `configs/config_tracker_NvDCF_pva.yml` | PVA | `cuda` |
| D | NvSORT, DeepStream sample: DeepStream 7.0 sample `config_tracker_NvSORT.yml` | none (no visual tracker) | `cuda` |
| E | IOU, DeepStream sample: DeepStream 7.0 sample `config_tracker_IOU.yml` | none (no visual tracker) | `cuda` |
| F | NvDCF default with PVA requested: `configs/config_tracker_NvDCF_perf.yml` | GPU | `pva` |

Arms A–E are installed by writing their YAML file into the test AIP's CUDA tracker file; the harness reads the active file back from the running pipeline and discards any trial that did not run the intended configuration. Arm F requests `tracker_backend: pva` with the default files and records whether the pipeline kept the CUDA file.

## Test conditions

| Item | Setting |
|---|---|
| Station | EX5: Jetson Orin NX 16 GB, MAXN power mode, L4T R36.3.0, DeepStream 7.0 |
| AI Processor | This repository's callback, tracker files and YOLO26n engine, installed as a separate test copy. Its registered version is recorded as 7.1.0 in the evidence |
| Detector | Every frame (`interval: 0`); batch size = cameras, at most 8 |
| Tracker | `/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so` at 640×384 |
| Cameras | RTSP, H.264, 1280×720 at 30 FPS: staggered loops of DeepStream's `sample_720p.mp4` |
| Analytics | One line-crossing counter for cars per camera, line from (430, 470) to (1250, 470) |
| Outputs | Metadata to Node-RED and the websocket; no on-screen display, video streaming or recording |
| Load trial | 45 s warm-up, then a 120 s window sampled every 5 s |
| Pass rule | Every camera averages at least 29 processed FPS with no reconnection or inference stall; a PVA arm also fails if the PVA stayed off |
| Count trial | `sample_720p.mp4` played once as a file; cumulative crossings read from the pipeline's metadata websocket |

## Load results

Means over the valid attempts. "Lowest camera FPS" is the slowest camera of the worst attempt.

| Arm | Cameras | Passed | Lowest camera FPS | GPU % | CPU % | Board power W | CPU+GPU+CV W | PVA powered | Video service CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | 2/2 | 30.08 | 46 | 15 | 8.20 | 2.41 | 0% | 76 |
| A | 4 | 2/2 | 30.14 | 61 | 23 | 16.66 | 6.70 | 0% | 111 |
| A | 7 | 2/2 | 30.50 | 92 | 30 | 22.02 | 9.86 | 0% | 168 |
| A | 8 | 2/2 | 29.32 | 96 | 26 | 22.48 | 10.11 | 0% | 125 |
| B | 1 | 2/2 | 30.15 | 44 | 16 | 8.26 | 2.46 | 0% | 74 |
| B | 4 | 2/2 | 30.14 | 58 | 24 | 16.50 | 6.68 | 0% | 117 |
| B | 7 | 2/2 | 30.15 | 89 | 33 | 22.22 | 10.14 | 0% | 177 |
| C | 1 | 2/2 | 30.14 | 43 | 18 | 9.61 | 3.64 | 100% | 95 |
| C | 3 | 2/2 | 30.14 | 56 | 28 | 16.48 | 6.89 | 100% | 146 |
| C | 4 | 2/2 | 30.10 | 60 | 30 | 18.52 | 8.16 | 100% | 179 |
| C | 5 | 1/2 | 27.30 | 64 | 30 | 19.99 | 9.20 | 100% | 158 |
| C | 7 | 0/2 | 17.29 | 61 | 28 | 18.34 | 8.04 | 100% | 148 |
| C | 8 | 0/2 | 16.29 | 60 | 30 | 19.96 | 9.06 | 100% | 144 |
| D | 1 | 2/2 | 30.07 | 50 | 14 | 8.03 | 2.29 | 0% | 64 |
| D | 4 | 2/2 | 30.14 | 58 | 20 | 15.37 | 5.95 | 0% | 101 |
| D | 7 | 2/2 | 30.14 | 81 | 28 | 20.56 | 9.18 | 0% | 135 |
| E | 1 | 2/2 | 30.10 | 44 | 14 | 8.23 | 2.39 | 0% | 44 |
| E | 4 | 2/2 | 30.14 | 57 | 21 | 15.41 | 5.99 | 0% | 96 |
| E | 7 | 2/2 | 30.14 | 79 | 27 | 20.53 | 9.15 | 0% | 145 |

![Mean GPU load and board power per arm with 4 cameras](ex5.svg)

## Line-crossing counts

| Arm | Crossings counted, per attempt |
|---|---|
| A | 20, 20 |
| B | 20, 20 |
| C | 20, 20 |
| D | 21, 21 |
| E | 17, 17 |
| F | 20, 20 |

The four NvDCF arms (A, B, C and F) counted the same crossings. There is no hand-counted reference for this clip, so the table shows agreement between trackers, not accuracy.

## Metrics

| Column | Source |
|---|---|
| GPU % | `tegrastats` GR3D busy share at the current GPU clock. The clock drops under light load, so compare low loads by power instead |
| CPU % | `tegrastats` mean over all CPU cores |
| Board power W | `tegrastats` `VDD_IN`, the module's input power |
| CPU+GPU+CV W | `tegrastats` `VDD_CPU_GPU_CV`, the rail that also feeds the PVA |
| PVA powered | Share of the window during which the PVA's runtime power management reported it active. It shows use, not load |
| Video service CPU % | CPU use of the video-streaming container, where 100% is one core |

## Excluded trial

One IOU attempt with one camera was discarded and repeated: a separate PVA capability probe ran on the station during its sampling window, so the PVA was powered in a trial that should not use it. The published evidence keeps only valid trials.

## Limits

- Only an EX5 was measured. An EX3 has no PVA, and its tracker costs were not measured.
- One scene. The PVA's work grows with the number of tracked objects, so its limit depends on the scene.
- One or two attempts per arm and camera count.
- The PVA counter shows that the PVA was powered, not how busy it was.

## Reproduce

Run on the station host, from a checkout of this repository, against a separate test copy of the AIP whose tracker files the harness may rewrite. Results go to `tmp/benchmarks/tracking`:

```sh
mkdir -p tmp/benchmarks/tracking
OUT=tmp/benchmarks/tracking/ex5.jsonl
STATION="--api http://VIDEO-API:PORT --aip AIPV1EMI90XX --aip-dir AIP_DIR"
python3 tools/tracking.py preflight $STATION
python3 tools/tracking.py count $STATION --device ex5-orin-nx-16gb-maxn \
    --arms A,B,C,D,E,F --media-file sample_720p.mp4 --out $OUT
python3 tools/tracking.py load $STATION --device ex5-orin-nx-16gb-maxn \
    --rtsp-template 'rtsp://VCAM:PORT/trk{index:02d}' --n 1,4,7 --out $OUT
python3 tools/tracking.py summarize $OUT
python3 tools/tracking.py publish $OUT > tmp/benchmarks/tracking/ex5-public.jsonl
python3 tools/tracking.py chart $OUT --cameras 4 > tmp/benchmarks/tracking/ex5.svg
```

[`ex5.jsonl`](ex5.jsonl) holds one record per valid trial, without station identifiers or clock times.
