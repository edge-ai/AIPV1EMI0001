# AIPV1EMI0001 — User Manual

YOLO object detector for the EdgeAI Station: real-time detection of
**`car`**, **`person`** and **`truck`**, with ROI
(region of interest) and LCC (line crossing counter) analytics. The package
carries all three detectors (YOLOv7-tiny, YOLOv10n and YOLO26n) and each pipeline runs one of them,
chosen with the `model_flavor` option;
the [model comparison](../notebooks/04-compare-models.ipynb) explains the differences.
The manifest allows up to 8 inputs; [measured EX3/EX5 camera capacity](benchmarks/capacity/README.md)
depends on the detector, frame rate and pipeline settings. A video-quality failure
is not a detection camera limit. The prebuilt EX5 engines and its accuracy/latency
measurements do not qualify the same engine or performance on EX3.

## Requirements

- EdgeAI Station (EX3 / EX5 / EX7 targets) — Jetson platforms only, x86 NVIDIA GPU hosts are not supported
- A TensorRT engine compatible with the station GPU and runtime (see [engine files](#tensorrt-engine-files))
- A valid AIP license on the station

## Installation

1. Download the release archive (`AIPV1EMI0001-<version>-<jetpack>-arm64-all.tar.gz`)
   from the [GitHub releases](https://github.com/edge-ai/AIPV1EMI0001/releases).
2. Upload it to the station: **AI Processors** page → **Upload**, or via the API
   (`POST /aiprocessor/upload`).
3. Create a pipeline that uses the AIP. No Triton registration is needed: inference
   runs inside the DeepStream pipeline (`nvinferserver`).

The archive is for running the AIP; it does not include the tutorial notebooks.
To build from source, [choose a model](../README.md#choose-a-model) and follow its
build notebook in the repository checkout.

## Configuration

### Where model settings live

The [v7.2.0 manifest](../manifest.json) describes **one AIP that carries all three
detectors**. Each pipeline runs one of them, chosen with the `model_flavor` AI Processor
option in [`options.json`](../options.json):

| `model_flavor` | Detector | Engine |
|---|---|---|
| `yolo26` (default) | YOLO26n | `yolo26-fp16-1x8x8.engine` |
| `yolov10` | YOLOv10n | `yolov10-fp16-1x8x8.engine` |
| `yolov7` | YOLOv7-tiny | `yolov7-fp16-1x8x8.engine` |

Set the option in the pipeline's AI Processor settings. Pipelines are independent, so
two pipelines can run different detectors at the same time; each GPU engine is loaded
only by the pipelines that select it. Changing the option takes effect when the
pipeline is stopped and started again: a running pipeline keeps the detector it started with.

**How it works.** MS3 gives every pipeline a private copy of the AI Processor and starts
the [callback](../callback.py) before it reads the DeepStream and Triton configurations.
`initialize()` delegates to [`aip_utils/model_flavor.py`](../aip_utils/model_flavor.py),
which validates the selected configuration and engine, then copies the chosen flavor's
`configs/config_infer_primary_detector_<id>.txt` and `configs/triton_<id>.pbtxt`
over `configs/config_infer_primary_detector.txt` and
`config.pbtxt` of the model directory named in the manifest (`models/AIPV1EMI0001_Yolo_Detector`)
in that copy. The package's own files stay as shipped, and they already describe the default flavor.

**When a flavor cannot be selected.** MS3 rejects an unknown value when the option is
changed on an existing pipeline (HTTP 422, which the UI avoids by offering only the
allowed values). A value in a pipeline's creation or import payload is not rejected:
MS3 logs a warning and uses the default, `yolo26`. If the value is valid but the
flavor is not packaged, or its engine is missing, the callback fails to start: MS3
sets `callback:state` to `disabled` and reports the reason in `callback:probe:last_error`
of the pipeline status, so the pipeline produces no callback data instead of data
from a model nobody asked for. The video pipeline itself still starts and runs the
default detector, so check the callback status before trusting a flavor
change. Archives built from one build notebook carry only that notebook's engine; use
`bin/build.sh all` (or the release archive) to run every flavor.

`options.json` also exposes `tracker_backend`, described in the table below. It defaults
to `cuda`; `auto` and `pva` currently keep CUDA selected until NvDCF PVA execution is
qualified on the supported station runtime.

| What you want to change | Where to change it |
|---|---|
| One detector's engine or inference settings | Edit [`flavors/<id>/`](../flavors/): `flavor.json` describes the model and engine; the `.txt` and `config.pbtxt` files configure DeepStream and Triton. |
| CUDA tracking or counting for every detector | Edit the shared [`configs/config_tracker_NvDCF_cuda.yml`](../configs/config_tracker_NvDCF_cuda.yml) and copy it to [`configs/config_tracker_NvDCF_perf.yml`](../configs/config_tracker_NvDCF_perf.yml), or edit [`callback.py`](../callback.py). Each pipeline start copies the CUDA file over the active `perf` file, so an edit made only to `perf` is lost. The shared class list lives in [`labels-rev3.txt`](../models/AIPV1EMI0001_Yolo_Detector/labels-rev3.txt). |
| Tracker backend | Set `tracker_backend` in the packaged `options.json` to `cuda`, `auto` or `pva`; changes apply after restarting the pipeline. CUDA remains the safe fallback if PVA support, qualification or configuration checks fail. The PVA YAML is a candidate and has not been hardware-qualified. The [tracking lesson](../notebooks/05-tracking.ipynb) explains the backends and their measured costs. |
| Model and tracker selection in another AIP | Copy [`aip_utils/`](../aip_utils/) next to that AIP's `callback.py`, list each Python file in its `.include`, and follow the instructions in [`model_flavor.py`](../aip_utils/model_flavor.py) and [`tracker_backend.py`](../aip_utils/tracker_backend.py). The model helper expects the configuration layout above and matching packaged engines. Import the helpers at the top of `callback.py`: the AIP folder is importable only while the callback loads, and a missing file stops the callback from loading. Avoid generic package names such as `common`, which the station runtime already uses for `common.logmanager`. |

For example, in a **development checkout**, `python3 tools/flavors.py use yolov10` makes
YOLOv10n the **default flavor**: it copies that flavor's inference settings into
`configs/config_infer_primary_detector.txt` and `models/.../config.pbtxt`, writes the
per-flavor `config_infer_primary_detector_<id>.txt` and `triton_<id>.pbtxt` copies for
every flavor, and updates the default in `options.json`, the manifest, store metadata and
weights license. [`bin/build.sh`](../bin/build.sh) does this before every build:
`bin/build.sh <id>` adds that flavor's engine, `bin/build.sh all` builds every engine, and
engines already present are kept. These generated copies are git-ignored, so a fresh
clone has only the shared tracker config and class list there until you select or build a
model. Don't edit the copies by hand: the next selection overwrites them. By default the
DeepStream configs set a confidence threshold of 0.35 and NMS IoU of 0.65.
`python3 tools/flavors.py list` shows the default (`*`), and
`python3 tools/flavors.py check` checks that the files match the recipes.
Selection alone does not build an engine or install a package. The
[YOLOv10n notebook](../notebooks/02-build-yolov10.ipynb) builds the engine,
exports the package and shows how to verify the registered detector.

The [camera benchmarks](benchmarks/capacity/README.md) use separate **test IDs**
so the three builds can stay installed without replacing the existing AIP.
Each trial runs just one detector on its target device. A *profile* means
No output, WebRTC, Smart Video, or WebRTC + Smart Video, not another AIP to
install. The matched one-camera screen includes OSD-on and OSD-off variants;
`-osd` names the profiles with detection overlays enabled. The benchmark reports
camera processing rate separately from the quality of the video delivered or
saved. The camera-count tests used 30 FPS H.264 RTSP inputs: 1280×720 on both
stations, plus a separate 1920×1080 input test on EX5 only. All three detectors
used a 640×640 model input. The matched output tests kept the camera at
1280×720 and varied the encoded output settings; they do not establish a
multi-camera limit with video output enabled.

## Node-RED dashboard

The AIP archive contains a Node-RED project in `logic/` and an offline Vue 3
UIBuilder application in `dashboard/`. The dashboard shows:

- the pipeline video stream (HLS or WebRTC, selected automatically from the
  enabled pipeline outputs, with HLS precedence as in the station web UI);
- live `car`, `person`, and `truck` counts;
- a combined or per-source view;
- ROI and line-crossing counts when those analytics are configured.

Dashboard deployment is separate from the build notebook. To activate it:

1. Make sure the Node-RED runtime loads `@edgematrix/node-red-contrib-eais`
   0.7.10 and UIBuilder. Do not install the legacy
   `@edge-ai/node-red-contrib-eais` alongside it: both register the same node
   types. Have the station administrator arrange the migration and any restart;
   see [`logic/README.md`](../logic/README.md).
2. From the AIP directory in a station App-Builder terminal (or the extracted
   package in an environment sharing Node-RED's project directory), run
   `bash bin/install-nodered-project.sh --pipeline <pipeline-id>`. It creates
   the project `nodered-aipv1emi0001-dashboard` under `/data/projects/`
   (override with `NODE_RED_PROJECTS_DIR`), installs the dashboard's browser
   libraries and makes the project a git repository. Add `--force` to replace
   an existing copy. It does not install Node-RED runtime nodes.
3. In the Node-RED editor, open the project (☰ → **Projects** → **Open**).
   Check that **AIPV1EMI0001 callback** selects the pipeline running this AIP,
   and deploy.
4. Open `https://<station>/ms5/aipv1emi0001_dash/` and assign
   `aipv1emi0001_dash` to the required users in Accounts management.

No CDN is used. Vue and `hls.js` are installed from the bundled lock file and
served through UIBuilder's local vendor route.

`flows_cred.json` is intentionally excluded from the archive. For credentials,
set Node-RED's `credentialSecret` through the station's deployment environment
and allow Node-RED to create the credential file locally. Do not commit or
redistribute that file.

## Callback output (metadata contract)

Downstream Node-RED flows consume the callback output. The payload shape depends on
the pipeline's merge/push configuration:

### Passthrough mode (merge disabled)

The probe result is published directly — one message per batch, a list with one
entry per input source:

```json
[
  {
    "source_id": 0,
    "available": true,
    "frame_num": 1234,
    "num_obj_meta": 3,
    "ntp_timestamp": 1760000000000,
    "obj_counter": [2, 1, 0],
    "objInROIcnt": {"roi_label": 2},
    "objLCCurrCnt": {"line_label": 1},
    "objLCCumCnt": {"line_label": 42}
  }
]
```

- `obj_counter` — per-class detection counts in this frame, ordered as
  `["car", "person", "truck"]` (the `labels-rev3.txt` order).
- `objInROIcnt` / `objLCCurrCnt` — per-label counts from the ROI / LCC analytics
  plugins (`{}` when no analytics values were reported for the frame).
- `objLCCumCnt` — per-line running total of crossings since the pipeline
  started, the counter drawn on the video.

### Merge mode (merge enabled, default 1 s window)

`merge_and_analyze()` aggregates the window per source ID:

```json
{
  "0": {
    "source_id": 0,
    "available": true,
    "frame_number_from": 1200,
    "frame_number_to": 1234,
    "ntp_timestamp_from": 1759999999000,
    "ntp_timestamp_to": 1760000000000,
    "obj_counter": {
      "car":    {"max_val": 4, "min_val": 1, "mean_val": 2, "median_val": 2, "count_val": 68},
      "person": {"max_val": 2, "min_val": 0, "mean_val": 1, "median_val": 1, "count_val": 30},
      "truck":  {"max_val": 1, "min_val": 0, "mean_val": 0, "median_val": 0, "count_val": 5}
    },
    "analytics_obj_cnt": {
      "objInROIcnt":  {"roi_label":  {"max_val": 2, "min_val": 0, "sum_val": 40}},
      "objLCCurrCnt": {"line_label": {"max_val": 1, "min_val": 0, "sum_val": 3}},
      "objLCCumCnt":  {"line_label": {"max_val": 45, "min_val": 42, "last_val": 45}}
    }
  }
}
```

`available` is true if the source had at least one frame in the window. If it
had no frames, timestamps and each class statistic are `null` and analytics maps
are empty. In passthrough mode, the missing source has `available: false`,
`null` frame fields, an `obj_counter` array of `null` values and `null`
analytics fields. Missing frames within an otherwise available window are
excluded; they do not become zero observations. On station runtimes that
provide configured input IDs, only those IDs are reported, even when they are
sparse or the batch capacity is larger. Without that mapping, the callback
falls back to the batch's reported source slots.

Class `count_val` is the sum of per-frame counts, not a unique-object count;
the mean and median are rounded to the nearest integer. ROI and line-crossing
statistics include only values reported for that label. `objLCCumCnt` reports
`last_val`, the latest running total in the window, instead of a sum. A label absent from the
window is omitted, which does not establish whether an analytic is configured.
The dashboard's all-source totals sum per-source maxima, not necessarily
simultaneous observations; if a source is unavailable those totals are `N/A`.

With periodic push enabled, multiple merge results are batched into time-windowed
records (`since` / `until` / `data`). Inspect a live message with a Node-RED debug
node before writing downstream bindings. If callbacks stop entirely, no new
availability update is emitted: monitor the metadata timestamp and station
pipeline health separately.

## Model

The package carries all three detectors. Every flavor is the publisher's official
COCO-pretrained model at 640×640, exposed as three classes: COCO `car` → `car`,
`person` → `person`, `truck` → `truck`. The other 77 COCO classes are discarded by the
parser, so the model is a general detector for these three classes rather than a model
trained for one scene.

| Flavor | Model | Output head | Weights licence |
|---|---|---|---|
| `yolov7` | YOLOv7-tiny, WongKinYiu et al., CVPR 2023 | Anchors, NMS inside the ONNX graph (`EfficientNMS_TRT`) | GPL-3.0 |
| `yolov10` | YOLOv10n, Tsinghua University, NeurIPS 2024 | NMS-free, 300 candidates | AGPL-3.0 |
| `yolo26` | YOLO26n, Ultralytics | NMS-free, 300 candidates | AGPL-3.0 |

- Engine: TensorRT FP16, dynamic batch 1–8, built on the station from the ONNX export;
  see the build notebooks.
- Tracker: NVIDIA NvDCF
- Licences: see the README. The weights' licence text ships as `LICENSE.weights`.

### TensorRT engine files

The [Hugging Face model repository](https://huggingface.co/Edgematrix-JP/AIPV1EMI0001/tree/ae3bd8c672013b3bb04a9af262130dcbaa41a109/orin-nx-16gb-jp6.0) provides the three TensorRT engines tested on the station. Each download is pinned to an immutable Hub commit and its checksum is recorded in the corresponding flavor configuration. EAIS Tools packages every `.engine` from `models/AIPV1EMI0001_Yolo_Detector/1/`.

An engine depends on the station software, not on the AIP version. These engines are for **EdgeAI Station Update Pack 8** (JetPack 6.0 / L4T R36.3.0). Every AIP release built for that environment uses the same files, so you can keep a copy you downloaded earlier when you update the AIP, or use a download made for another AIP version.

| Flavor | Deployment engine filename | SHA-256 |
|---|---|---|
| `yolo26` | [`yolo26-fp16-1x8x8.engine`](https://huggingface.co/Edgematrix-JP/AIPV1EMI0001/resolve/ae3bd8c672013b3bb04a9af262130dcbaa41a109/orin-nx-16gb-jp6.0/yolo26-fp16-1x8x8.engine) | `0cb26f248c60759893471f9966d293b62faa812a7d98bd69183d0c99a7f96802` |
| `yolov10` | [`yolov10-fp16-1x8x8.engine`](https://huggingface.co/Edgematrix-JP/AIPV1EMI0001/resolve/ae3bd8c672013b3bb04a9af262130dcbaa41a109/orin-nx-16gb-jp6.0/yolov10-fp16-1x8x8.engine) | `8add86b6a31ec672381cf5b23d56f62c8cfcb0f30812d1591d039cc67300c85f` |
| `yolov7` | [`yolov7-fp16-1x8x8.engine`](https://huggingface.co/Edgematrix-JP/AIPV1EMI0001/resolve/ae3bd8c672013b3bb04a9af262130dcbaa41a109/orin-nx-16gb-jp6.0/yolov7-fp16-1x8x8.engine) | `c9da0f95ec3f10cc2d5cd213dbfc364a932478a4e884b1d873cf69919842fa5c` |

Built for Jetson Orin NX 16 GB, JetPack 6.0 / L4T R36.3.0, CUDA 12.2, TensorRT 8.6.2.3 and DeepStream 7.0. Input is 640×640; batch profile is 1 / 8 / 8; FP16 is enabled, not forced on every layer. The compact anchor-based model’s engine includes EfficientNMS; the other two use NMS-free output heads. Engines are hardware- and runtime-specific; rebuild for a different target.

For local builds, each model notebook still explains how to export the official COCO weights and compile an engine with `bin/build.sh`. The GitHub release workflow downloads and verifies each flavor’s pinned engine asset and packages all of them; the accuracy benchmark’s raw FP16 engines are not deployment replacements.
