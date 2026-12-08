# Building AI Processors for the EdgeAI Station

Learn how to build and deploy an **AI Processor (AIP)** on the [EdgeAI Station](https://edgematrix.com). This training uses `AIPV1EMI0001`, a working object-detection application, to demonstrate model integration, business logic and a dashboard. You choose the YOLO model that fits your application and licensing requirements.

**AIP source version: 7.2.0** ([manifest](manifest.json), [changelog](CHANGELOG.md)). Use the notebooks in this checkout for the tutorials. For installable packages, see [published releases](https://github.com/edge-ai/AIPV1EMI0001/releases).

![YOLO object detection for traffic and industrial environments](doc/assets/hero.jpg)

## What is an AI Processor?

An AI Processor is a deployable application package for the EdgeAI Station, not just a model file. It brings together three layers:

| Layer | Role |
|---|---|
| **AI models** | Perform primary inference, or combine primary and secondary inference, such as object detection followed by classification. Model configuration and a Python callback turn inference results into application data. |
| **Business logic** | Node-RED flows use the [EdgeAI Station Node-RED library](https://www.npmjs.com/package/@edgematrix/node-red-contrib-eais) to consume inference data, apply application rules and interact with station services. |
| **Dashboard** | A web interface presents results and application controls. [UIBuilder](https://github.com/TotallyInformation/node-red-contrib-uibuilder), a third-party open-source Node-RED project, connects the interface to the flows. |

The station provides the video-pipeline runtime. An AIP supplies the models, configuration and application components needed for its use case; a dashboard can be included when a user interface is needed.

## What this training covers

The example detects and tracks **cars, people and trucks** in camera feeds or video files using **one primary YOLO detector per pipeline**. NVIDIA DeepStream decodes the video, runs the TensorRT engine of the selected model through Triton, and tracks detections. The shared [callback](callback.py) reports object counts and configured region-of-interest and line-crossing analytics.

The build notebooks focus on exporting official pretrained weights to ONNX, building a TensorRT engine, configuring inference and its parser, then packaging and testing the AIP. The comparison notebook shows how to assess accuracy, inference time and camera capacity. The [tracking lesson](notebooks/05-tracking.ipynb) explains DeepStream's trackers, this AIP's NvDCF settings and when the EX5's Programmable Vision Accelerator (PVA) helps. No model training is required.

The included [Node-RED business logic](logic/) normalizes callback data for the [UIBuilder dashboard](dashboard/), which displays video and counts by camera. These provide a working integration; [dashboard setup](doc/USER_MANUAL.md#node-red-dashboard) is separate from the model build lessons. Secondary-inference chains, custom model training, and comprehensive business-logic or dashboard authoring are not covered by these notebooks.

## Choose a model

The supported build recipes are [YOLOv7-tiny](notebooks/01-build-yolov7.ipynb), [YOLOv10n](notebooks/02-build-yolov10.ipynb) and [YOLO26n](notebooks/03-build-yolo26.ipynb). Choose according to your application, accuracy and latency targets, hardware constraints and deployment requirements. [Measured results](#measured-results) show accuracy and inference time on EX5, plus camera capacity and output quality on both EX5 and EX3.

**Review the selected model's license before building or deploying it.** Model code and pretrained weights have licensing terms separate from this repository's application code. Check that those terms match your intended use and distribution requirements; see [Licenses](#licenses).

**This example builds one AIP that carries all three detectors.** The folders under [`flavors/`](flavors/) are build recipes, not separate AIPs. A full build (`bin/build.sh all`) packages every engine, and each pipeline picks one with the `model_flavor` AI Processor option (`yolo26` by default, or `yolov10` or `yolov7`), so you can compare models on the same `AIPV1EMI0001` ID, business logic and dashboard. A build notebook builds only its own engine; that archive can run just that flavor. The build copies the default model's settings into `configs/` and `models/`, where the station expects them. See [model selection and package details](doc/USER_MANUAL.md#where-model-settings-live).

## Get started

**New to AI Processor development?** Start with [Getting Started with Edge AI Processor Development](notebooks/00-presentation.ipynb), a computer-vision guide by [Antoine SAUVAGE](https://github.com/antowan). No hardware is needed to read the introduction.

**To build**, open an App-Builder (Jupyter) terminal on a development station. The reference stack is JetPack 6.0, TensorRT 8.6 and DeepStream 7.0. If the project isn't already installed:

```bash
cd /data/aip && git clone https://github.com/edge-ai/AIPV1EMI0001.git
```

Open the build notebook for your chosen model under `AIPV1EMI0001/notebooks/`. It takes you from pretrained weights to an installable package, then tests it on sample video. Don't build over an AIP that is already in use.

Follow the notebook's **isolated AIP tutorial kernel** setup first. It keeps the station's NVIDIA GPU packages while selecting compatible NumPy/OpenCV versions; do not downgrade shared station packages to resolve a notebook import error. Optional model measurements verify TensorRT Python bindings against the station SDK and, if absent, extract the matching NVIDIA package under `tmp/` without installing system packages.

The build notebooks request that kernel by default. Updating the checkout does not switch an already open notebook's kernel; use **Kernel > Change Kernel** before restarting it.

**To install a package or connect the dashboard**, see the [user manual](doc/USER_MANUAL.md).

## Measured results

Use these measurements as one input to model selection, then evaluate on your own hardware and scenes. Results cover two stations: the **EX5** (Jetson Orin NX 16 GB) and the **EX3** (Jetson Orin Nano 8 GB).

The two camera-count columns use **1280×720 input at 30 FPS** (H.264 over RTSP), with video output off. That is the resolution of each incoming stream; the detector processes **640×640** images. EX5 was also tested with **1920×1080** input and sustained the same counts. EX3 was not tested at that resolution.

| Model and build notebook | mAP 50:95, 80 COCO classes (published) | mAP 50:95, car / person / truck | FP16 ms per image (EX5, batch 1) | EX5 cameras, no output | EX3 cameras, no output |
|---|---:|---:|---:|---:|---:|
| [YOLOv7-tiny](notebooks/01-build-yolov7.ipynb) | 37.13 (n/a) | 39.41 | 8.4 | 4 | 3 |
| [YOLOv10n](notebooks/02-build-yolov10.ipynb) | 38.34 (38.5) | 40.54 | 5.5 | 6† | 5 |
| [YOLO26n](notebooks/03-build-yolo26.ipynb) | 39.92 (40.1) | 40.67 | 5.3 | 7 | 5† |

† EX5 YOLOv10n: seven 720p cameras passed 1 of 2 attempts. EX3 YOLO26n: six 720p cameras passed 3 of 7 attempts.

**Accuracy and inference time** were measured on the EX5 (JetPack 6.0, TensorRT 8.6, FP16 engines). Accuracy uses all 5,000 COCO val2017 images; the authors' published score is in brackets. Inference time is for one image on an idle GPU, without decoding or tracking.

**Reading batch results:** batch size is the number of images in one inference request, not a camera count. The [comparison lesson](notebooks/04-compare-models.ipynb) explains how to read per-image and whole-request times, and what the results mean for a one-camera pipeline.

**Camera counts** are per pipeline. Every camera had to average at least **29 processed FPS** over 120 seconds after a 45-second warm-up. A count is reported when it passed at least two attempts, failed none, and the next count failed at least once; † marks a higher count that passed only sometimes. Both stations ran JetPack 6.0 at their highest power mode: MAXN on the EX5 and 15 W on the EX3.

The capacity searches in the table used different scenes. In the separate [same-camera EX3/EX5 comparison](doc/benchmarks/capacity/matched.md), the **input stayed at 1280×720 and 30 FPS** on both stations. Both boxes processed about 30 FPS in all 33 cases, but visualization ran at different rates. With WebRTC alone, overlays on and a 2 Mbps target, EX3 delivered **28.80–29.40 FPS at 640×360**, **22.04–22.74 FPS at 1280×720**, and **15.90–16.63 FPS at 1920×1080** across the three models. EX5 delivered **29.95–30.00 FPS** at all three encoded output sizes.

These are measured publisher rates over 20 seconds, not browser playback or guaranteed maximum sustainable rates. Missing the 30 FPS target does not mean visualization is unavailable: for example, YOLOv7-tiny and YOLOv10n delivered 28.80 FPS at 640×360. Packet gaps and saved-clip quality are reported separately; a lower average alone cannot establish smooth playback.

The [matched report](doc/benchmarks/capacity/matched.md) is the reference for output results; multi-camera output limits have not been established. It keeps the original qualification checks (29+ FPS plus continuity), with 27 of 30 output cases meeting every check on EX5 and 1 of 30 on EX3. EX5's three misses concerned recordings, not WebRTC throughput. The [test setup](doc/benchmarks/capacity/README.md#matched-one-camera-test) gives each profile's conditions.

The [comparison notebook](notebooks/04-compare-models.ipynb) explains these results. Device reports give the details for the [EX5](doc/benchmarks/orin-nx-16gb-jp6.0/capacity.md) and the [EX3](doc/benchmarks/orin-nano-8gb-jp6.0/capacity.md); the [EX3/EX5 matrix](doc/benchmarks/capacity/README.md) lists both with the shared rules and each station's conditions.

**Trackers.** The [tracking lesson](notebooks/05-tracking.ipynb) compares NvDCF with its visual tracking on the GPU and on the EX5's PVA, plus NvSORT and IOU, on one YOLO26n pipeline. The [EX5 tracker report](doc/benchmarks/tracking/README.md) lists every arm and camera count.

## Prebuilt TensorRT engines

Three SHA-256-verified TensorRT FP16 engines are available from the [Hugging Face model repository](https://huggingface.co/Edgematrix-JP/AIPV1EMI0001/tree/ae3bd8c672013b3bb04a9af262130dcbaa41a109/orin-nx-16gb-jp6.0). These exact binaries were used in the EX5 camera-capacity tests.

An engine depends on the station software, not on the AIP version. These engines were built for **EdgeAI Station Update Pack 8**: Jetson Orin NX 16 GB, JetPack 6.0 / L4T R36.3.0, CUDA 12.2, TensorRT 8.6.2.3 and DeepStream 7.0. Every AIP release built for that environment uses the same files, so a download made for one AIP version also works with another. Rebuild the engines for a different GPU, JetPack or TensorRT version.

| Model | Download | SHA-256 |
|---|---|---|
| YOLOv7-tiny | [TensorRT engine](https://huggingface.co/Edgematrix-JP/AIPV1EMI0001/resolve/ae3bd8c672013b3bb04a9af262130dcbaa41a109/orin-nx-16gb-jp6.0/yolov7-fp16-1x8x8.engine) | `c9da0f95ec3f10cc2d5cd213dbfc364a932478a4e884b1d873cf69919842fa5c` |
| YOLOv10n | [TensorRT engine](https://huggingface.co/Edgematrix-JP/AIPV1EMI0001/resolve/ae3bd8c672013b3bb04a9af262130dcbaa41a109/orin-nx-16gb-jp6.0/yolov10-fp16-1x8x8.engine) | `8add86b6a31ec672381cf5b23d56f62c8cfcb0f30812d1591d039cc67300c85f` |
| YOLO26n | [TensorRT engine](https://huggingface.co/Edgematrix-JP/AIPV1EMI0001/resolve/ae3bd8c672013b3bb04a9af262130dcbaa41a109/orin-nx-16gb-jp6.0/yolo26-fp16-1x8x8.engine) | `0cb26f248c60759893471f9966d293b62faa812a7d98bd69183d0c99a7f96802` |

The [user manual](doc/USER_MANUAL.md#tensorrt-engine-files) covers engine compatibility and release artifacts.

## Licenses

The [source code](LICENSE) is Apache-2.0, with NVIDIA components retaining their MIT notices. The model weights have separate terms: [GPL-3.0](licenses/GPL-3.0.txt) for YOLOv7-tiny; [AGPL-3.0](licenses/AGPL-3.0.txt) for YOLOv10n and YOLO26n. A package that carries several engines is subject to the terms of each of them. The application-code license does not replace the selected model's terms. Review the upstream model licenses and any applicable license agreements for your deployment. See [project and model credits](doc/README.md#credits).
