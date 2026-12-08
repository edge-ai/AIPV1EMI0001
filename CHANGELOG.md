# Changelog

## v7.2.0 - 2026-12-08

- feat: Ship the YOLO26n, YOLOv10n and YOLOv7-tiny engines in one package and choose the detector per pipeline with the new `model_flavor` AI Processor option (`yolo26` by default). `callback.initialize()` points the pipeline's private copy of the AI Processor at the chosen flavor's DeepStream and Triton configuration before the pipeline starts, so a change applies after the pipeline is stopped and started again and each pipeline loads only its own engine. MS3 rejects an unknown value when the option is changed on an existing pipeline and falls back to `yolo26` for one in a creation or import payload; an unpackaged flavor or a missing engine disables the callback and reports the error, but the video pipeline still runs the default detector, so check the callback status before trusting a flavor change
- feat: The manifest name is now "YOLO detector", and its licence covers every packaged model: Apache-2.0 for the code, plus AGPL-3.0 and GPL-3.0 for the weights
- chore: `bin/build.sh` adds the engine of the requested flavor and keeps the others; `bin/build.sh all` builds every engine. `tools/flavors.py use <id>` now sets only the default flavor, and the release workflow downloads, verifies and packages the engine of every flavor
- docs: Explain the flavor option, its failure behavior and the single-flavor tutorials in the README, product overview, user manual and build notebooks
- docs: Identify the prebuilt engines by the station environment they were built for (EdgeAI Station Update Pack 8: JetPack 6.0 / L4T R36.3.0, CUDA 12.2, TensorRT 8.6.2.3, DeepStream 7.0) instead of an AIP version, and state that an engine does not change with the AIP release
- feat: Add a pipeline-local NvDCF backend selector and packaged PVA candidate config; keep CUDA as the default and fail closed to the CUDA baseline until runtime capability and hardware qualification are established. The selection and native PVA probe live in the reusable standard-library module `aip_utils/tracker_backend.py`, which `callback.py` imports
- docs: Add the tracking lesson (`notebooks/05-tracking.ipynb`): DeepStream's IOU, NvSORT, NvDeepSORT and NvDCF trackers, this AIP's NvDCF settings against NVIDIA's presets, the GPU and PVA backends, and the EX3/EX5 differences
- benchmark: Compare NvDCF on the GPU and on the PVA, NvSORT and IOU on one EX5 YOLO26n pipeline, with `tools/tracking.py` to repeat the measurements; publish the evidence and report under `doc/benchmarks/tracking/`
- refactor: Extract pipeline-local detector selection into the reusable standard-library module `aip_utils/model_flavor.py`, shipped through `.include` and imported by `callback.py`. Read the model directory from the manifest so renamed AIP copies work, and keep the helper's configuration layout aligned with `tools/flavors.py`

## v7.1.1 - 2026-12-07

- fix: Make the build notebooks request the isolated AIP tutorial kernel by default, and clarify how to switch an already open notebook out of the incompatible system Python runtime
- docs: Clarify camera input, detector input and WebRTC output resolutions in the comparison notebook, README and user manual; the measured results are unchanged

## v7.1.0 - 2026-12-07

- fix: Use an isolated notebook kernel with compatible NumPy/OpenCV versions for the JetPack 6.0 NVIDIA ONNX Runtime build; keep Python and Bash cells on the same interpreter and check optional measurement dependencies before downloading data
- docs: Move repeated notebook setup, validation, callback parsing and station guards into shared helpers while keeping model export, inspection, compilation and packaging visible
- benchmark: Compare all three models on EX3 and EX5 using one shared 720p30 feed. Publish 33 paired results with matching OSD, WebRTC and Smart Video settings, including bitrate and output-size changes. Report processing, publisher delivery and saved-clip quality separately.
- benchmark: Publish no-output camera counts and one-camera output checks for all three YOLO flavors on EX3 and EX5. Report processed FPS separately from WebRTC delivery and Smart Video clip quality.
- chore: Stop tracking the selected flavor's inference config and `config.pbtxt` copies; `tools/flavors.py use` and `bin/build.sh` generate them from `flavors/<id>/`, and the release workflow regenerates them and checks that the committed manifest, store metadata and weights license match
- docs: Show the reference measurements in the comparison notebook as text, so GitHub displays them without running code: EX5 accuracy and inference time, EX3/EX5 no-output camera counts, one-camera visualization and recording results, output settings and what was not tested
- docs: Add 80-class mAP, inference time and EX3/EX5 no-output camera counts to the README results table, with links to the EX3/EX5 output-qualification matrix
- docs: Explain that the three flavors are build recipes for one AI Processor and that the top-level `configs/` and `models/` hold the selected flavor
- docs: Replace the Mermaid diagrams, which GitHub doesn't render in notebooks, with an SVG pipeline diagram and a one-line build flow
- test: Generate the published camera, headroom and output-screening tables from `capacity.jsonl` and check that the README and the comparison notebook quote them
- docs: State one camera-count rule and one set of one-camera output checks in the EX3 and EX5 reports, the EX3/EX5 matrix, the README and the comparison notebook. Both reports now follow the same section order and publish their output checks in one table format; the matrix lists each station's test conditions. EX5 YOLOv10n at 720p is now marked 6†, like EX3 YOLO26n, because seven cameras passed 1 of 2 attempts
- docs: Omit measurement dates, runtime identifiers and raw operational logs from public documentation and benchmark evidence; preserve measured values, relative timing and failed outcomes
- docs: State source-clip and build-provenance limitations for exact reproduction of the matched output workload
- fix: Reject missing or inconsistent accuracy dataset identities before publishing comparison reports or charts; label matching subsets and provide a results-directory-aware regeneration command
- test: Cover mixed dataset counts, image IDs and fingerprints, invalid identities, matching subsets and preservation of existing output files on validation failure
- test: Recompute every published camera count and one-camera output row from the evidence files using the shared rule, and check that each document quotes the same rule, output checks and † notes
- fix: Build the custom parser without linking `libnvinfer` or `libnvparsers`. The parser calls no TensorRT function, and TensorRT 10 (JetPack 6.1 and later) removed `libnvparsers`; a test now builds it with the Makefile and checks that no TensorRT library is linked
- ci: Remove the release trigger's `paths-ignore`, which GitHub does not apply to tag pushes
- test: Skip the comparison-chart test when matplotlib is not installed, like the other dependency-gated tests
- docs: Retitle the introductory notebook "Getting Started with Edge AI Processor Development" and add its audience, learning objectives and prerequisites; credit Antoine SAUVAGE in every notebook byline and in the notebook metadata
- docs: State that the comparison notebook's reference tables and chart are published content readable without running code, separate from the optional remeasurement section
- docs: Fix the engine table in the user manual, which GitHub did not render

## v7.0.0 - 2026-11-17

- feat!: Support three interchangeable detector flavors, YOLOv7-tiny, YOLOv10n and YOLO26n, each in its own `flavors/<id>/` folder; `python3 tools/flavors.py use <id>` selects the one the package carries (`manifest.json`, `store.json`, the inference config, `config.pbtxt` and `LICENSE.weights` follow). The default is YOLO26n
- feat!: Replace the custom Hugging Face weights with the publishers' official COCO weights, fetched from pinned URLs and verified by SHA-256 in `tools/export_model.py`. The classes are unchanged: COCO `car`, `person` and `truck`
- fix: The earlier 12.64% COCO mAP 50:95 came from custom three-class weights scored against COCO labels, not from the evaluation, which reproduces the published figures for YOLO26n (Ultralytics, end-to-end head) and YOLOv10n (YOLOv10 paper) to within 0.2 points. The official weights score about 37 to 40 on the full COCO validation set (80 classes) and about 39 to 41 on the three AI Processor classes
- feat: Add `NvDsInferParseYoloEndToEnd` for the NMS-free YOLOv10 and YOLO26 output and extend the shared parser to map COCO class ids to the AI Processor classes; test both parsers with a stubbed DeepStream header
- feat: Build the parser and the TensorRT engine of any flavor with `bin/build.sh <flavor>`
- feat: Add `tools/measure.py` to measure latency and COCO accuracy of a flavor on a station and publish the results, and `tools/compare_models.py` to compare the measured flavors
- feat: Make `tools/benchmark.py` and `tools/accuracy.py` flavor-aware; report mAP 50:95, the metric Ultralytics uses, with per-class values for the three classes
- docs!: Replace `localdev.ipynb`, `presentation.ipynb` and `accuracy.ipynb` with `notebooks/`: a presentation, one build notebook per flavor, and a model comparison. Each notebook credits its author
- docs: Rewrite the README as a short introduction; move the build, measurement and accuracy steps into the notebooks
- docs: Replace the YOLOv7 reference benchmark with one latency and one accuracy result per flavor in `doc/benchmarks/orin-nx-16gb-jp6.0/`, with a comparison table and chart
- docs: Remeasure latency with the video pipeline stopped and rebuilt engines; record idle GPU baselines and alternating-engine checks, preserve the previous contention timings, and keep the earlier accuracy evaluation separate
- docs: Publish SHA-256-verified TensorRT FP16 engines for all three model flavors from the Orin NX capacity tests; pin each immutable Hugging Face URL and checksum for release packaging
- docs: Replace the single-model hero illustration with a multi-model AIP image
- docs: Remove the conference-specific wording from the notebooks
- ci: Download and verify the active flavor's prebuilt engine from `engine_asset` when packaging a release; the release stops until that engine is published
- test: Cover flavors, the build script, the parser and the notebooks, and check that the README and the notebooks quote the published measurements

## v6.1.0 - 2026-11-10

- docs: Rewrite `localdev.ipynb` as a command-first build guide based on `eais-tools`, with a build sequence diagram; keep architecture explanations in the presentation
- fix: Distinguish missing callback frames from zero detections and aggregate only reported analytics values
- feat: Forward DeepStream's cumulative line-crossing count (`objLCCumCnt`) and show it on the dashboard next to the instant count
- feat: Detect stream and merged callback delivery automatically; in stream mode keep each input's latest frame and mark samples older than 2 s unavailable
- feat: Add a dashboard video source selector that controls the pipeline's shared tiler and follows changes made in the station web UI
- style: Restyle the dashboard with the EdgeAI visual identity and bundle the Inter font so it renders on offline stations
- ci: Check pull requests and pin the Hugging Face model revision used by notebooks and releases
- docs: Add `presentation.ipynb`, a code-free talk companion on engineering Edge AI applications, with the reference benchmark table and chart
- feat: Add standalone `bin/install-nodered-project.sh` to install the Node-RED flow and dashboard for a pipeline, outside the build notebook
- feat: Add `tools/benchmark.py all` to prepare, build and measure the benchmark with one optional notebook command
- docs: Use native EAIS Tools build/export in the notebook; keep additional package safeguards in release CI only
- feat: Move the package checks and the benchmark harness to `tools/check_package.py` and `tools/benchmark.py`; publish the reference results under `doc/benchmarks/`
- ci: Validate the release package and archive with `tools/check_package.py`
- test: Add offline tests for the notebooks, tools and published benchmark results
- fix: Preserve model files and TensorRT timing caches that existed before a notebook run
- fix: Scan only this AI Processor without force-unregistering model-server registrations
- docs: Refresh the inference benchmark with pipelines stopped and report observed CPU/GPU node placement
- feat: Add a labelled detection accuracy tutorial and evaluator alongside the inference latency benchmark
- docs: Publish the full COCO validation reference, including per-class detection metrics and limitations
- ci: Install CPU evaluation dependencies so accuracy regression tests run in release validation
- feat: Compare ONNX Runtime CUDA and TensorRT FP32/FP16 using a shared timing harness
- fix: Validate configuration and distribution file hashes with EAIS Tools
- ci: Publish release archives and checksums to GitHub Releases
- feat: Automatically select dashboard HLS or WebRTC playback from pipeline settings, matching the station web UI without a transport selector; counts remain the latest received metadata
- fix: Exclude manual snapshots and unused browser command wiring from the dashboard
- chore: Pin the public `@edgematrix/node-red-contrib-eais` 0.7.10 and isolate the Node-RED test runtime from the distributable project
- fix: Select the callback pipeline directly to avoid the 0.7.6 editor's environment-reference issue
- docs: Describe the general-purpose EdgeAI Station integration without parking-dataset training claims
- fix: Rename the ONNX download to `yolov7tiny-640.onnx` across Hugging Face, the notebook and build script

## v6.0.0 - 2026-10-27

First public release.

- feat: YOLOv7-tiny car/person/truck detector for DeepStream 7.0 with embedded Triton inference and NvDCF tracking
- feat: Step-by-step Jupyter notebook to rebuild, package, register and test the AI Processor, with a prebuilt-engine option
- feat: Bundled Node-RED object-counting logic and an offline Vue 3 UIBuilder dashboard
- feat: Release workflow builds the ARM64 parser in a pinned public DeepStream SDK image and publishes the archive with its SHA-256 checksum
- docs: Code is licensed Apache-2.0 and model weights GPL-3.0; the runtime package includes both licence texts
