# Documentation

| Document | Purpose |
|---|---|
| [`USER_MANUAL.md`](USER_MANUAL.md) | Install the package, deploy the Node-RED dashboard, and the callback metadata contract |
| [`../notebooks/`](../notebooks/) | The tutorial: an introductory guide, one build notebook per YOLO flavor, the model comparison and the tracking lesson |
| [Model measurements](benchmarks/orin-nx-16gb-jp6.0/comparison.md) | COCO detection accuracy and raw-model latency on the Orin NX 16 GB |
| [EX3/EX5 camera capacity](benchmarks/capacity/README.md) | No-output camera limits and matched one-camera WebRTC / Smart Video measurements for all three YOLO flavors |
| [EX5 tracker comparison](benchmarks/tracking/README.md) | NvDCF on the GPU and on the PVA, NvSORT and IOU: GPU load, power, PVA limit and line-crossing counts |
| [`../src/nvdsinfer_customparser/README`](../src/nvdsinfer_customparser/README) | The DeepStream parser shared by the flavors |
| [`../logic/README.md`](../logic/README.md) | The Node-RED project |
| [`../dashboard/README.md`](../dashboard/README.md) | The dashboard application |

Integration references for the model formats:

- [Triton model configuration](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md#auto-generated-model-configuration)
- [YOLOv7 Triton deployment notes](https://github.com/WongKinYiu/yolov7/tree/8eee99fcc5906633a1e0ecdf0fc47adf4ae7a751/deploy/triton-inference-server)
- [Ultralytics ONNX export](https://docs.ultralytics.com/modes/export/)

## Credits

Models: [YOLOv7](https://github.com/WongKinYiu/yolov7) by Chien-Yao Wang, Alexey Bochkovskiy and Hong-Yuan Mark Liao; [YOLOv10](https://github.com/THU-MIG/yolov10) by Ao Wang et al.; [YOLO26](https://docs.ultralytics.com/models/yolo26/) by Ultralytics.

The original AIP was developed at EdgeMatrix by [@antowan](https://github.com/antowan), [@aohta-emi](https://github.com/aohta-emi) and [@yosukehara](https://github.com/yosukehara).
