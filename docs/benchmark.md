# Audit and benchmark evidence

## Baseline audit (19 Dec 2026)
- Visual Intelligence main: 5b51344e2ec1b4e14b400c82cb1ce5f3f36e416c. HSV webcam color and MediaPipe face detection; README minimal; tracked output video and image of unknown provenance. No model weights, tests, notebooks or labels in the tree.
- YOLO licence plate master: f6098ac3a40ca6d7816d995b697003f0462f3014. Original 608 cfg with three one-class heads (18 filters), legacy script actually sets 416 input; class list only Licence Plate. Weights ignored, externally linked; seven still photos, no labelled test set. Legacy code resizes directly, uses deprecated NMS/unconnected-layer index conventions, global frame and fixed 30 FPS writer. VOC XML-to-YOLO converter but no actual training evidence. Attribution preserved.
- Licence Plate and Face Analysis main: 70de2064ab7ef2e943dc253d8eb3052bc4f6eb60. DeepFace analyze active; matching/search examples commented. README describes missing YOLO script. Old requirements omit DeepFace. JPEGs, face-matching ZIP, VGG-Face-associated pickle exist; their biometric/consent provenance is unknown, so inventory only, no image visualization, pickle loading or archive execution. No notebooks in these three tracked trees.

## Synthetic experiment
Four deterministic 100-frame 640x360 clips at nominal 20 FPS. Seed 42; clear, low-light interval (reduced value with deterministic noise), partial/full occlusion, crowding. Raster detector uses actual HSV segmentation, not ground truth injection; score is median brightness proxy, not calibrated probability. GT boxes/IDs from scene generator (full extent even when occluded). Detector width 160/320/640, high-only vs two-stage association = 24 configurations, 1200 detector frame evaluations reused across paired tracker modes, 2400 tracker frames. Five untimed detector warmup frames per scenario/width. Data has no real-world statistical validity. Thresholds and failure modes are hand-designed; not a held-out real dataset.

Detection precision/recall at 0.5 confidence with class-gated IoU>=0.5 one-to-one assignment. AP uses confidence-ranked greedy matching within image/class and 101-point precision envelope. mAP50 and mAP50:95 macro-average classes present in GT; not official COCO AP (no area ranges, crowd handling or max-dets). Low-light AP can remain high while operating-point recall drops, because AP ranks weak matches. Tracking MOTA = 1 - (FN+FP+IDSW)/GT observations; ID switches compare last matched identity even across gaps. Matched-IDF1 proxy first matches per frame then maximizes accumulated matched observations over global ID correspondence; not official IDF1/TrackEval. Count absolute error is sum of directional absolute errors. Latency covers preprocessing, inference/segmentation and postprocess; tracking time includes association/counting but not video IO. FPS = frames / summed wall time. Do not conflate synthetic throughput with YOLO inference FPS.

## Measured Linux CPU, width 320 (see results/linux_synthetic.json)
| Scenario | High-only ID switches | Two-stage ID switches | High-only count error | Two-stage count error |
|---|---:|---:|---:|---:|
| Clear | 0 | 0 | 0 | 0 |
| Low light | 3 | 0 | 2 | 0 |
| Occlusion | 1 | 1 | 1 | 1 |
| Crowded | 5 | 5 | 1 | 1 |

Low-light baseline counts left=0, right=1, expected left=1, right=2. Two-stage gets both directions correct. Occlusion and crowded scenes expose limitations of geometry-only tracking. Two-stage does not solve complete missed detection or merged segmentation. All 24 deterministic metric rows reproduced in a second independent local run, excluding timing. 27 tests pass with Python 3.12.16, OpenCV 4.11.0, SciPy 1.17.0 and NumPy 2.3.5. Windows Python 3.11.9 also passed 27 tests and reproduced all 24 quality rows (timings excluded). The low-light 100-frame demo recorded 104.92 FPS, left=1, right=2, mean ROI occupancy 1.95 and peak occupancy 3. The video contains no source pixels.

## Real-model comparison (Windows CPU, 19 Dec 2026)

50 COCO val2017 images (40 vehicle-positive, 10 vehicle-negative), sampled deterministically at seed 42 after CC BY 2.0 / CC BY-SA 2.0 licence filtering, exclusion of annotated people and vehicle crowd/ignore regions. 163 labelled instances: 119 cars, 24 trucks, 14 motorcycles, 6 buses. Ground truth is COCO annotations, including potentially missing objects. Source images, license URLs and private manifest remain local. Official annotation ZIP SHA-256: 113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268. Manifest SHA-256: 09210c85dc6b510e01d925fc5a238c4ca6f55bfb18d17b3ba6e16be08d056b4c.

Standard pretrained COCO YOLOv3 and YOLOv8n; no custom training. CPU (OpenCV one thread; ORT one intra/inter-op thread), Python 3.11.9, OpenCV 4.11.0, NumPy 2.3.5. Model files matched across runtimes by SHA-256. Each configuration uses the same 50 decoded images, five untimed warmup images, timing includes letterboxing, forward pass and postprocessing. Not video FPS. Operating precision/recall at IoU >= .5 and confidence >= .5; AP uses the detector output floor .05 and class-macro averaging, not the official COCO evaluator.

| Detector/runtime | Input | Precision | Recall | mAP50 | mAP50:95 | Median ms | P95 ms | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| yolov3-opencv | 416 | 0.7708 | 0.4540 | 0.5166 | 0.2891 | 2099.09 | 2551.51 | 0.484 |
| yolov8-opencv | 416 | 0.8462 | 0.2025 | 0.3546 | 0.2240 | 246.60 | 340.16 | 4.445 |
| yolov8-ort | 416 | 0.8462 | 0.2025 | 0.3546 | 0.2240 | 137.91 | 234.88 | 6.295 |
| yolov3-opencv | 640 | 0.7815 | 0.5706 | 0.5966 | 0.3578 | 4562.82 | 5540.86 | 0.217 |
| yolov8-opencv | 640 | 0.8462 | 0.2699 | 0.4126 | 0.2881 | 551.30 | 780.19 | 1.843 |
| yolov8-ort | 640 | 0.8462 | 0.2699 | 0.4126 | 0.2881 | 284.25 | 546.22 | 2.983 |


- Identical aggregate quality metrics and per-class AP across OpenCV and ORT for both ONNX exports. Throughput gains 1.42x at 416 and 1.62x at 640; median latency reductions 1.79x and 1.94x as ratios. These are paired sequential runs, not repeated randomized timing trials.
- Against YOLOv3 OpenCV at the same 416 resolution, YOLOv8n ORT throughput was 12.99x higher but mAP50 lower (.355 vs .517). Do not attribute all gain to runtime or claim an accuracy-preserving model replacement.
- Increasing input to 640 improves mAP50 for both models, at a throughput cost; motorcycle AP decreased for both. YOLOv3 640 leads on aggregate AP and recall. YOLOv8n ORT 416 gives the highest throughput (6.29 FPS), which remains below typical 30-FPS capture.
- YOLOv8n 640 confidence .15/.25/.50 yields precision .558/.692/.846 and recall .442/.387/.270 respectively. Confidence thresholds are descriptive, not selected on an independent validation set. Class imbalance and six bus instances make per-class AP unstable.
- Initial separate 416 run gave identical quality metrics; speed varied with CPU load. Full raw reports: results/windows_models_416.json and results/windows_models_comparison.json. Actual detector runs on Windows only, not a cross-platform real-model replication. No model training, real annotated video tracking metrics, selective face/plate anonymization rates or production-scale performance claims. Schematic rendering eliminates source pixels, not all location/movement privacy risks.
