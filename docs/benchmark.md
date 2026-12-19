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

Low-light baseline counts left=0, right=1, expected left=1, right=2. Two-stage gets both directions correct. Occlusion and crowded scenes expose limitations of geometry-only tracking. Two-stage does not solve complete missed detection or merged segmentation. All 24 deterministic metric rows reproduced in a second independent local run, excluding timing. 27 tests pass with Python 3.12.16, OpenCV 4.11.0, SciPy 1.17.0 and NumPy 2.3.5. Real-model accuracy and inference timings are NOT measured yet.

## Real-model comparison (pending)
See model_setup.md. Use exactly the same licensed validation images and annotations per model, fixed square sizes and common class mapping; optionally compare the same ONNX bytes via ORT. Record model checksums, manifest checksum, libraries, machine and timing. No tuning on this exploratory subset; larger separate held-out evaluation required before claiming generalization. No real tracking metrics until a separately annotated authorized video set exists. Do not report any actual traffic detection accuracy from the synthetic experiment.
