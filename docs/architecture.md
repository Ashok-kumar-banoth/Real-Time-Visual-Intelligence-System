# Architecture and invariants

```mermaid
flowchart LR
  A[Authorized local video or synthetic generator] --> B[Frame decode]
  B --> C[Detector: YOLOv3 / YOLOv8 / synthetic color]
  C --> D[Class-aware NMS]
  D --> E[Constant-velocity IoU association]
  E --> F[Low-confidence association for unmatched tracks]
  F --> G[Video-local track IDs and bounded centroid histories]
  G --> H[Line crossing and central ROI occupancy]
  H --> I[Aggregate JSON]
  G --> J[Blank schematic renderer]
  H --> J
  J --> K[Schematic AVI: no source pixels]
```

Frame coordinates are half-open xyxy. Input preprocessing letterboxes to a square, retaining exact horizontal and vertical resize ratios and padding. Standard COCO vehicle classes are car, motorcycle, bus and truck. Legacy plate-only YOLOv3 has incompatible class semantics. Detector outputs are normalized to Detection(box, score, label); same-class NMS uses descending scores. The OpenCV Darknet Region layer emits objectness-weighted class scores, so do not multiply twice. YOLOv8 standard ONNX outputs are [1,84,N], four box coordinates followed by 80 class scores, without an extra objectness field.

Tracker is a deliberately transparent alternative inspired by two-stage association, not ByteTrack itself. It predicts each corner using last observed box and per-frame velocity; Hungarian assignment maximizes valid gated matches then IoU. First pass high confidence (>=0.5); second pass weak detections (>=0.15) update only existing unmatched tracks. New IDs arise only from unmatched high-confidence detections. A track survives five intervening missed frames; no box is emitted on absent frames. This avoids fabricating observations but may miss brief ROI occupancy. Timebase is source frame index; video summary records nominal FPS and frame count, not true variable-rate presentation timestamps. This tracker cannot reliably recover long occlusions, distinguish identical overlapping targets or compensate for camera movement.

Line counter uses a three-pixel deadband around the central vertical line. A track counts once per direction; revisits in the same direction are not counted, and ID fragmentation can cause count mistakes. ROI uses a central half-width rectangle; counts centroid occupancy and reports mean/peak across observed frames. Recent centroids are bounded to 30 observations and discarded six frames after last observation. Paths and IDs are not exported.

Real-video output only receives geometry, canvas size and aggregate counts. It is not a selectively blurred copy: appearance, faces, plates and background pixels cannot leak through missed detections. The synthetic-only opaque-mask helper is a separate demonstration of region masking, with clipping and non-mutating behavior. No face or plate recognition is present. Input is processed in memory and never copied by the video CLI.
