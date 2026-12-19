# Vehicle Detection, Tracking and Privacy-Preserving Analytics

CPU-first engineering case study extending the original OpenCV/MediaPipe experiments. Synthetic tracker quality metrics reproduced across Linux and Windows; pretrained COCO detectors benchmarked on a licensed 50-image subset on Windows CPU.

## Quick start (PowerShell, Python 3.11)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m trafficcv.benchmark --output results/local_windows.json
.\.venv\Scripts\python.exe -m trafficcv.verify results/linux_synthetic.json results/local_windows.json
.\.venv\Scripts\python.exe -m trafficcv.video --scenario low_light --output demo/traffic.avi --summary demo/summary.json
```
Open the AVI in a local player. See [architecture](docs/architecture.md), [audit and benchmarking](docs/benchmark.md), [model setup](docs/model_setup.md) and [interview preparation](docs/interview.md).

## Measured results

| Configuration | mAP50 | Median latency | FPS |
|---|---:|---:|---:|
| YOLOv3 / OpenCV / 416 | .517 | 2099 ms | 0.48 |
| YOLOv8n / OpenCV / 416 | .355 | 247 ms | 4.45 |
| YOLOv8n / ONNX Runtime / 416 | .355 | 138 ms | 6.29 |
| YOLOv3 / OpenCV / 640 | .597 | 4563 ms | 0.22 |
| YOLOv8n / OpenCV / 640 | .413 | 551 ms | 1.84 |
| YOLOv8n / ONNX Runtime / 640 | .413 | 284 ms | 2.98 |

ONNX Runtime improved throughput by 1.42x/1.62x at 416/640 with identical aggregate detection metrics between backends. YOLOv3 achieved higher AP on this sample, at a substantial speed cost. The 50-image exploratory subset is not the full COCO benchmark; custom AP evaluation, no real-world tracking qualification. See [full report](results/windows_models_comparison.json) and [methodology](docs/benchmark.md).

Synthetic tracking: 24 configurations reproduced on Windows; in the low-light 320-width clip, two-stage association reduced ID switches from three to zero and recovered all three crossings (high-only recovered one). Both incurred errors under occlusion/crowding. This is not measured YOLO tracking accuracy. The 100-frame schematic demo processed at 104.92 FPS on Windows with the synthetic raster detector, not a neural detector.

## Privacy
Only synthetic, consented or appropriately licensed inputs. Real clip processing requires explicit --authorized; output is a schematic drawn from vehicle boxes and aggregate counts, never original pixels. No OCR, face recognition, demographic classification, biometric templates or exported track IDs. In-memory local track IDs and bounded trajectories are not identity recognition. Geometry can still reveal traffic movement; do not distribute sensitive-location recordings. Synthetic opaque region masking is separately unit-tested; no claim of reliable selective face/plate detection.

## Original work and attribution
Original color.py, face.py and util.py are legacy experiments; they are not used by this pipeline. Their outdated requirements, personal default paths and unverified media must not be used for this case study.
The related [YOLOv3 licence-plate repository](https://github.com/Ashok-kumar-banoth/yolo-license-plate-detection) credits [alitourani/yolo-license-plate-detection](https://github.com/alitourani/yolo-license-plate-detection) and BigVision/OpenCV. The original single-class weights are not committed. The vehicle comparison uses separate standard pretrained COCO models, not the single-class plate model. The [DeepFace experiments](https://github.com/Ashok-kumar-banoth/Real-Time-License-Plate-and-Face-Analysis) are not required for this pipeline and must not be used to identify people.
