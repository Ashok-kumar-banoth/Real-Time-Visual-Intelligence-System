# Vehicle Detection, Tracking and Privacy-Preserving Analytics

CPU-first engineering case study extending the original OpenCV/MediaPipe experiments. **Work in progress:** the synthetic tracker benchmark is independently repeatable on Linux; real-model comparison and Windows/CI validation remain pending.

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

## Privacy
Only synthetic, consented or appropriately licensed inputs. Real clip processing requires explicit --authorized; output is a schematic drawn from vehicle boxes and aggregate counts, never original pixels. No OCR, face recognition, demographic classification, biometric templates or exported track IDs. In-memory local track IDs and bounded trajectories are not identity recognition. Geometry can still reveal traffic movement; do not distribute sensitive-location recordings. Synthetic opaque region masking is separately unit-tested; no claim of reliable selective face/plate detection.

## Original work and attribution
Original color.py, face.py and util.py are legacy experiments; they are not used by this pipeline. Their outdated requirements, personal default paths and unverified media must not be used for this case study.
The related [YOLOv3 licence-plate repository](https://github.com/Ashok-kumar-banoth/yolo-license-plate-detection) credits [alitourani/yolo-license-plate-detection](https://github.com/alitourani/yolo-license-plate-detection) and BigVision/OpenCV. The original single-class weights are not committed. The vehicle comparison uses separate standard pretrained COCO models, not the single-class plate model. The [DeepFace experiments](https://github.com/Ashok-kumar-banoth/Real-Time-License-Plate-and-Face-Analysis) are not required for this pipeline and must not be used to identify people.
