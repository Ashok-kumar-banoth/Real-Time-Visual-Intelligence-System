# Optional real-model experiments — not yet verified end-to-end
Use Python 3.11. Keep all models and images outside version control. Download only from trusted model sources, verify license/attribution and retain SHA-256. No training or original custom plate model access is claimed.

1. Obtain standard 80-class COCO YOLOv3 config and matching pretrained weights from the official Darknet project or a verified release mirror. The historical custom single-class cfg will be rejected by the adapter. Original Darknet repo: https://github.com/pjreddie/darknet. The original weights URL may be unavailable; do not substitute untrusted downloads.
2. Use an official Ultralytics YOLOv8n checkpoint and export a standard non-NMS, non-dynamic ONNX model with a fixed image size (one export per size). Export in an isolated environment; review weight/software license terms (Ultralytics AGPL/enterprise licensing) before redistribution. Do not commit weights. ONNX docs: https://docs.ultralytics.com/integrations/onnx/.
3. Obtain official COCO 2017 validation annotations: https://cocodataset.org/#download. Use only the authorized CC BY 2.0 subset generated below. The script excludes annotated people and vehicle crowd annotations, but people or plates can still be present; images remain local. COCO annotation labels may omit real objects. Original photo source URLs and licenses remain in the private manifest for attribution.

Example export commands (optional, separate environment; compatibility not yet exercised here):
```powershell
py -3.11 -m venv .venv-export
.\.venv-export\Scripts\python.exe -m pip install ultralytics onnx
.\.venv-export\Scripts\yolo.exe export model=yolov8n.pt format=onnx imgsz=416 dynamic=False simplify=False opset=12 nms=False device=cpu
```
Move resulting model into models/yolov8n_416.onnx. Repeat at 320/640 only if resources permit. Record package versions in the experiment log. For ORT install onnxruntime in the inference environment separately and record version.

```powershell
.\.venv\Scripts\python.exe -m trafficcv.prepare_coco --annotations C:\path\to\instances_val2017.json --output-dir local_data\coco --download
.\.venv\Scripts\python.exe -m trafficcv.coco_benchmark --manifest local_data\coco\manifest.json --cfg models\yolov3.cfg --weights models\yolov3.weights --model 416=models/yolov8n_416.onnx --authorized --output results\local_models.json
```
Add --backend both to evaluate identical ONNX against ORT, after installing ORT. Each paired experiment warms up five frames or fewer, covers all images once; timing excludes decode, model load and metric calculation. Repeat to assess variability. Verify model shapes/outputs and inspect only safe, authorized examples locally. Source images and private manifest must never be committed; reports contain only aggregate measures and hashes.

Authorized video (only blank schematic output):
```powershell
.\.venv\Scripts\python.exe -m trafficcv.video --video C:\path\to\authorized.mp4 --authorized --detector yolov8 --size 416 --model models\yolov8n_416.onnx --output demo\traffic_real.avi --summary demo\summary_real.json
```
