"""Paired detector benchmark on explicitly authorized, annotated vehicle images.
Manifest: {"images":[{"file":"relative.jpg","sha256":"...", "source":"...",
"license":"...", "boxes":[{"box":[x1,y1,x2,y2],"label":"car"}]}]}.
No image data, image paths, per-image predictions or identifiers enter the report.
"""
import argparse,hashlib,json,platform,time
from pathlib import Path
import cv2
import numpy as np
from .core import Truth
from .detectors import COCO,YOLOv3,YOLOv8
from .metrics import detection_metrics
from .benchmark import timing

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()

def load_manifest(path):
    path=Path(path); base=path.parent.resolve()
    data=json.loads(path.read_text())
    rows=data["images"]
    if not rows: raise ValueError("empty manifest")
    paths=set()
    for row in rows:
        file=(base/row["file"]).resolve()
        if not file.is_relative_to(base) or file in paths: raise ValueError("invalid/duplicate image path")
        paths.add(file)
        if not row["source"].strip() or not row["license"].strip() or sha(file)!=row["sha256"]:
            raise ValueError("missing provenance or checksum mismatch")
        image=cv2.imread(str(file))
        if image is None: raise ValueError("unreadable image")
        h,w=image.shape[:2]; gt=[]
        for k,ann in enumerate(row["boxes"]):
            b=tuple(map(float,ann["box"]))
            if len(b)!=4 or not (0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h) or ann["label"] not in COCO.values():
                raise ValueError("invalid annotation")
            gt.append(Truth(b,ann["label"],k))
        yield image,gt

def run(manifest,cfg,weights,models,backend):
    cv2.setNumThreads(1)
    data=list(load_manifest(manifest)); truth=[gt for _,gt in data]
    result=[]
    # models is a list of fixed-size exports, keyed by input dimension.
    for size,model in models:
        for name,engine,artifact in [
            ("yolov3-opencv",YOLOv3(cfg,weights,size),{"cfg_sha256":sha(cfg),"weights_sha256":sha(weights)}),
            ("yolov8-opencv",YOLOv8(model,size,"opencv"),{"onnx_sha256":sha(model)})]+(
            [("yolov8-ort",YOLOv8(model,size,"ort"),{"onnx_sha256":sha(model)})] if backend=="both" else []):
            for image,_ in data[:min(5,len(data))]: engine.detect(image)
            preds=[]; times=[]
            for image,_ in data:
                start=time.perf_counter(); preds.append(engine.detect(image)); times.append(time.perf_counter()-start)
            result.append({"detector":name,"size":size,"artifacts":artifact,"timing":timing(times),
                           "metrics":detection_metrics(truth,preds),
                           "operating_points": {
                               str(threshold): {
                                   k: v for k, v in detection_metrics(truth, preds, operating=threshold).items()
                                   if k in ("precision", "recall", "tp", "fp", "fn")
                               }
                               for threshold in (0.15, 0.25, 0.5)
                           }})
    return {"manifest_sha256":sha(manifest),"images":len(data),"python":platform.python_version(),
            "platform":platform.platform(),"opencv":cv2.__version__,"numpy":np.__version__,"rows":result,
            "note":"custom 101-point class-macro AP, not official COCO evaluator; assumes exhaustive vehicle labels"}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--manifest",required=True); p.add_argument("--cfg",required=True)
    p.add_argument("--weights",required=True); p.add_argument("--model",action="append",required=True,help="SIZE=path/to/yolov8n.onnx")
    p.add_argument("--backend",choices=["opencv","both"],default="opencv"); p.add_argument("--authorized",action="store_true")
    p.add_argument("--output",type=Path,required=True); a=p.parse_args()
    if not a.authorized: p.error("explicit authorization and provenance are required")
    models=[]
    for s in a.model:
        size,path=s.split("=",1); size=int(size)
        if size<=0 or size%32: p.error("size must be a positive multiple of 32")
        models.append((size,path))
    report=run(a.manifest,a.cfg,a.weights,models,a.backend)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(f"Wrote {len(report['rows'])} paired experiments to {a.output}")

if __name__=="__main__":main()
