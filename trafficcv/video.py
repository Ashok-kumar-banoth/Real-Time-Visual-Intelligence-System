"""Offline CLI: synthetic demo or explicitly authorized real clip (schematic only)."""
import argparse,json,time
from pathlib import Path
import cv2
from .core import Counter,Tracker,RegionAnalytics
from .detectors import ColorDetector,YOLOv3,YOLOv8
from .privacy import diagram
from .synthetic import sequence,SCENARIOS,FPS

def detector_from_args(a):
    if a.detector=="synthetic": return ColorDetector(a.size)
    if a.detector=="yolov3":
        if not a.cfg or not a.weights: raise ValueError("YOLOv3 requires --cfg and --weights (standard COCO)")
        return YOLOv3(a.cfg,a.weights,a.size)
    if not a.model: raise ValueError("YOLOv8 requires --model (standard COCO ONNX)")
    return YOLOv8(a.model,a.size,a.backend)

def add_detector_args(p):
    p.add_argument("--detector",choices=["synthetic","yolov3","yolov8"],default="synthetic")
    p.add_argument("--size",type=int,default=320); p.add_argument("--cfg"); p.add_argument("--weights"); p.add_argument("--model")
    p.add_argument("--backend",choices=["opencv","ort"],default="opencv")

def main():
    p=argparse.ArgumentParser(); add_detector_args(p)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--scenario",choices=SCENARIOS); source.add_argument("--video",type=Path)
    p.add_argument("--authorized",action="store_true",help="confirm footage may be processed")
    p.add_argument("--output",type=Path,required=True,help="schematic MJPG .avi")
    p.add_argument("--summary",type=Path,required=True)
    a=p.parse_args()
    if a.size<=0: p.error("size must be positive")
    if a.output.suffix.lower()!=".avi" or a.summary.suffix.lower()!=".json": p.error("use .avi and .json")
    if a.video and (not a.authorized or a.detector=="synthetic"): p.error("real video requires authorization and a COCO detector")
    if a.video and a.video.resolve() in (a.output.resolve(),a.summary.resolve()): p.error("input and output must differ")
    cv2.setNumThreads(1); detector=detector_from_args(a); tracker=Tracker(); cap=None; writer=None; counter=None; roi=None
    n=0; start=time.perf_counter()
    try:
        if a.video:
            cap=cv2.VideoCapture(str(a.video))
            if not cap.isOpened(): raise ValueError("video could not be opened")
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not 0 < fps <= 240: raise ValueError("invalid source FPS")
            def frames():
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    yield frame
            stream=frames()
        else:
            fps=FPS; stream=(f for f,_,_ in sequence(a.scenario))
        for frame in stream:
            h,w=frame.shape[:2]
            if writer is None:
                counter=Counter(w/2); roi=RegionAnalytics((w*.25,0,w*.75,h)); a.output.parent.mkdir(parents=True,exist_ok=True)
                writer=cv2.VideoWriter(str(a.output),cv2.VideoWriter_fourcc(*"MJPG"),fps,(w,h))
                if not writer.isOpened(): raise ValueError("video writer could not be opened")
            obs=tracker.step(detector.detect(frame),n); counter.step(obs); roi.step(obs,n)
            writer.write(diagram(frame.shape,obs,counter.totals(),w/2)); n+=1
        if n==0: raise ValueError("no frames decoded")
    finally:
        if cap is not None: cap.release()
        if writer is not None: writer.release()
    a.summary.parent.mkdir(parents=True,exist_ok=True)
    a.summary.write_text(json.dumps({"frames":n,"source_nominal_fps":fps,"duration_seconds":n/fps,
                                    "processing_fps":n/(time.perf_counter()-start),"counts":counter.totals(),"central_roi":roi.summary(),
                                    "output_policy":"schematic only; no source pixels"},indent=2)+"\n")
    print(a.summary.read_text())

if __name__=="__main__": main()
