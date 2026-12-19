"""Paired raster detector/tracker benchmark with isolated detector and tracking timing."""
import json,platform,time,os
from pathlib import Path
import cv2
import numpy as np
import scipy
from .core import Tracker,Counter,Observation
from .detectors import ColorDetector
from .metrics import detection_metrics,tracking_metrics
from .synthetic import sequence,SCENARIOS,WIDTH

def timing(samples):
    return {"median_ms":float(np.median(samples)*1000),"p95_ms":float(np.percentile(samples,95)*1000),
            "fps":len(samples)/sum(samples)}

def run():
    cv2.setNumThreads(1)
    rows=[]
    for scenario in SCENARIOS:
        for resolution in (160,320,640):
            detector=ColorDetector(resolution)
            frames=list(sequence(scenario)); gt=[x[1] for x in frames]; pred=[]; timings=[]
            for f,_,_ in frames[:5]: detector.detect(f)
            for f,_,_ in frames:
                start=time.perf_counter(); pred.append(detector.detect(f)); timings.append(time.perf_counter()-start)
            detection=detection_metrics(gt,pred)
            true_counter=Counter(WIDTH/2)
            for g in gt: true_counter.step([Observation(x.box,x.label,x.object_id) for x in g])
            expected=true_counter.totals()
            for two_stage in (False,True):
                tracker=Tracker(two_stage=two_stage); counter=Counter(WIDTH/2)
                observations=[]; tracker_times=[]
                for i,p in enumerate(pred):
                    start=time.perf_counter(); obs=tracker.step(p,i); counter.step(obs); tracker_times.append(time.perf_counter()-start)
                    observations.append(obs)
                rows.append({"scenario":scenario,"input_width":resolution,"tracker":"two_stage" if two_stage else "high_only",
                             "detection":detection,"tracking":tracking_metrics(gt,observations),
                             "count_expected":expected,"count_observed":counter.totals(),
                             "count_absolute_error":sum(abs(expected[k]-counter.totals()[k]) for k in expected),
                             "detector_timing":timing(timings),"tracker_and_count_timing":timing(tracker_times)})
    return {"benchmark":"synthetic color detector (not YOLO); one CPU OpenCV thread","python":platform.python_version(),
            "platform":platform.platform(),"processor":platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER","") or "not reported by platform","numpy":np.__version__,"opencv":cv2.__version__,
            "scipy":scipy.__version__,"rows":rows}

def main():
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=Path("results/synthetic.json")); a=p.parse_args()
    data=run(); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(data,indent=2)+"\n")
    print(f"Wrote {len(data['rows'])} configurations to {a.output}")

if __name__=="__main__": main()
