import json
import cv2
import numpy as np
import pytest
from trafficcv.detectors import letterbox,yolov8_predictions,ColorDetector
from trafficcv.privacy import diagram,redact
from trafficcv.synthetic import sequence
from trafficcv.core import Tracker,Counter,Observation
from trafficcv.metrics import tracking_metrics
from trafficcv.coco_benchmark import load_manifest,sha

def test_letterbox_roundtrip():
    frame=np.zeros((100,200,3),np.uint8)
    image,*scale=letterbox(frame,320)
    assert image.shape==(320,320,3)
    output=np.zeros((1,84,1),np.float32)
    output[0,:4,0]=[160,160,160,80]
    output[0,6,0]=.9
    detections=yolov8_predictions(output,frame.shape,320,scale)
    assert detections[0].box==pytest.approx((50,25,150,75))
    assert detections[0].label=="car"

def test_invalid_onnx_shape():
    with pytest.raises(ValueError): yolov8_predictions(np.zeros((1,85,1)),(10,10),32,(1,1,0,0))

def test_redaction_clip_and_no_mutation():
    src=np.full((10,10,3),255,np.uint8); output=redact(src,[(-2,-2,5,5)])
    assert not output[:5,:5].any() and output[5:,5:].min()==255 and src.min()==255

def test_schematic_uses_no_source_pixels():
    src=np.zeros((80,120,3),np.uint8)
    a=diagram(src.shape,[],{"left":0,"right":0},60)
    src[:]=255
    b=diagram(src.shape,[],{"left":0,"right":0},60)
    assert np.array_equal(a,b) and not np.array_equal(a,src)

def test_synthetic_repeatability():
    a=next(sequence("low_light")); b=next(sequence("low_light"))
    assert np.array_equal(a[0],b[0]) and a[1:]==b[1:]

def test_synthetic_detector_pixels_not_annotations():
    frame,gt,_=next(sequence("clear")); detector=ColorDetector()
    assert detector.detect(frame)
    assert detector.detect(np.zeros_like(frame))==[]

def test_low_light_two_stage_improves():
    detector=ColorDetector(); data=list(sequence("low_light")); gt=[x[1] for x in data]
    pred=[detector.detect(x[0]) for x in data]
    results=[]
    for enabled in (False,True):
        tracker=Tracker(two_stage=enabled); counter=Counter(320); observations=[]
        for i,p in enumerate(pred):
            obs=tracker.step(p,i); counter.step(obs); observations.append(obs)
        results.append((counter.totals(),tracking_metrics(gt,observations)))
    assert results[1][0]=={"left":1,"right":2}
    assert results[1][1]["id_switches"] < results[0][1]["id_switches"]

def test_manifest_hash_and_provenance(tmp_path):
    file=tmp_path/"fixture.png"; cv2.imwrite(str(file),np.zeros((10,10,3),np.uint8))
    manifest=tmp_path/"manifest.json"
    row={"file":"fixture.png","sha256":sha(file),"source":"invented fixture","license":"synthetic",
         "boxes":[{"box":[0,0,10,10],"label":"car"}]}
    manifest.write_text(json.dumps({"images":[row]}))
    assert len(list(load_manifest(manifest)))==1
    row["sha256"]="invalid";manifest.write_text(json.dumps({"images":[row]}))
    with pytest.raises(ValueError):list(load_manifest(manifest))
