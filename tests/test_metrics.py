import pytest
from trafficcv.core import Detection,Truth,Observation
from trafficcv.metrics import detection_metrics,tracking_metrics
B=(0,0,10,10)
G=Truth(B,"car",1)
P=Detection(B,.9,"car")

def test_perfect_detection():
    r=detection_metrics([[G]],[[P]])
    assert r["map50"]==r["map50_95"]==r["precision"]==r["recall"]==1

def test_duplicates_false_positive():
    r=detection_metrics([[G]],[[P,P]])
    assert r["precision"]==.5 and r["recall"]==1

def test_no_predictions():
    r=detection_metrics([[G]],[[]])
    assert r["map50"]==0 and r["fn"]==1

def test_wrong_class():
    r=detection_metrics([[G]],[[Detection(B,.99,"truck")]])
    assert r["tp"]==0 and r["fp"]==1

def test_empty_truth():
    assert detection_metrics([[]],[[P]])["map50"] is None

def test_id_switch_after_gap():
    r=tracking_metrics([[G],[G],[G]],[[Observation(B,"car",4)],[],[Observation(B,"car",5)]])
    assert r["id_switches"]==1 and r["misses"]==1
    assert r["matched_idf1_proxy"]==pytest.approx(.4)
    assert r["mota"]==pytest.approx(1/3)

def test_perfect_tracking():
    assert tracking_metrics([[G]] ,[[Observation(B,"car",4)]])["matched_idf1_proxy"]==1

def test_frame_mismatch():
    with pytest.raises(ValueError): detection_metrics([[G]],[])
