import pytest
from trafficcv.core import Detection,Truth,Observation,iou,assign,nms,Tracker,Counter

def d(x=0,score=.9,label="car"):
    return Detection((x,0,x+20,20),score,label)

def test_iou():
    assert iou(d().box,d(10).box)==pytest.approx(1/3)
    assert iou(d().box,d(30).box)==0
    assert iou((0,0,0,0),(0,0,0,0))==0

def test_assign_class_gating():
    assert assign([d()],[d(label="truck")])==([], [0],[0])
    assert assign([d(),d(30)],[d(30),d()])[0]==[(0,1),(1,0)]

def test_nms_class_aware():
    assert nms([d(score=.8),d(score=.9),d(label="truck")])==[d(score=.9),d(label="truck")]

def test_weak_detection_only_extends_track():
    t=Tracker()
    assert t.step([d(score=.2)],0)==[]
    first=t.step([d()],1)[0]
    second=t.step([d(3,score=.2)],2)[0]
    assert first.track_id==second.track_id

def test_velocity_bridges_missing_frame():
    t=Tracker()
    ident=t.step([d()],0)[0].track_id
    t.step([d(6)],1)
    assert t.step([],2)==[]
    assert t.step([d(18)],3)[0].track_id==ident

def test_expiry():
    t=Tracker(max_gap=1)
    first=t.step([d()],0)[0].track_id
    assert t.step([d()],3)[0].track_id!=first

def test_frame_order():
    t=Tracker();t.step([],1)
    with pytest.raises(ValueError):t.step([],1)

def test_single_stage_disregards_low_scores():
    t=Tracker(two_stage=False);t.step([d()],0)
    assert not t.step([d(score=.2)],1)

def test_count_once_per_direction_and_deadband():
    c=Counter(20,deadband=2)
    for x in [0,9,11,15,16,0,15]:
        c.step([Observation(d(x).box,"car",1)])
    assert c.totals()=={"left":1,"right":1}

def test_roi_and_bounded_trajectories():
    from trafficcv.core import RegionAnalytics
    region=RegionAnalytics((0,0,50,50),max_history=2,max_idle=1)
    for i in range(3):
        assert region.step([Observation(d(i).box,"car",1)],i)==1
    assert len(region.recent[1])==2
    region.step([],4)
    assert not region.recent and region.summary()=={"mean_occupancy":.75,"peak_occupancy":1}
