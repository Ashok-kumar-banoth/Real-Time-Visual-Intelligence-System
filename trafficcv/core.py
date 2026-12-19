"""Half-open pixel boxes and class-aware association. No image or identity storage."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

Box = tuple[float, float, float, float]

@dataclass(frozen=True)
class Detection:
    box: Box
    score: float
    label: str

@dataclass(frozen=True)
class Truth:
    box: Box
    label: str
    object_id: int

@dataclass(frozen=True)
class Observation:
    box: Box
    label: str
    track_id: int

def iou(a: Box, b: Box) -> float:
    x = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = x*y
    union = max(0., a[2]-a[0])*max(0., a[3]-a[1]) + max(0., b[2]-b[0])*max(0., b[3]-b[1]) - inter
    return inter/union if union else 0.

def center(b: Box) -> tuple[float, float]:
    return (b[0]+b[2])/2, (b[1]+b[3])/2

def assign(left, right, threshold=.3):
    """Maximize number of valid matches first, then sum of IoUs."""
    if not left or not right:
        return [], list(range(len(left))), list(range(len(right)))
    overlap = np.array([[iou(a.box,b.box) if a.label == b.label else -1. for b in right] for a in left])
    # Invalid edges rank below any possible sum of valid IoUs.
    cost = np.where(overlap >= threshold, -overlap, len(left)+len(right)+1.)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(i),int(j)) for i,j in zip(rows,cols) if overlap[i,j] >= threshold]
    return pairs, [i for i in range(len(left)) if i not in {a for a,_ in pairs}], [j for j in range(len(right)) if j not in {b for _,b in pairs}]

def nms(items: list[Detection], threshold=.45):
    kept = []
    for d in sorted(items, key=lambda x: -x.score):
        if all(d.label != k.label or iou(d.box,k.box) <= threshold for k in kept):
            kept.append(d)
    return kept

@dataclass
class _Track:
    box: Box
    label: str
    track_id: int
    last: int
    velocity: np.ndarray
    def predict(self, frame: int):
        return Observation(tuple(np.array(self.box)+self.velocity*(frame-self.last)), self.label,self.track_id)
    def update(self,d,frame):
        self.velocity = (np.array(d.box)-np.array(self.box))/(frame-self.last)
        self.box,self.last=d.box,frame

class Tracker:
    """Constant-velocity IoU tracker; optional second association of weak detections.
    Not a full ByteTrack implementation: no Kalman filter or appearance embedding.
    IDs are video-local, observations emitted only when matched to a detection.
    """
    def __init__(self, high=.5, low=.15, match=.2, max_gap=5, two_stage=True):
        if not 0 < low <= high <= 1 or not 0 < match <= 1 or max_gap < 0:
            raise ValueError("invalid tracker configuration")
        self.high,self.low,self.match,self.max_gap,self.two_stage=high,low,match,max_gap,two_stage
        self.tracks={}; self.next_id=1; self.frame=-1
    def step(self, detections: list[Detection], frame: int):
        if frame <= self.frame:
            raise ValueError("frame indices must increase")
        self.frame=frame
        self.tracks={k:t for k,t in self.tracks.items() if frame-t.last <= self.max_gap+1}
        tracks=list(self.tracks.values())
        high=[d for d in detections if d.score >= self.high]
        low=[d for d in detections if self.low <= d.score < self.high]
        pairs,unmatched,new=assign([t.predict(frame) for t in tracks],high,self.match)
        out=[]
        def update(t,d):
            t.update(d,frame)
            out.append(Observation(t.box,t.label,t.track_id))
        for i,j in pairs: update(tracks[i],high[j])
        if self.two_stage:
            pairs,_,_=assign([tracks[i].predict(frame) for i in unmatched],low,self.match)
            for i,j in pairs: update(tracks[unmatched[i]],low[j])
        for j in new:
            d=high[j]; k=self.next_id; self.next_id+=1
            self.tracks[k]=_Track(d.box,d.label,k,frame,np.zeros(4))
            out.append(Observation(d.box,d.label,k))
        return sorted(out,key=lambda x:x.track_id)

class Counter:
    """One crossing per track per direction; deadband suppresses line jitter."""
    def __init__(self,line:float,deadband:float=3):
        self.line,self.deadband=line,deadband
        self.side={}; self.events=set()
    def step(self,observations):
        for o in observations:
            x,_=center(o.box); side=(-1 if x < self.line-self.deadband else 1 if x > self.line+self.deadband else 0)
            if not side: continue
            before=self.side.get(o.track_id)
            if before is not None and before != side:
                self.events.add((o.track_id, "right" if side==1 else "left"))
            self.side[o.track_id]=side
    def totals(self):
        return {s:sum(d==s for _,d in self.events) for s in ("left","right")}

class RegionAnalytics:
    """In-memory bounded recent centroids and aggregate ROI occupancy.
    ROI is an axis-aligned rectangle in source coordinates; no persistent paths.
    """
    def __init__(self,roi:Box,max_history=30,max_idle=6):
        if roi[0]>=roi[2] or roi[1]>=roi[3] or max_history<=0 or max_idle<0:
            raise ValueError("invalid region geometry or retention")
        self.roi,self.max_history,self.max_idle=roi,max_history,max_idle
        self.recent={}; self.last={}; self.frame=-1; self.sum_occupancy=0; self.peak=0; self.frames=0
    def step(self,observations,frame):
        if frame<=self.frame: raise ValueError("frame indices must increase")
        self.frame=frame
        for k in list(self.last):
            if frame-self.last[k]>self.max_idle:
                del self.last[k]; del self.recent[k]
        count=0; a,b,c,d=self.roi
        for o in observations:
            x,y=center(o.box); key=o.track_id
            self.last[key]=frame
            self.recent[key]=(self.recent.get(key,[])+[(x,y)])[-self.max_history:]
            count+=int(a<=x<c and b<=y<d)
        self.sum_occupancy+=count; self.peak=max(self.peak,count); self.frames+=1
        return count
    def summary(self):
        return {"mean_occupancy":self.sum_occupancy/self.frames if self.frames else 0.,"peak_occupancy":self.peak}
