"""Deterministic, private-by-construction traffic sequences, no external assets."""
import cv2
import numpy as np
from .core import Truth

WIDTH,HEIGHT,FRAMES,FPS=640,360,100,20
SCENARIOS=("clear","low_light","occlusion","crowded")

def sequence(name):
    if name not in SCENARIOS: raise ValueError(name)
    rng=np.random.default_rng(42)
    for t in range(FRAMES):
        frame=np.full((HEIGHT,WIDTH,3),45,np.uint8)
        cv2.line(frame,(0,180),(WIDTH,180),(100,100,100),2)
        truth=[]; sensitive=[]
        specs=[(1,"car",20+5*t,75,70,36),(2,"truck",550-5*t,230,85,42),
               (3,"car",0+4*t,140,60,30)]
        if name=="crowded":
            specs += [(4,"car",max(-40,200-2*t),75,70,36),(5,"truck",50+4*t,230,82,42)]
        for k,label,x,y,w,h in specs:
            x1,y1,x2,y2=max(0,x),y,min(WIDTH,x+w),y+h
            if x2<=x1: continue
            truth.append(Truth((x1,y1,x2,y2),label,k))
            color=(225,90,35) if label=="car" else (35,190,45)
            if name=="low_light" and 35<=t<=65: color=tuple(int(v*.35) for v in color)
            cv2.rectangle(frame,(x1,y1),(x2-1,y2-1),color,-1)
            # Entirely invented face and plate markings, not people/identifiers.
            for dx,dy,ww,hh in [(8,5,12,10),(w-23,h-11,17,7)]:
                a,b,c,d=max(0,x+dx),y+dy,min(WIDTH,x+dx+ww),y+dy+hh
                if c>a:
                    cv2.rectangle(frame,(a,b),(c-1,d-1),(220,220,220),-1)
                    cv2.line(frame,(a,b),(c-1,d-1),(20,20,20),1)
                    sensitive.append((a,b,c,d))
        if name=="occlusion" and 42<=t<=53:
            # Full-extent ground truth retained for occluded objects: an explicit stress test.
            cv2.rectangle(frame,(230,60),(330,170),(85,85,85),-1)
        if name=="low_light":
            noise=rng.integers(-5,6,size=frame.shape,dtype=np.int16)
            frame=np.clip(frame.astype(np.int16)+noise,0,255).astype(np.uint8)
        yield frame,truth,sensitive
