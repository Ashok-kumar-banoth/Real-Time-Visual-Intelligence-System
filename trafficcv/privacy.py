"""No source pixels are permitted in real-video output."""
import cv2
import numpy as np

def redact(frame, boxes):
    """Opaque masking of supplied (e.g. synthetic ground truth) sensitive boxes."""
    output=frame.copy(); h,w=output.shape[:2]
    for x1,y1,x2,y2 in boxes:
        a,b=max(0,int(np.floor(x1))),max(0,int(np.floor(y1)))
        c,d=min(w,int(np.ceil(x2))),min(h,int(np.ceil(y2)))
        if c>a and d>b: output[b:d,a:c]=0
    return output

def diagram(shape, observations, counts, line):
    """Render aggregate/vehicle geometry on a blank canvas. No original image read."""
    h,w=shape[:2]; output=np.full((h,w,3),28,np.uint8)
    cv2.line(output,(round(line),0),(round(line),h),(110,110,110),2)
    for obs in observations:
        a,b,c,d=map(round,obs.box)
        cv2.rectangle(output,(a,b),(c,d),(60,190,150),2)
        # No persistent identifiers, appearances, or plates in exported video.
        cv2.putText(output,obs.label,(a,max(15,b-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,(230,230,230),1)
    cv2.putText(output,f"Left: {counts['left']}  Right: {counts['right']}",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1)
    return output
