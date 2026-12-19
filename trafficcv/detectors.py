"""Pixel-space synthetic detector and CPU DNN adapters for COCO vehicle models."""
from pathlib import Path
import cv2
import numpy as np
from .core import Detection,nms
COCO = {2:"car",3:"motorcycle",5:"bus",7:"truck"}

def clipped(x1,y1,x2,y2,w,h):
    b=(max(0.,float(x1)),max(0.,float(y1)),min(float(w),float(x2)),min(float(h),float(y2)))
    return b if b[2]>b[0] and b[3]>b[1] else None

def letterbox(frame,size):
    h,w=frame.shape[:2]; ratio=min(size/w,size/h)
    nw,nh=round(w*ratio),round(h*ratio)
    x,y=(size-nw)//2,(size-nh)//2
    out=np.full((size,size,3),114,np.uint8)
    out[y:y+nh,x:x+nw]=cv2.resize(frame,(nw,nh))
    return out,nw/w,nh/h,x,y

def yolov8_predictions(output,frame_shape,size,scale,threshold=.05):
    """Decode the standard non-end-to-end COCO YOLOv8 ONNX output [1,84,N]."""
    y=np.asarray(output)
    if y.ndim!=3 or y.shape[:2]!=(1,84):
        raise ValueError(f"Expected standard COCO YOLOv8 [1,84,N], got {y.shape}")
    h,w=frame_shape[:2]; sx,sy,px,py=scale; result=[]
    for row in y[0].T:
        c=int(np.argmax(row[4:])); score=float(row[4+c])
        if c not in COCO or score<threshold or not np.isfinite(row).all(): continue
        x,y0,bw,bh=row[:4]
        box=clipped((x-bw/2-px)/sx,(y0-bh/2-py)/sy,(x+bw/2-px)/sx,(y0+bh/2-py)/sy,w,h)
        if box: result.append(Detection(box,score,COCO[c]))
    return nms(result)

class YOLOv8:
    def __init__(self,model,size=640,backend="opencv",threshold=.05):
        self.size,self.backend,self.threshold=size,backend,threshold
        if backend=="opencv":
            self.net=cv2.dnn.readNetFromONNX(str(model))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        elif backend=="ort":
            import onnxruntime as ort
            options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
            self.net=ort.InferenceSession(str(model),sess_options=options,providers=["CPUExecutionProvider"])
        else: raise ValueError("unknown backend")
    def detect(self,frame):
        image,*scale=letterbox(frame,self.size)
        blob=cv2.dnn.blobFromImage(image,1/255.,swapRB=True)
        if self.backend=="opencv":
            self.net.setInput(blob); output=self.net.forward()
        else:
            output=self.net.run(None,{self.net.get_inputs()[0].name:blob})[0]
        return yolov8_predictions(output,frame.shape,self.size,scale,self.threshold)

class YOLOv3:
    """Standard COCO Darknet config, not the historical single-class plate model."""
    def __init__(self,cfg,weights,size=416,threshold=.05):
        self.size,self.threshold=size,threshold
        self.net=cv2.dnn.readNetFromDarknet(str(cfg),str(weights))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    def detect(self,frame):
        image,sx,sy,px,py=letterbox(frame,self.size); h,w=frame.shape[:2]
        self.net.setInput(cv2.dnn.blobFromImage(image,1/255.,swapRB=True))
        result=[]
        for output in self.net.forward(self.net.getUnconnectedOutLayersNames()):
            for row in output:
                if len(row)!=85: raise ValueError("Expected standard 80-class COCO YOLOv3 outputs")
                c=int(np.argmax(row[5:])); score=float(row[5+c])
                # OpenCV Darknet Region layer already multiplies class scores by objectness.
                if c not in COCO or score<self.threshold or not np.isfinite(row).all(): continue
                x,y,bw,bh=row[:4]*self.size
                box=clipped((x-bw/2-px)/sx,(y-bh/2-py)/sy,(x+bw/2-px)/sx,(y+bh/2-py)/sy,w,h)
                if box: result.append(Detection(box,score,COCO[c]))
        return nms(result)

class ColorDetector:
    """Actual raster segmentation on synthetic footage only; not a road detector."""
    def __init__(self,size=320): self.size=size
    def detect(self,frame):
        h,w=frame.shape[:2]; scale=self.size/w
        resized=cv2.resize(frame,(self.size,max(1,round(h*scale))))
        hsv=cv2.cvtColor(resized,cv2.COLOR_BGR2HSV)
        result=[]
        for label,lo,hi in [("car",95,125),("truck",35,85)]:
            mask=cv2.inRange(hsv,np.array([lo,95,25]),np.array([hi,255,255]))
            count,_,stats,_=cv2.connectedComponentsWithStats(mask)
            for x,y,bw,bh,area in stats[1:count]:
                if area < 12 or bw < 5 or bh < 5: continue
                region=hsv[y:y+bh,x:x+bw]
                # Confidence proxy = median value among segmented pixels, not calibrated probability.
                v=region[:,:,2][mask[y:y+bh,x:x+bw]>0]
                score=min(.99,float(np.median(v))/200)
                result.append(Detection((x/scale,y*h/resized.shape[0],(x+bw)/scale,(y+bh)*h/resized.shape[0]),score,label))
        return nms(result)
