"""Explicit any-class aggregated MOT and class-macro interpolated AP."""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from .core import assign,iou

def detection_metrics(truth_frames, predicted_frames, operating=.5):
    if len(truth_frames)!=len(predicted_frames): raise ValueError("frame counts differ")
    classes=sorted({d.label for frame in truth_frames for d in frame})
    thresholds=np.linspace(.5,.95,10)
    per_class={}
    for label in classes:
        gt=[[d for d in f if d.label==label] for f in truth_frames]
        total=sum(map(len,gt))
        preds=sorted([(i,d) for i,f in enumerate(predicted_frames) for d in f if d.label==label],key=lambda x:-x[1].score)
        aps=[]
        for threshold in thresholds:
            taken=set(); tp=[]
            for i,d in preds:
                eligible=[(iou(d.box,g.box),j) for j,g in enumerate(gt[i]) if (i,j) not in taken]
                best,j=max(eligible,default=(-1,-1))
                hit=best>=threshold
                if hit: taken.add((i,j))
                tp.append(int(hit))
            cum=np.cumsum(tp); precision=cum/np.arange(1,len(tp)+1); recall=cum/total
            aps.append(float(np.mean([max(precision[recall>=r],default=0.) for r in np.linspace(0,1,101)])))
        per_class[label]={"ap50":aps[0],"ap50_95":float(np.mean(aps)),"ground_truth":total}
    tp=fp=fn=0
    for g,p in zip(truth_frames,predicted_frames):
        p=[d for d in p if d.score>=operating]
        pairs,miss,extra=assign(g,p,.5)
        tp+=len(pairs); fn+=len(miss); fp+=len(extra)
    return {"precision":tp/(tp+fp) if tp+fp else 0.,"recall":tp/(tp+fn) if tp+fn else 0.,
            "tp":tp,"fp":fp,"fn":fn,"map50":float(np.mean([v["ap50"] for v in per_class.values()])) if classes else None,
            "map50_95":float(np.mean([v["ap50_95"] for v in per_class.values()])) if classes else None,"per_class":per_class}

def tracking_metrics(truth_frames, tracked_frames):
    if len(truth_frames)!=len(tracked_frames): raise ValueError("frame counts differ")
    matches=Counter(); past={}; switches=miss=extra=0
    ng=sum(map(len,truth_frames)); npred=sum(map(len,tracked_frames))
    for gt,observed in zip(truth_frames,tracked_frames):
        pairs,unmatched,unobserved=assign(gt,observed,.5)
        miss+=len(unmatched); extra+=len(unobserved)
        for a,b in pairs:
            g,p=gt[a].object_id,observed[b].track_id
            if g in past and past[g]!=p: switches+=1
            past[g]=p; matches[g,p]+=1
    g_ids=sorted({g for g,p in matches}); p_ids=sorted({p for g,p in matches})
    if g_ids and p_ids:
        weights=np.array([[matches[g,p] for p in p_ids] for g in g_ids])
        r,c=linear_sum_assignment(-weights); idtp=int(weights[r,c].sum())
    else: idtp=0
    return {"gt_observations":ng,"predicted_observations":npred,"misses":miss,"false_positives":extra,
            "id_switches":switches,"mota":1-(miss+extra+switches)/ng if ng else None,
            "matched_idf1_proxy":2*idtp/(ng+npred) if ng+npred else None,
            "identity_matches":idtp}
