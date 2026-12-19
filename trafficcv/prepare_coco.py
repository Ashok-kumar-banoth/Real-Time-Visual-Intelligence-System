"""Prepare a small deterministic COCO val2017 subset from local annotations.
Only CC BY 2.0 and CC BY-SA 2.0 entries, no annotated people, no vehicle crowd/ignore regions.
Downloads individual images only if explicitly requested; never commits images.
"""
import argparse,json,random,urllib.request
from collections import defaultdict
from pathlib import Path
from .coco_benchmark import sha

CATEGORIES={3:"car",4:"motorcycle",6:"bus",8:"truck"}  # COCO annotation IDs, not model indices

def select(data,positives,negatives,seed):
    licenses={x["id"]:x for x in data["licenses"]}; by_image=defaultdict(list)
    for a in data["annotations"]: by_image[a["image_id"]].append(a)
    positive=[]; negative=[]
    for im in data["images"]:
        license=licenses.get(im["license"],{})
        if not any(u in license.get("url", "") for u in ("creativecommons.org/licenses/by/2.0/", "creativecommons.org/licenses/by-sa/2.0/")): continue
        ann=by_image[im["id"]]
        if any(a["category_id"]==1 for a in ann): continue
        v=[a for a in ann if a["category_id"] in CATEGORIES]
        if any(a.get("iscrowd") or a.get("ignore") for a in v): continue
        boxes=[]
        for a in v:
            x,y,w,h=a["bbox"]; x1,y1=max(0,x),max(0,y); x2,y2=min(im["width"],x+w),min(im["height"],y+h)
            if x2>x1 and y2>y1: boxes.append({"box":[x1,y1,x2,y2],"label":CATEGORIES[a["category_id"]]})
        if len(boxes)!=len(v): continue
        (positive if boxes else negative).append((im,license,boxes))
    rng=random.Random(seed)
    positive.sort(key=lambda r:r[0]["id"]); negative.sort(key=lambda r:r[0]["id"])
    if len(positive)<positives or len(negative)<negatives: raise ValueError(f"Available eligible images: {len(positive)} positives, {len(negative)} negatives")
    return rng.sample(positive,positives)+rng.sample(negative,negatives)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--annotations",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--images-dir",type=Path)
    p.add_argument("--download",action="store_true"); p.add_argument("--positives",type=int,default=40)
    p.add_argument("--negatives",type=int,default=10); p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.positives<=0 or a.negatives<0: p.error("invalid sample counts")
    if not (a.download or a.images_dir): p.error("supply local val2017 images or --download")
    rows=select(json.loads(a.annotations.read_text()),a.positives,a.negatives,a.seed)
    directory=a.output_dir; directory.mkdir(parents=True,exist_ok=True)
    images=directory/"images"; images.mkdir(exist_ok=True)
    manifest=[]
    for im,license,boxes in rows:
        name=Path(im["file_name"]).name
        if not name.endswith(".jpg"): raise ValueError("unexpected filename")
        target=images/name
        url="https://s3.amazonaws.com/images.cocodataset.org/val2017/"+name
        if not target.exists():
            if a.images_dir:
                import shutil
                shutil.copyfile(a.images_dir/name,target)
            else:
                with urllib.request.urlopen(url,timeout=60) as response:
                    content=response.read(20*1024*1024+1)
                if len(content)>20*1024*1024: raise ValueError("image too large")
                target.write_bytes(content)
        manifest.append({"file":"images/"+name,"sha256":sha(target),"source":im.get("flickr_url",url),
                         "license":license["url"],"boxes":boxes})
    (directory/"manifest.json").write_text(json.dumps({"dataset":"COCO val2017; fixed exploratory subset",
        "annotation_sha256":sha(a.annotations),"seed":a.seed,"images":manifest},indent=2)+"\n")
    print(f"Prepared {len(manifest)} locally stored images; do not publish raw images or manifest")

if __name__=="__main__":main()
