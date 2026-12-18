from pathlib import Path
import csv, time, json
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parent
WEIGHT=ROOT/'runs/the_north_face/weights/best.pt'
DATA=ROOT/'data/data.yaml'
OUT=ROOT/'benchmark_tnf';OUT.mkdir(exist_ok=True)
SIZE=640

def iou(a,b):
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-9)

def confidence():
    model=YOLO(str(WEIGHT));items=[]
    for f in sorted((ROOT/'data/val/images').glob('*')):
        if f.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
        im=cv2.imread(str(f));h,w=im.shape[:2]
        lab=ROOT/'data/val/labels'/(f.stem+'.txt')
        gt=[]
        for line in lab.read_text().splitlines():
            if not line.strip():continue
            _,x,y,bw,bh=map(float,line.split())
            gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        r=model.predict(im,conf=.001,imgsz=SIZE,verbose=False)[0]
        items.append((np.asarray(gt).reshape(-1,4),r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()))
    rows=[]
    for th in np.arange(.05,1,.05):
        tp=fp=fn=0
        for gt,b,c in items:
            b=b[c>=th];mat=iou(gt,b)
            # Greedy highest IoU matching at IoU 0.5.
            pairs=sorted(((mat[i,j],i,j) for i in range(len(gt)) for j in range(len(b)) if mat[i,j]>=.5),reverse=True)
            gi=set();pi=set()
            for v,i,j in pairs:
                if i not in gi and j not in pi:gi.add(i);pi.add(j)
            tp+=len(gi);fp+=len(b)-len(pi);fn+=len(gt)-len(gi)
        p=tp/max(tp+fp,1);r=tp/max(tp+fn,1)
        rows.append(dict(conf=round(float(th),2),precision=p,recall=r,f1=2*p*r/max(p+r,1e-12),tp=tp,fp=fp,fn=fn))
    with (OUT/'confidence.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    best=max(rows,key=lambda x:(x['f1'],x['precision'],x['conf']))
    (OUT/'best_conf.json').write_text(json.dumps(best,indent=2))
    print('best confidence',best,flush=True)

def export():
    model=YOLO(str(WEIGHT))
    print('ONNX',model.export(format='onnx',imgsz=SIZE,simplify=False,opset=17),flush=True)
    import subprocess, sys
    subprocess.run([sys.executable,str(ROOT/'build_engine_bytes.py')],check=True)

def bench():
    image=cv2.imread(str(next((ROOT/'data/val/images').glob('*.jpg'))))
    configs=[('pytorch_cpu',WEIGHT,'cpu'),('pytorch_gpu',WEIGHT,0),('onnx_cpu',WEIGHT.with_suffix('.onnx'),'cpu'),('tensorrt_gpu',WEIGHT.with_suffix('.engine'),0)]
    rows=[]
    for name,path,device in configs:
        if not path.exists():print('missing',path,flush=True);continue
        model=YOLO(str(path))
        for _ in range(5):model.predict(image,imgsz=SIZE,device=device,verbose=False)
        times=[]
        for _ in range(30):
            if device==0:torch.cuda.synchronize()
            t=time.perf_counter()
            model.predict(image,imgsz=SIZE,device=device,verbose=False)
            if device==0:torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000)
        metrics=model.val(data=str(DATA),split='test',imgsz=SIZE,batch=1,device=device,verbose=False,
                          project=str(OUT/'val'),name=name,exist_ok=True,plots=False)
        row=dict(model=name,map50=float(metrics.box.map50),map50_95=float(metrics.box.map),
                 latency_ms=float(np.mean(times)),p95_ms=float(np.percentile(times,95)))
        rows.append(row);print(row,flush=True)
        with (OUT/'benchmark.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)

if __name__=='__main__':
    import sys
    {'confidence':confidence,'export':export,'bench':bench}[sys.argv[1]]()
