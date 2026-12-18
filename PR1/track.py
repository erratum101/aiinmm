import cv2
import argparse
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('video')
p.add_argument('--out',default='result.mp4')
p.add_argument('--lower',nargs=3,type=int,default=[0,100,70])
p.add_argument('--upper',nargs=3,type=int,default=[10,255,255])
a=p.parse_args()
cap=cv2.VideoCapture(a.video)
if not cap.isOpened(): raise SystemExit('Cannot open video')
fps=cap.get(cv2.CAP_PROP_FPS) or 25
w,h=int(cap.get(3)),int(cap.get(4))
out=cv2.VideoWriter(a.out,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
if not out.isOpened(): raise SystemExit('Cannot open output')
import numpy as np
path=[]
while True:
    ok,frame=cap.read()
    if not ok: break
    mask=cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),np.array(a.lower,dtype=np.uint8),np.array(a.upper,dtype=np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for point in path:
        cv2.drawMarker(frame,point,(0,255,255),cv2.MARKER_CROSS,12,2)
    if contours:
        c=max(contours,key=cv2.contourArea)
        m=cv2.moments(c)
        if m['m00']>20:
            path.append((int(m['m10']/m['m00']),int(m['m01']/m['m00'])))
    out.write(frame)
cap.release()
out.release()
