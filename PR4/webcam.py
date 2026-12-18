from pathlib import Path
import argparse
import cv2
from ultralytics import YOLO
p=argparse.ArgumentParser()
p.add_argument('--camera',type=int,default=0)
p.add_argument('--conf',type=float,default=.4)
a=p.parse_args()
root=Path(__file__).resolve().parent
model=YOLO(str(root/'runs/the_north_face/weights/best.pt'))
cap=cv2.VideoCapture(a.camera,cv2.CAP_DSHOW)
if not cap.isOpened():raise SystemExit('Camera unavailable. Try --camera 1')
try:
 while True:
  ok,frame=cap.read()
  if not ok:break
  result=model.predict(frame,conf=a.conf,verbose=False)[0]
  cv2.imshow('PR4 The North Face | Q to quit',result.plot())
  if cv2.waitKey(1)&255==ord('q'):break
finally:cap.release();cv2.destroyAllWindows()
