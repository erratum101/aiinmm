from ultralytics import YOLO
import argparse
p=argparse.ArgumentParser()
p.add_argument('--data',required=True)
p.add_argument('--epochs',type=int,default=50)
p.add_argument('--weights',default='yolov8n.pt')
a=p.parse_args()
model=YOLO(a.weights)
model.train(data=a.data,epochs=a.epochs,imgsz=640,project='runs',name='custom')
best=YOLO(str(model.trainer.best))
metrics=best.val(data=a.data,split='test')
print('mAP50',metrics.box.map50)
import numpy as np
v=metrics.box
if len(v.f1):
    i=int(np.argmax(v.f1))
    print('best F1',v.f1[i],'precision',v.p[i],'recall',v.r[i])
best.export(format='onnx')
