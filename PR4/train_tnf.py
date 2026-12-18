from pathlib import Path
from ultralytics import YOLO
import torch

if __name__ == '__main__':
    root=Path(__file__).resolve().parent
    device=0 if torch.cuda.is_available() else 'cpu'
    model=YOLO(str(root/'yolov8n.pt'))
    model.train(data=str(root/'data/data.yaml'),epochs=80,imgsz=960,batch=4 if device==0 else 2,
                device=device,workers=0,amp=False,patience=20,seed=42,
                project=str(root/'runs'),name='the_north_face',exist_ok=False,
                mosaic=0.5,close_mosaic=10,plots=True)
    best=YOLO(str(model.trainer.best))
    for split in ('val','test'):
        metrics=best.val(data=str(root/'data/data.yaml'),split=split,imgsz=960,
                         batch=4 if device==0 else 2,device=device,workers=0,
                         project=str(root/'runs'),name='tnf_'+split,exist_ok=False)
        print(split,'mAP50',metrics.box.map50,'mAP50-95',metrics.box.map,flush=True)
