from pathlib import Path
from ultralytics import YOLOWorld
import argparse
p=argparse.ArgumentParser()
p.add_argument('--images',default='images')
p.add_argument('--weights',default='yolov8s-worldv2.pt')
p.add_argument('--classes',nargs='+',default=['person','bus','car'])
p.add_argument('--custom-prompts',action='store_true')
a=p.parse_args()
model=YOLOWorld(a.weights)
if a.custom_prompts:
    model.set_classes(a.classes)
    names=dict(enumerate(a.classes))
else:
    # Use the normalized COCO text embeddings stored in the official checkpoint.
    names=model.names
    if any(c not in names.values() for c in a.classes): raise ValueError('Unknown COCO class')
out=Path('labels_pre'); out.mkdir(exist_ok=True)
Path('classes.txt').write_text('\n'.join(a.classes),encoding='utf8')
for f in sorted(Path(a.images).glob('*')):
    if f.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
    r=model.predict(str(f),conf=.15,verbose=False,device='cpu')[0]
    lines=[]
    for box,cls in zip(r.boxes.xywhn.cpu().tolist(),r.boxes.cls.cpu().tolist()):
        name=names[int(cls)]
        if name in a.classes:
            lines.append(str(a.classes.index(name))+' '+' '.join(f'{v:.6f}' for v in box))
    (out/(f.stem+'.txt')).write_text('\n'.join(lines),encoding='utf8')
    print(f.name,len(lines),flush=True)
