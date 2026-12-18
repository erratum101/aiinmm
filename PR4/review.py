import cv2
import numpy as np
from pathlib import Path
import shutil
import argparse
p=argparse.ArgumentParser()
p.add_argument('--images',default='images')
a=p.parse_args()
src=Path('labels_pre'); dst=Path('labels_reviewed'); dst.mkdir(exist_ok=True)
classes=Path('classes.txt').read_text(encoding='utf8').splitlines()
for f in sorted(Path(a.images).glob('*')):
    if f.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
    im=cv2.imread(str(f))
    if im is None: continue
    h,w=im.shape[:2]
    scale=min(1,1000/w,700/h)
    im=cv2.resize(im,(int(w*scale),int(h*scale)))
    H,W=im.shape[:2]
    label=dst/(f.stem+'.txt')
    source=label if label.exists() else src/(f.stem+'.txt')
    boxes=[]
    if source.exists():
        for line in source.read_text().splitlines():
            c,x,y,bw,bh=map(float,line.split())
            boxes.append([int(c),int((x-bw/2)*W),int((y-bh/2)*H),int((x+bw/2)*W),int((y+bh/2)*H)])
    state={'start':None,'end':None,'class':0}
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN: state['start']=(x,y); state['end']=(x,y)
        elif event==cv2.EVENT_MOUSEMOVE and state['start']: state['end']=(x,y)
        elif event==cv2.EVENT_LBUTTONUP and state['start']:
            X,Y=state['start']
            if abs(x-X)>3 and abs(y-Y)>3:
                boxes.append([state['class'],min(X,x),min(Y,y),max(X,x),max(Y,y)])
            state['start']=None
    cv2.namedWindow('Review')
    cv2.setMouseCallback('Review',mouse)
    while True:
        view=im.copy()
        for c,x1,y1,x2,y2 in boxes:
            cv2.rectangle(view,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(view,classes[c],(x1,max(15,y1)),0,.55,(0,255,0),1)
        if state['start']:
            cv2.rectangle(view,state['start'],state['end'],(0,255,255),2)
        cv2.putText(view, f"{f.name} | class {classes[state['class']]} | S save N next D delete Q quit",(8,22),0,.5,(0,0,255),1)
        cv2.imshow('Review',view)
        k=cv2.waitKey(20)&255
        if 48<=k<=57 and k-48<len(classes): state['class']=k-48
        if k==ord('d') and boxes: boxes.pop()
        if k in (ord('s'),ord('n')):
            lines=[f'{c} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}' for c,x1,y1,x2,y2 in boxes]
            label.write_text('\n'.join(lines),encoding='utf8')
            if k==ord('n'): break
        if k==ord('q'): cv2.destroyAllWindows(); raise SystemExit
cv2.destroyAllWindows()
