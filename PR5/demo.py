import numpy as np
from tracker import Tracker
import json
results={}
for mode in ['basic','buffer','inertia','reid']:
    tracker=Tracker(mode=mode)
    history=[]
    for t in range(12):
        boxes=[] if t==5 else [[10*t,0,10*t+20,20],[200-10*t,40,220-10*t,60]]
        features=[] if t==5 else [[1,0],[0,1]]
        history.append(tracker.update(boxes,features))
    switches=sum(len({frame[j] for frame in history if frame})-1 for j in range(2))
    results[mode]={'ids':history,'id_changes':switches}
print(json.dumps(results,indent=2))
