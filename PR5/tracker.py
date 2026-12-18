import numpy as np
from scipy.optimize import linear_sum_assignment

class Tracker:
    def __init__(self, mode='inertia', max_age=5, gate=100):
        self.mode,self.max_age,self.gate=mode,max_age,gate
        self.tracks={}
        self.next_id=0
        self.gallery={}
    def update(self, boxes, features=None):
        boxes=np.asarray(boxes,dtype=float).reshape(-1,4)
        centers=(boxes[:,:2]+boxes[:,2:])/2
        for t in self.tracks.values(): t['age']+=1
        ids=list(self.tracks)
        assigned={}
        if ids and len(centers):
            pred=np.array([self.tracks[i]['pos']+(self.tracks[i]['vel']*self.tracks[i]['age'] if self.mode in ('inertia','reid') else 0) for i in ids])
            dist=np.linalg.norm(pred[:,None,:]-centers[None,:,:],axis=2)
            rows,cols=linear_sum_assignment(dist)
            for r,c in zip(rows,cols):
                if dist[r,c]<=self.gate: assigned[int(c)]=ids[r]
        used=set(assigned.values())
        for j,pos in enumerate(centers):
            if j not in assigned:
                match=None
                if self.mode=='reid' and features is not None:
                    f=np.asarray(features[j]); f=f/(np.linalg.norm(f)+1e-9)
                    scores=[(float(f@v),i) for i,v in self.gallery.items() if i not in used]
                    if scores and max(scores)[0]>=0.8: match=max(scores)[1]
                if match is None:
                    match=self.next_id
                    self.next_id+=1
                assigned[j]=match
                used.add(match)
            i=assigned[j]
            old=self.tracks.get(i)
            vel=(pos-old['pos'])/old['age'] if old else np.zeros(2)
            self.tracks[i]={'pos':pos,'vel':vel,'age':0}
            if features is not None:
                f=np.asarray(features[j],dtype=float)
                self.gallery[i]=f/(np.linalg.norm(f)+1e-9)
        self.tracks={i:t for i,t in self.tracks.items() if t['age']<=(0 if self.mode=='basic' else self.max_age)}
        return [assigned[j] for j in range(len(centers))]
