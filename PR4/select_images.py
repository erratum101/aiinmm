from pathlib import Path
import random, shutil
root=Path('data/coco128')
imgs=root/'images/train2017'
labels=root/'labels/train2017'
groups={0:[],1:[],2:[],3:[]}
for f in sorted(imgs.glob('*.jpg')):
    lf=labels/(f.stem+'.txt')
    ids={int(line.split()[0]) for line in (lf.read_text().splitlines() if lf.exists() else []) if line.strip()}
    # COCO class ids: person 0, car 2, bus 5
    group=0 if 5 in ids else 1 if 2 in ids else 2 if 0 in ids else 3
    groups[group].append(f)
rng=random.Random(42)
for v in groups.values(): rng.shuffle(v)
selected=[]
# Keep all buses and cars, then balance people and negative examples.
selected.extend(groups[0]); selected.extend(groups[1])
remaining=100-len(selected)
selected.extend(groups[2][:max(0,remaining-12)])
remaining=100-len(selected)
selected.extend(groups[3][:remaining])
if len(selected)<100:
    selected.extend(f for f in groups[2] if f not in selected)
selected=selected[:100]
assert len(selected)==100
for f in selected: shutil.copy2(f,Path('images')/f.name)
print('Selected',len(selected),'group sizes',{k:len(v) for k,v in groups.items()})

