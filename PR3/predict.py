import argparse,csv
from pathlib import Path
import torch
from PIL import Image
from torchvision import models,transforms
p=argparse.ArgumentParser()
p.add_argument('--images',required=True)
p.add_argument('--sample',required=True)
p.add_argument('--out',default='submission.csv')
a=p.parse_args()
device='cuda' if torch.cuda.is_available() else 'cpu'
ckpt=torch.load('best.pt',map_location=device,weights_only=True)
net=models.resnet18(weights=None)
net.fc=torch.nn.Linear(net.fc.in_features,len(ckpt['classes']))
net.load_state_dict(ckpt['model']); net.to(device).eval()
tf=transforms.Compose([transforms.Resize((128,128)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
with open(a.sample,newline='',encoding='utf8') as f:
    reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
assert 'Id' in fields and 'Expected' in fields
with torch.inference_mode():
    for row in rows:
        path=Path(a.images)/row['Id']
        with Image.open(path) as im: x=tf(im.convert('RGB')).unsqueeze(0).to(device)
        row['Expected']=ckpt['classes'][net(x).argmax(1).item()]
with open(a.out,'w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
print('Saved',len(rows),'predictions')
