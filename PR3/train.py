import torch
from torch import nn
from torchvision import datasets,transforms,models
from torch.utils.data import DataLoader
from pathlib import Path
import pandas as pd
import argparse
p=argparse.ArgumentParser()
p.add_argument('--train',required=True)
p.add_argument('--test',required=True)
p.add_argument('--epochs',type=int,default=5)
a=p.parse_args()
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)
transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
data=datasets.ImageFolder(a.train,transform=transform)
net=models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
net.fc=nn.Linear(net.fc.in_features,len(data.classes))
net.to(device)
opt=torch.optim.AdamW(net.parameters(),lr=0.0001)
for epoch in range(a.epochs):
    net.train()
    for x,y in DataLoader(data,batch_size=32,shuffle=True):
        opt.zero_grad()
        loss=nn.functional.cross_entropy(net(x.to(device)),y.to(device))
        loss.backward()
        opt.step()
    print('epoch',epoch+1)
torch.save({'model':net.state_dict(),'classes':data.classes},'simpsons.pt')
net.eval()
from PIL import Image
files=sorted(Path(a.test).glob('*'))
rows=[]
with torch.no_grad():
    for f in files:
        if f.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
        x=transform(Image.open(f).convert('RGB')).unsqueeze(0).to(device)
        label=data.classes[net(x).argmax(1).item()]
        rows.append((f.name,label))
pd.DataFrame(rows,columns=['id','character']).to_csv('submission.csv',index=False)
