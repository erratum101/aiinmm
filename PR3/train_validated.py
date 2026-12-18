import torch, json, time, argparse
from torch import nn
from torchvision import datasets,transforms,models
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score,accuracy_score
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--epochs',type=int,default=20)
a=p.parse_args()
torch.manual_seed(42)
torch.backends.cudnn.benchmark=True
device='cuda' if torch.cuda.is_available() else 'cpu'
norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
train_tf=transforms.Compose([transforms.Resize((144,144)),transforms.RandomCrop(128),transforms.RandomHorizontalFlip(),transforms.ToTensor(),norm])
val_tf=transforms.Compose([transforms.Resize((128,128)),transforms.ToTensor(),norm])
tr=datasets.ImageFolder('data/train',transform=train_tf)
va=datasets.ImageFolder('data/val',transform=val_tf)
assert tr.classes==va.classes
train=DataLoader(tr,batch_size=64,shuffle=True,num_workers=0,pin_memory=device=='cuda')
val=DataLoader(va,batch_size=64,num_workers=0,pin_memory=device=='cuda')
net=models.resnet18(weights=None)
net.load_state_dict(torch.load('data/resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
net.fc=nn.Linear(net.fc.in_features,len(tr.classes))
net.to(device)
counts=torch.bincount(torch.tensor(tr.targets),minlength=len(tr.classes)).float()
weights=(counts.sum()/counts).sqrt().to(device)
criterion=nn.CrossEntropyLoss(weight=weights,label_smoothing=.05)
opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
best=-1
history=[]
for ep in range(a.epochs):
    start=time.time()
    net.train()
    loss_sum=0
    for x,y in train:
        x,y=x.to(device),y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,enabled=device=='cuda'):
            loss=criterion(net(x),y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_sum+=loss.item()*len(y)
    net.eval()
    pred=[]; true=[]
    with torch.no_grad():
        for x,y in val:
            pred.extend(net(x.to(device)).argmax(1).cpu().tolist())
            true.extend(y.tolist())
    f1=f1_score(true,pred,average='macro',zero_division=0)
    acc=accuracy_score(true,pred)
    row={'epoch':ep+1,'loss':loss_sum/len(tr),'val_macro_f1':f1,'val_accuracy':acc,'seconds':time.time()-start}
    history.append(row)
    print(row,flush=True)
    Path('history.json').write_text(json.dumps(history,indent=2))
    if f1>best:
        best=f1
        torch.save({'model':net.state_dict(),'classes':tr.classes,'epoch':ep+1,'val_macro_f1':f1},'best.pt')
    sched.step()
print('best validation macro F1',best,flush=True)
