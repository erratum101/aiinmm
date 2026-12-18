import torch
from torch import nn
from torch.utils.data import DataLoader,random_split
from torchvision import datasets,transforms
from train import model,accuracy
torch.manual_seed(42)
device='cuda' if torch.cuda.is_available() else 'cpu'
base=datasets.FashionMNIST('data',train=True,transform=transforms.ToTensor())
tr,va=random_split(base,[50000,10000],generator=torch.Generator().manual_seed(42))
test=datasets.FashionMNIST('data',train=False,transform=transforms.ToTensor())
net=model().to(device)
net.load_state_dict(torch.load('fashion.pt',map_location=device,weights_only=True))
opt=torch.optim.Adam(net.parameters(),lr=.0005)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=12)
best=accuracy(net,DataLoader(va,batch_size=256),device)
torch.save(net.state_dict(),'fashion_best.pt')
for epoch in range(12):
    net.train()
    for x,y in DataLoader(tr,batch_size=128,shuffle=True):
        opt.zero_grad()
        loss=nn.functional.cross_entropy(net(x.to(device)),y.to(device))
        loss.backward()
        opt.step()
    val=accuracy(net,DataLoader(va,batch_size=256),device)
    if val>best:
        best=val
        torch.save(net.state_dict(),'fashion_best.pt')
    print(epoch+1,val,flush=True)
    sched.step()
net.load_state_dict(torch.load('fashion_best.pt',map_location=device,weights_only=True))
print('test',accuracy(net,DataLoader(test,batch_size=256),device),flush=True)
