import copy
import torch
from torch import nn
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
from train import model,accuracy
device='cuda' if torch.cuda.is_available() else 'cpu'
tf=transforms.Compose([transforms.ToTensor(),transforms.Lambda(lambda x:x.transpose(1,2))])
from pathlib import Path
import gzip, numpy as np
from torch.utils.data import TensorDataset
def load_letters(split):
    root=Path('data/letters')
    with gzip.open(root/f'emnist-letters-{split}-images-idx3-ubyte.gz','rb') as f:
        raw=f.read()
    x=np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(-1,28,28).copy()
    with gzip.open(root/f'emnist-letters-{split}-labels-idx1-ubyte.gz','rb') as f:
        y=np.frombuffer(f.read(),dtype=np.uint8,offset=8).astype(np.int64)-1
    return TensorDataset(torch.from_numpy(x).unsqueeze(1).transpose(2,3).float()/255,torch.from_numpy(y))
letters=load_letters('train')
test=load_letters('test')
digits=datasets.MNIST('data',train=False,download=True,transform=transforms.ToTensor())
lt=DataLoader(test,batch_size=256)
dt=DataLoader(digits,batch_size=256)
base=model().to(device)
base.load_state_dict(torch.load('mnist.pt',map_location=device))
digit_head=copy.deepcopy(base[-1])
for mode in ['scratch','finetune']:
    net=model().to(device) if mode=='scratch' else copy.deepcopy(base)
    net[-1]=nn.Linear(net[-1].in_features,26).to(device)
    def digit_accuracy():
        digit_net=copy.deepcopy(net)
        digit_net[-1]=copy.deepcopy(digit_head)
        return accuracy(digit_net,dt,device)
    print(mode,'before letters',accuracy(net,lt,device),'digits with original head',digit_accuracy())
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    for epoch in range(5):
        net.train()
        for x,y in DataLoader(letters,batch_size=128,shuffle=True):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(net(x.to(device)),y.to(device))
            loss.backward()
            opt.step()
    print(mode,'after letters',accuracy(net,lt,device),'digits with original head',digit_accuracy())
    torch.save(net.state_dict(),mode+'.pt')

