import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

def model():
    return nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(16,20,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Flatten(),nn.Linear(20*7*7,10))

@torch.no_grad()
def accuracy(net,loader,device):
    net.eval()
    correct=total=0
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        correct+=(net(x).argmax(1)==y).sum().item()
        total+=len(y)
    return correct/total

def run(dataset):
    torch.manual_seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cls={'mnist':datasets.MNIST,'fashion':datasets.FashionMNIST}[dataset]
    train=cls('data',train=True,download=True,transform=transforms.ToTensor())
    test=cls('data',train=False,download=True,transform=transforms.ToTensor())
    tr,va=random_split(train,[50000,10000],generator=torch.Generator().manual_seed(42))
    loaders=[DataLoader(d,batch_size=128,shuffle=(i==0)) for i,d in enumerate([tr,va,test])]
    net=model().to(device)
    print('parameters',sum(p.numel() for p in net.parameters()))
    opt=torch.optim.Adam(net.parameters(),lr=0.001)
    for epoch in range(5):
        net.train()
        for x,y in loaders[0]:
            opt.zero_grad()
            loss=nn.functional.cross_entropy(net(x.to(device)),y.to(device))
            loss.backward()
            opt.step()
        print(epoch+1,'validation',accuracy(net,loaders[1],device))
    print('test',accuracy(net,loaders[2],device))
    torch.save(net.state_dict(),dataset+'.pt')

if __name__=='__main__':
    import sys
    run(sys.argv[1] if len(sys.argv)>1 else 'mnist')

