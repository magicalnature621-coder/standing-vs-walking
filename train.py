from pathlib import Path
import csv
import torch
from torch import nn
from prepare import labels, cv2, np

torch.set_num_threads(2)

def model():
    return nn.Sequential(
        nn.Conv2d(1,8,5,2,2),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(16,24,3,padding=1),nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(24,2))

def tensor(images):
    return torch.from_numpy(np.stack(images)).float().unsqueeze(1)/64

def load(split, still=False):
    images,targets = [],[]
    for k,label in enumerate(labels):
        for path in sorted(Path('data',split,label).glob('*.png')):
            if still:
                from still import edges
                images.append(edges(cv2.imread(str(path),cv2.IMREAD_COLOR)))
            else:
                images.append(cv2.imread(str(path),cv2.IMREAD_UNCHANGED)[:,:,3])
            targets.append(k)
    return tensor(images),torch.tensor(targets)

def train(still=False):
    torch.manual_seed(42)
    net = model()
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    loss = nn.CrossEntropyLoss()
    x,y = load('train',still)
    v,t = load('val',still)
    best = float('inf')
    with open('still_history.csv' if still else 'history.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','train_loss','train_accuracy','val_loss','val_accuracy'])
        for epoch in range(1,31):
            net.train()
            for ids in torch.randperm(len(y)).split(16):
                batch = x[ids]
                if torch.rand(1).item()<.5:
                    batch = batch.flip(-1)
                if still:
                    batch = batch.roll(int(torch.randint(-3,4,())),3)
                    batch *= .5+torch.rand(len(batch),1,1,1)
                    batch += .12*torch.randn_like(batch)
                    for start in torch.randint(0,30,(3,)):
                        batch[:,:,start:start+3,:] = 0
                opt.zero_grad()
                loss(net(batch),y[ids]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                a,b = net(x),net(v)
                score = loss(b,t).item()
                row = [epoch,loss(a,y).item(),(a.argmax(1)==y).float().mean().item(),
                       score,(b.argmax(1)==t).float().mean().item()]
                writer.writerow(row)
                if score<best:
                    best = score
                    torch.save(net.state_dict(),'still.pt' if still else 'activity.pt')
                    print(row,torch.bincount(t*2+b.argmax(1),minlength=4).tolist())

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--still', action='store_true')
    train(parser.parse_args().still)


