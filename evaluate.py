"""Evaluate saved weights on the validation split, without tuning."""
import csv
import json
from train import model, load, torch, labels

def metrics(cm):
    rows = {}
    for k,name in enumerate(labels):
        tp = cm[k][k]
        p = tp/max(1,tp+cm[1-k][k])
        r = tp/max(1,sum(cm[k]))
        rows[name] = [p,r,2*p*r/(p+r) if p+r else 0]
    rows['Macro'] = [sum(pair)/2 for pair in zip(*rows.values())]
    return rows

@torch.no_grad()
def evaluate(still):
    net = model()
    net.load_state_dict(torch.load('still.pt' if still else 'activity.pt',weights_only=True))
    net.eval()
    x,y = load('val',still)
    scores = net(x)
    cm = torch.bincount(y*2+scores.argmax(1),minlength=4).reshape(2,2).tolist()
    with open('still_history.csv' if still else 'history.csv') as f:
        rows = list(csv.DictReader(f))
    best = min(rows,key=lambda r:float(r['val_loss']))
    loss = torch.nn.functional.cross_entropy(scores,y).item()
    assert len(rows)==30 and abs(loss-float(best['val_loss']))<1e-4
    return dict(epoch=int(best['epoch']),matrix=cm,accuracy=(cm[0][0]+cm[1][1])/len(y),
                precision_recall_f1=metrics(cm))

if __name__=='__main__':
    result = {name:evaluate(i) for i,name in enumerate(['Motion','Photo'])}
    print(result)
    with open('metrics.json','w') as f:
        json.dump(result,f,indent=2)
