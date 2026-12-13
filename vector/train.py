"""Train small CNN. Select checkpoint based solely on validation macro F1."""
import argparse
import csv
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from .common import CLASSES, SmallCNN, seed_everything, load_folder

@torch.no_grad()
def score(model, loader, device):
    model.eval()
    labels, predictions = [], []
    loss_sum = 0.0
    fn = nn.CrossEntropyLoss()
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        z=model(x)
        loss_sum += fn(z,y).item() * y.numel()
        labels.extend(y.cpu().tolist())
        predictions.extend(z.argmax(1).cpu().tolist())
    return (loss_sum / len(labels), accuracy_score(labels,predictions),
            f1_score(labels,predictions,average='macro',zero_division=0))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/split'))
    parser.add_argument('--out',type=Path,default=Path('experiments'))
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--lr',type=float,default=0.001)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    seed_everything(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainset=load_folder(args.data/'train',training=True)
    valset=load_folder(args.data/'val',training=False)
    loaders=[DataLoader(ds,batch_size=args.batch_size,shuffle=(i==0),num_workers=0)
             for i,ds in enumerate([trainset,valset])]
    model=SmallCNN(len(CLASSES)).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    fn=nn.CrossEntropyLoss()
    args.out.mkdir(parents=True,exist_ok=True)
    history=[]; best=-1.0
    print('Using',device,'| training images',len(trainset),'validation images',len(valset))
    for epoch in range(1,args.epochs+1):
        model.train()
        total_loss=0.0
        for x,y in loaders[0]:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            z=model(x)
            loss=fn(z,y)
            loss.backward()
            optimizer.step()
            total_loss+=loss.item()*len(y)
        val_loss,val_acc,val_f1=score(model,loaders[1],device)
        row={'epoch':epoch,'train_loss':total_loss/len(trainset),
             'val_loss':val_loss,'val_accuracy':val_acc,'val_macro_f1':val_f1}
        history.append(row)
        print(f'epoch {epoch:02d}: loss={row["train_loss"]:.4f}, val accuracy={val_acc:.3f}, val macro F1={val_f1:.3f}')
        if val_f1 > best:
            best=val_f1
            torch.save({'model_state':model.state_dict(),'classes':list(CLASSES),
                        'epoch':epoch,'validation_macro_f1':val_f1,
                        'image_size':128,'seed':args.seed},args.out/'best_cnn.pt')
    with (args.out/'training_history.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0].keys()))
        writer.writeheader();writer.writerows(history)
    print('Saved best CNN based on validation macro F1 to',args.out/'best_cnn.pt')

if __name__=='__main__':
    main()
