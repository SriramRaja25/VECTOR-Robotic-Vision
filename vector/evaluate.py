"""Run final test-set evaluation ONCE after tuning decisions are fixed."""
import argparse
import json
from pathlib import Path
import numpy as np
import joblib
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import CLASSES, load_folder, load_cnn
from .baseline import features_from_folder


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['cnn','baseline'],required=True)
    parser.add_argument('--data',type=Path,default=Path('data/split'))
    parser.add_argument('--out',type=Path,default=Path('experiments'))
    args=parser.parse_args()
    if args.model=='baseline':
        saved=joblib.load(args.out/'hog_svm.joblib') # Local file created by you ONLY
        if tuple(saved['classes'])!=CLASSES: raise ValueError('Class label mismatch')
        X,y=features_from_folder(args.data/'test')
        prediction=saved['model'].predict(X)
    else:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model=load_cnn(args.out/'best_cnn.pt',device)
        ds=load_folder(args.data/'test')
        loader=DataLoader(ds,batch_size=32,shuffle=False,num_workers=0)
        truth=[]; predicted=[]
        with torch.inference_mode():
            for x,y in loader:
                predicted.extend(model(x.to(device)).argmax(1).cpu().tolist())
                truth.extend(y.tolist())
        y=np.asarray(truth)
        prediction=np.asarray(predicted)
    results={'model':args.model,'accuracy':float(accuracy_score(y,prediction)),
             'macro_f1':float(f1_score(y,prediction,average='macro',zero_division=0)),
             'num_test_images':int(len(y)),
             'per_class':classification_report(y,prediction,labels=list(range(len(CLASSES))),
                                               target_names=list(CLASSES),zero_division=0,output_dict=True)}
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/f'{args.model}_test_metrics.json').open('w',encoding='utf-8') as f:
        json.dump(results,f,indent=2)
    cm=confusion_matrix(y,prediction,labels=list(range(len(CLASSES))))
    disp=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=CLASSES)
    disp.plot(cmap='Blues',xticks_rotation=35)
    plt.tight_layout()
    plt.savefig(args.out/f'{args.model}_confusion_matrix.png',dpi=150)
    plt.close()
    print(f'{args.model}: TEST accuracy={results["accuracy"]:.4f} macro-F1={results["macro_f1"]:.4f}')
    print(classification_report(y,prediction,labels=list(range(len(CLASSES))),
                                target_names=list(CLASSES),zero_division=0))
    print('Wrote metrics and confusion matrix to',args.out)

if __name__=='__main__':
    main()
