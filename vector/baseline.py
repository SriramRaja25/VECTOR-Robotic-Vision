"""Traditional comparison: OpenCV HOG descriptors + linear SVM."""
import argparse
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from PIL import Image
from .common import CLASSES, SIZE

HOG = cv2.HOGDescriptor((128,128), (16,16), (8,8), (8,8), 9)

def hog_features(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Image unreadable: {path}')
    image = cv2.resize(image, (SIZE, SIZE))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return HOG.compute(gray).ravel()


def features_from_folder(root):
    X, y = [], []
    for idx, cls in enumerate(CLASSES):
        path = root / cls
        if not path.exists():
            raise FileNotFoundError(path)
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
        for fp in files:
            X.append(hog_features(fp))
            y.append(idx)
    if not X:
        raise RuntimeError(f'No images in {root}')
    return np.stack(X), np.asarray(y)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/split'))
    parser.add_argument('--out',type=Path,default=Path('experiments'))
    args=parser.parse_args()
    Xtr,ytr=features_from_folder(args.data/'train')
    Xval,yval=features_from_folder(args.data/'val')
    model=make_pipeline(StandardScaler(),LinearSVC(C=1.0,random_state=42,max_iter=10000))
    model.fit(Xtr,ytr)
    preds=model.predict(Xval)
    print(f'Baseline validation accuracy={accuracy_score(yval,preds):.4f}; macro-F1={f1_score(yval,preds,average="macro",zero_division=0):.4f}')
    args.out.mkdir(parents=True,exist_ok=True)
    joblib.dump({'model':model,'classes':CLASSES},args.out/'hog_svm.joblib')
    print('Saved',args.out/'hog_svm.joblib')

if __name__=='__main__':
    main()
