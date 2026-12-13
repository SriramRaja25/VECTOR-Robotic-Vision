"""Simple end-to-end (file read + preprocessing + inference) latency comparison.
Run after both models trained; times on a small subset of held-out test images.
"""
import argparse
import json
from pathlib import Path
import time
import statistics
import joblib
import numpy as np
import torch
from PIL import Image
from .common import CLASSES, load_cnn, preprocessing
from .baseline import hog_features


def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/split/test'))
    parser.add_argument('--out',type=Path,default=Path('experiments'))
    parser.add_argument('--max-images',type=int,default=60)
    args=parser.parse_args()
    
    test_dir = args.data / "test"

    paths = []
    for cls in CLASSES:
        paths.extend(sorted((test_dir / cls).glob("*.jpg")))
        paths.extend(sorted((test_dir / cls).glob("*.png")))

    if not paths:
        raise RuntimeError(f"No test images found in {test_dir}")
    paths=paths[:args.max_images]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    cnn = load_cnn(Path("experiments/cnn/best_cnn.pt"), device)
    classic = joblib.load(
        Path("experiments/baseline/hog_svm.joblib")
    )["model"]
    transform=preprocessing(False)
    cnn_times=[]; baseline_times=[]
    # Warmup model and GPU, do not include warmup time
    with Image.open(paths[0]) as img:
        sample=transform(img.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        for _ in range(3): cnn(sample)
    sync(device)
    for p in paths:
        t0=time.perf_counter()
        with Image.open(p) as im:
            tensor=transform(im.convert('RGB')).unsqueeze(0).to(device)
        with torch.inference_mode():
            _=cnn(tensor)
        sync(device)
        cnn_times.append((time.perf_counter()-t0)*1000)
        t0=time.perf_counter()
        features=hog_features(p)
        _=classic.predict(features.reshape(1,-1))
        baseline_times.append((time.perf_counter()-t0)*1000)
    result={
        'unit':'milliseconds', 'includes':'disk image load, preprocessing and inference',
        'model_hardware':{'cnn':str(device),'baseline':'CPU'},
        'samples':len(paths),
        'cnn_median_ms':statistics.median(cnn_times),
        'baseline_median_ms':statistics.median(baseline_times),
        'cnn_p90_ms':float(np.percentile(cnn_times,90)),
        'baseline_p90_ms':float(np.percentile(baseline_times,90)),
    }
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'latency.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    print('CAUTION: CNN may use GPU while HOG-SVM uses CPU; describe that difference in your report.')

if __name__=='__main__':
    main()
