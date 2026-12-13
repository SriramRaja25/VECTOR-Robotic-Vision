"""Split raw labeled images by capture SESSION, not image (reduces leakage)."""
import argparse
from pathlib import Path
import random
import shutil
from .common import CLASSES

SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp'}

def create_split(raw=Path('data/raw'), out=Path('data/split'), seed=42):
    if out.exists() and any(out.rglob('*.*')):
        raise RuntimeError(f'{out} is not empty. Rename/remove it explicitly before re-splitting.')
    rng = random.Random(seed)
    manifest = []
    for label in CLASSES:
        parent = raw / label
        if not parent.exists():
            raise FileNotFoundError(f'Missing class folder: {parent}')
        sessions = [p for p in parent.iterdir()
                    if p.is_dir() and any(x.suffix.lower() in SUFFIXES for x in p.iterdir())]
        if len(sessions) < 5:
            raise ValueError(f'{label} needs >=5 separately captured sessions; found {len(sessions)}. '
                             'Using random frame splits would inflate test accuracy.')
        rng.shuffle(sessions)
        n = len(sessions)
        n_val, n_test = max(1, round(n*0.2)), max(1, round(n*0.2))
        plan = [('train', sessions[:n-n_val-n_test]),
                ('val', sessions[n-n_val-n_test:n-n_test]),
                ('test', sessions[n-n_test:])]
        for split_name, group in plan:
            for session in group:
                images = [p for p in sorted(session.iterdir()) if p.suffix.lower() in SUFFIXES]
                for p in images:
                    target = out / split_name / label / f'{session.name}__{p.name}'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, target)
                manifest.append((label, session.name, split_name, len(images)))
    out.mkdir(parents=True, exist_ok=True)
    with (out/'session_manifest.csv').open('w',encoding='utf-8') as f:
        f.write('class,session,split,num_images\n')
        for parts in manifest:
            f.write(','.join(map(str,parts))+'\n')
    for split_name in ('train','val','test'):
        print(split_name, {label: len(list((out/split_name/label).iterdir())) for label in CLASSES})
    print('Session-based split created:',out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,default=Path('data/raw'))
    parser.add_argument('--out',type=Path,default=Path('data/split'))
    parser.add_argument('--seed',type=int,default=42)
    opts=parser.parse_args()
    create_split(opts.raw,opts.out,opts.seed)
