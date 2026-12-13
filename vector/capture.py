"""Collect raw images manually using the laptop camera. No model training here.
Run: python -m vector.capture --label bottle --session bottle_a
Press S to save each image, Q to quit.
"""
import argparse
from datetime import datetime
from pathlib import Path
import cv2
from .common import CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', choices=CLASSES, required=True)
    parser.add_argument('--session', required=True,
                        help='Unique session e.g. bottle_day1_desk; avoid spaces or /')
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    if not args.session.replace('_','').replace('-','').isalnum():
        raise ValueError('Use only letters, numbers, hyphens and underscores for session')
    dest = Path('data/raw') / args.label / args.session
    dest.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError('Camera did not open. Close other camera apps and check Windows privacy settings.')
    count = 0
    print(f'Saving images to {dest}. S = save, Q = quit.')
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print('Camera failed to return a frame.')
                break
            h, w = frame.shape[:2]
            side = int(min(h, w) * 0.72)
            left = (w - side)//2
            top = (h - side)//2
            frame_cropped = frame[top:top+side, left:left+side]
            display = frame.copy()
            cv2.rectangle(display, (left,top), (left+side,top+side), (0,255,0), 2)
            cv2.putText(display, f'{args.label} / {args.session} | S:save Q:quit | saved:{count}',
                        (12,30), cv2.FONT_HERSHEY_SIMPLEX, .56, (0,255,0), 2)
            cv2.imshow('VECTOR data collection', display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                filename = dest / f'{stamp}.jpg'
                if cv2.imwrite(str(filename), frame_cropped):
                    count += 1
                    print('Saved', filename)
            elif key == ord('q') or key == 27:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f'Finished. Saved {count} images. Use different objects/lighting/backgrounds in OTHER sessions.')

if __name__ == '__main__':
    main()
