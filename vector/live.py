"""Run model prediction from laptop webcam: ONE centered object in green square."""
import argparse
from pathlib import Path
import cv2
import torch
from PIL import Image
from .common import CLASSES, load_cnn, preprocessing


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,default=Path('experiments/best_cnn.pt'))
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--threshold',type=float,default=0.60,
                        help='Low-confidence display threshold; NOT calibrated reliability.')
    args=parser.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_cnn(args.checkpoint,device)
    transform=preprocessing(training=False)
    camera=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
    if not camera.isOpened(): raise RuntimeError('Webcam unavailable')
    prediction='Starting model...'
    count=0
    try:
        while True:
            ok,frame=camera.read()
            if not ok: break
            h,w=frame.shape[:2]; side=int(min(h,w)*0.72)
            left=(w-side)//2; top=(h-side)//2
            crop=frame[top:top+side,left:left+side]
            if count % 5==0:
                image=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
                inp=transform(image).unsqueeze(0).to(device)
                with torch.inference_mode():
                    probs=torch.softmax(model(inp),dim=1)[0]
                score,idx=probs.max(0)
                prediction=(f'{CLASSES[idx.item()]}: {score.item():.0%} (model score)'
                            if score.item()>=args.threshold else 'Uncertain / not a recognized class')
            count+=1
            cv2.rectangle(frame,(left,top),(left+side,top+side),(0,255,0),2)
            cv2.putText(frame,'VECTOR | centered object | Q to quit',(12,28),
                        cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
            cv2.putText(frame,prediction,(12,56),cv2.FONT_HERSHEY_SIMPLEX,.58,(0,255,0),2)
            cv2.imshow('VECTOR Live Classification',frame)
            if cv2.waitKey(1)&0xFF in (ord('q'),27): break
    finally:
        camera.release();cv2.destroyAllWindows()

if __name__=='__main__':
    main()
