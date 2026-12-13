"""Only a setup check; does not train anything."""
import sys
import cv2
import sklearn
import torchvision
import torch
from pathlib import Path
print('Python',sys.version.split()[0])
print('PyTorch',torch.__version__,'Torchvision',torchvision.__version__)
print('OpenCV',cv2.__version__,'Scikit-learn',sklearn.__version__)
print('CUDA available:',torch.cuda.is_available())
if torch.cuda.is_available(): print('GPU:',torch.cuda.get_device_name(0))
print('Project cwd:',Path.cwd())
print('VECTOR prerequisites available.')
