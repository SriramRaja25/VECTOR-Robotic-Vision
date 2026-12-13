"""Read-only environment summary for the VECTOR project; no network or file writes."""
from __future__ import annotations

import importlib.metadata
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
print("VECTOR development environment check")
print("=" * 36)
print("Python:", sys.version.split()[0])
print("Python executable:", sys.executable)
print("Operating system:", platform.platform())
print("Architecture:", platform.machine())
print("Project directory:", ROOT)
try:
    total, used, free = shutil.disk_usage(ROOT)
    print("Disk free:", round(free / (1024**3), 1), "GiB")
except OSError as exc:
    print("Disk check unavailable:", exc)

for package in ("torch", "torchvision", "numpy", "pillow", "scikit-learn", "opencv-python", "matplotlib"):
    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        version = "not installed"
    print(f"{package}: {version}")

try:
    import torch
    print("PyTorch CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("PyTorch CUDA test skipped:", type(exc).__name__, str(exc))

print("\nNo files changed. Share this output to pick the correct next setup step.")
