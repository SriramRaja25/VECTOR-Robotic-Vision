# VECTOR — Clean Windows 11 Setup (November 2026)

## Step 1: Make sure Windows and drives are ready
- Run Windows Update and confirm Wi-Fi and Device Manager are working.
- Download missing OEM drivers from HP Support for your *exact* model.
- Confirm the NVIDIA GPU driver using `nvidia-smi` (do not assume it survived formatting).
- Check drive free space and drive health before installing large packages. A Windows format does not fix a failing SSD.

```powershell
Get-Volume | Where-Object DriveLetter | Select-Object DriveLetter, FileSystemLabel, HealthStatus, @{Name="FreeGB";Expression={[math]::Round($_.SizeRemaining/1GB,1)}}
Get-PhysicalDisk | Select-Object FriendlyName, HealthStatus, OperationalStatus, @{Name="SizeGB";Expression={[math]::Round($_.Size/1GB,1)}}
nvidia-smi
```

## Step 2: Install development software
- Python 3.12 (64-bit) from https://www.python.org/downloads/windows/ (or another version supported by your chosen PyTorch build)
- VS Code from https://code.visualstudio.com/download (install the Python and Pylance extensions)
- Git from https://git-scm.com/downloads/win

Verify in PowerShell:
```powershell
py -0p
python --version
git --version
nvidia-smi
```

## Step 3: Extract and open VECTOR
Extract this ZIP to a **healthy disk**, e.g. `E:\EngineeringProjects\VECTOR_Fresh_Start` if E: exists, is healthy, and has enough free space. Open the inner project folder in VS Code (File > Open Folder).

## Step 4: Create the virtual environment
Run from the project root in the VS Code PowerShell terminal:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe tools\environment_check.py
```
If Python 3.12 is not installed, either install it or adjust the version to a supported Python interpreter.

## Step 5: Install base packages
```powershell
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements-base.txt
```

## Step 6: Choose CUDA-enabled PyTorch
Go to https://pytorch.org/get-started/locally/ and choose **Stable > Windows > Pip > Python > supported CUDA** for your GPU and driver. Copy the *current* installer command; substitute the virtual-environment interpreter, i.e. replace `pip` with `.\.venv\Scripts\python.exe -m pip`. Do not infer the exact PyTorch build from `nvidia-smi` alone; you do not need a standalone CUDA Toolkit for standard PyTorch wheels.

Test:
```powershell
.\.venv\Scripts\python.exe -c "import torch; print('torch',torch.__version__); print('cuda',torch.cuda.is_available()); print('gpu',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Instructor approval checkpoint
Before **graded implementation**, discuss `docs/proposal.md` and `docs/experiment_plan.md` with Dr. Bai; obtain feasibility approval and align with the detailed Canvas rubric. Disclose the prior ASTRA/SENTINEL code separately from new VECTOR model work.

## After approval
1. Finalize dataset/class definition and clean train/validation/test splits.
2. Compare HOG+SVM against a lightweight CNN.
3. Evaluate classification accuracy, macro F1, confusion matrix, latency and error examples.
4. Add minimal SENTINEL text interface for model output. The rover camera and voice are optional.
5. Submit reproducible GitHub code, a 4–6-page double-column report and a 3-minute video by December 13, 2026.
