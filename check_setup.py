"""Step 0: check that this computer is ready for the DPR-Stego experiments.

Run it in the VS Code terminal, with the .venv activated:

    python check_setup.py

Every line starts with OK, WARN or FAIL. A FAIL line says how to fix it.
"""
import importlib
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
COCO_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
problems, notes = [], []


def ok(msg):
    print(f"  OK    {msg}")


def warn(msg, fix):
    print(f"  WARN  {msg}\n        -> {fix}")
    notes.append(msg)


def fail(msg, fix):
    print(f"  FAIL  {msg}\n        -> {fix}")
    problems.append(msg)


print("DPR-Stego setup check\n")

# 1. Python and the virtual environment ----------------------------------------
print("Python")
v = sys.version_info
if v >= (3, 11):
    ok(f"Python {platform.python_version()} at {sys.executable}")
elif v >= (3, 10):
    warn(f"Python {platform.python_version()}: the newest PyTorch versions need Python 3.11 or newer",
         "If pip cannot find a CUDA build of PyTorch, install Python 3.12 and recreate the .venv.")
else:
    fail(f"Python {platform.python_version()} is too old",
         "Install Python 3.12 from python.org, recreate the .venv and reinstall the packages (README steps 2-5).")
if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
    ok("a virtual environment is active")
else:
    warn("no virtual environment is active",
         "Activate .venv (README step 3) and select it in VS Code: Ctrl+Shift+P > Python: Select Interpreter.")

# 2. NVIDIA driver --------------------------------------------------------------
print("\nNVIDIA driver")
smi = shutil.which("nvidia-smi")
if smi:
    try:
        out = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        ok(f"nvidia-smi: {out.stdout.strip() or out.stderr.strip()}")
    except Exception as err:
        warn(f"nvidia-smi did not run: {err}", "Reinstall or update the NVIDIA driver from nvidia.com.")
else:
    warn("nvidia-smi was not found", "Install the NVIDIA driver for your GPU from nvidia.com, then restart.")

# 3. PyTorch and the GPU --------------------------------------------------------
print("\nPyTorch and GPU")
try:
    import torch
except ImportError:
    torch = None
    fail("PyTorch is not installed in this Python environment",
         "Activate .venv, then install PyTorch with the CUDA command from https://pytorch.org/get-started/locally/ "
         "(README step 4).")

if torch is not None:
    if torch.version.cuda is None:
        fail(f"PyTorch {torch.__version__} is the CPU-only build",
             "Run: pip uninstall -y torch torchvision torchaudio   then reinstall with the CUDA command "
             "from https://pytorch.org/get-started/locally/ (README step 4).")
    elif not torch.cuda.is_available():
        fail(f"PyTorch {torch.__version__} is built for CUDA {torch.version.cuda} but cannot see a GPU",
             "Run nvidia-smi. If it fails, install or update the NVIDIA driver. If the 'CUDA Version' it shows "
             f"is lower than {torch.version.cuda}, update the driver or reinstall PyTorch for a lower CUDA version.")
    else:
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 1024 ** 3
        ok(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}; GPU {props.name}, {vram:.1f} GB, "
           f"compute capability {props.major}.{props.minor}")
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            a = torch.randn(2048, 2048, device="cuda")
            b = torch.randn(2048, 2048, device="cuda")
            c = a @ b  # warm-up
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(10):
                c = a @ b
            torch.cuda.synchronize()
            tflops = 10 * 2 * 2048 ** 3 / (time.time() - t0) / 1e12
            ref = a[:64].double().cpu() @ b.double().cpu()
            err = (c[:64].double().cpu() - ref).abs().max().item()
            if err < 1e-2:
                ok(f"the GPU computes correctly; 32-bit speed about {tflops:.1f} TFLOPS")
            else:
                fail(f"GPU and CPU results differ by {err:.1e}", "Update the NVIDIA driver and PyTorch.")
        except Exception as err:
            fail(f"GPU test failed: {err}", "Close programs that use the GPU and update the NVIDIA driver.")
        if vram >= 16:
            ok("GPU memory is enough for batch size 4 (chosen automatically)")
        elif vram >= 11:
            ok("GPU memory is enough for batch size 2 (chosen automatically)")
        elif vram >= 7.5:
            warn(f"only {vram:.1f} GB of GPU memory",
                 "The pilot will use batch size 1 and attention slicing automatically; close other GPU programs.")
        else:
            fail(f"only {vram:.1f} GB of GPU memory; 32-bit Stable Diffusion needs about 8 GB",
                 "Use a GPU with at least 8 GB, or Google Colab.")

# 4. Python packages ------------------------------------------------------------
print("\nPackages")
for module, name in [("diffusers", "diffusers"), ("transformers", "transformers"), ("accelerate", "accelerate"),
                     ("safetensors", "safetensors"), ("numpy", "numpy"), ("scipy", "scipy"),
                     ("pandas", "pandas"), ("matplotlib", "matplotlib"), ("PIL", "pillow"), ("tqdm", "tqdm"),
                     ("cryptography", "cryptography")]:
    try:
        m = importlib.import_module(module)
        ok(f"{name} {getattr(m, '__version__', '')}")
    except Exception:
        fail(f"{name} is missing", "Run: pip install -r requirements.txt")
try:
    importlib.import_module("ipykernel")
    ok("ipykernel (needed for Run Cell in VS Code)")
except Exception:
    warn("ipykernel is missing: Run Cell in VS Code will not work", "Run: pip install ipykernel")
if torch is not None:
    try:
        from dprstego import core, data, metrics, stego  # noqa: F401
        ok("the project code (dprstego) imports")
        try:
            stego.self_test(verbose=False)
            ok("the hiding scheme passes its self-test (encryption, noise mapping, codes)")
        except Exception as err:
            fail(f"the hiding scheme self-test failed: {err}", "Please report this message (open an issue in the repository).")
    except Exception as err:
        fail(f"the project code does not import: {err}", "Run this check from the DPR-Stego folder.")

# 5. Disk space -----------------------------------------------------------------
print("\nDisk space")
hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
probe = hf_home
while not probe.exists():
    probe = probe.parent
free_hf = shutil.disk_usage(probe).free / 1024 ** 3
if free_hf >= 8:
    ok(f"{free_hf:.0f} GB free for the model cache ({hf_home})")
else:
    fail(f"only {free_hf:.1f} GB free for the model cache ({hf_home}); the model needs about 6 GB",
         "Free space on that drive, or set the HF_HOME environment variable to a folder on a larger drive.")
free_proj = shutil.disk_usage(PROJECT_DIR).free / 1024 ** 3
if free_proj >= 2:
    ok(f"{free_proj:.0f} GB free for data and results ({PROJECT_DIR})")
else:
    fail(f"only {free_proj:.1f} GB free in {PROJECT_DIR}", "Free at least 2 GB on this drive.")

# 6. Internet (only needed for the first downloads) -----------------------------
print("\nInternet")
targets = [("Hugging Face (model download)", "https://huggingface.co")]
if not (PROJECT_DIR / "data" / "coco" / "captions_val2017.json").exists():
    targets.append(("MS-COCO (captions download)", COCO_ZIP_URL))
else:
    ok("MS-COCO captions already downloaded")
for label, url in targets:
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=15)
        ok(f"{label} is reachable")
    except Exception as err:
        warn(f"{label} is not reachable: {err}",
             "Check the internet connection or proxy. Downloads happen only once.")

# Summary -----------------------------------------------------------------------
print()
if problems:
    print(f"{len(problems)} problem(s) to fix before running phase2_pilot.py:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("All required checks passed. You can run phase2_pilot.py." +
      (f" ({len(notes)} warning(s) above.)" if notes else ""))
