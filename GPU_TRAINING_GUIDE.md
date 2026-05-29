# GPU Training Guide — Angelina Braille Reader

This guide covers everything needed to retrain the model on an NVIDIA GPU to improve accuracy.

---

## What Was Improved

| Change | Detail |
|---|---|
| Input resolution | 416×416 → **768×768** (matches inference size — biggest single gain) |
| Training data | DSBI only → **DSBI + AngelinaDataset** (~400 images total) |
| Anchor scales | 1 scale → **3 scales** [0.75, 1.0, 1.25] per anchor |
| Augmentation | Added **Perspective, RandomShadow, GaussNoise** for real-world photos |
| Image range | 810–890px → **512–1536px** (handles all zoom levels) |
| Regularisation | Added **weight_decay=1e-4** |

---

## Requirements

- NVIDIA GPU with **≥6 GB VRAM** (e.g. RTX 3060, V100, A10, T4)
- CUDA 11.8 or 12.x
- Python 3.9–3.11 (Python 3.14 has compatibility issues with some packages)
- ~15 GB free disk space (datasets + model checkpoints)

> **Cloud options:** Google Colab (free T4), RunPod, vast.ai, Lambda Labs, Paperspace

---

## Step 1 — Clone the Repository

```bash
git clone --recursive https://github.com/<your-fork>/AngelinaReader.git
cd AngelinaReader
```

If you already have the repo, just make sure submodules are initialised:

```bash
git submodule update --init --recursive
```

---

## Step 2 — Set Up Python Environment

```bash
# Create a fresh conda or venv environment
conda create -n braille python=3.10 -y
conda activate braille

# Or with venv:
python3.10 -m venv venv && source venv/bin/activate
```

---

## Step 3 — Install PyTorch with CUDA

Pick the command that matches your CUDA version:

**CUDA 11.8**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**CUDA 12.4**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Verify GPU is visible:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

---

## Step 4 — Install All Other Dependencies

```bash
pip install albumentations python-Levenshtein pytorch-ignite tensorboard pillow opencv-python-headless

# ovotools (not on PyPI — install from source)
git clone --depth=1 https://github.com/IlyaOvodov/OvoTools.git ovotools_src
pip install -e ovotools_src/

# liblouis (Braille text translation)
# Linux:
sudo apt-get install -y liblouis-dev python3-louis
# or:
pip install louis
```

---

## Step 5 — Download the Datasets

Run this once from the project root:

```bash
# DSBI — primary Braille detection dataset
git clone --depth=1 https://github.com/yeluo1994/DSBI.git DSBI

# AngelinaDataset — 290 additional annotated pages (same author, LabelMe JSON format)
git clone --depth=1 https://github.com/IlyaOvodov/AngelinaDataset.git AngelinaDataset
```

Then generate the train/val/test split list files:

```bash
python scripts/build_data_lists.py
```

Or manually (if the script isn't present):

```bash
# DSBI split
find DSBI/data -name "*.txt" | while read ann; do
    base="${ann%.txt}"
    for ext in jpg jpeg png; do
        [ -f "${base}.${ext}" ] && echo "${base}.${ext}" && break
    done
done | sed 's|DSBI/data/||' | sort > /tmp/dsbi_all.txt

total=$(wc -l < /tmp/dsbi_all.txt)
head -n $((total * 80 / 100)) /tmp/dsbi_all.txt > DSBI/data/train_li2.txt
sed -n "$((total * 80 / 100 + 1)),$((total * 90 / 100))p" /tmp/dsbi_all.txt > DSBI/data/val_li2.txt
tail -n +$((total * 90 / 100 + 1)) /tmp/dsbi_all.txt > DSBI/data/test_li2.txt

# AngelinaDataset split
find AngelinaDataset/books -name "*.jpg" | while read img; do
    [ -f "${img%.jpg}.json" ] && echo "$img"
done | sed 's|AngelinaDataset/||' | sort > /tmp/ang_books.txt

total=$(wc -l < /tmp/ang_books.txt)
head -n $((total * 90 / 100)) /tmp/ang_books.txt > AngelinaDataset/train_books.txt
tail -n +$((total * 90 / 100 + 1)) /tmp/ang_books.txt > AngelinaDataset/val_books.txt

find AngelinaDataset/handwritten -name "*.jpg" | \
    while read img; do [ -f "${img%.jpg}.json" ] && echo "$img"; done | \
    sed 's|AngelinaDataset/||' > AngelinaDataset/train_handwritten.txt
```

---

## Step 6 — Configure for Your GPU

Edit `model/params.py` — change **one line**:

```python
settings = AttrDict(
    max_epochs = 100000,
    tensorboard_port = 6006,
    device = 'cuda:0',       # <-- change this (was 'mps' for Apple Silicon)
    findLR = False,
    can_overwrite = True,
)
```

### Batch size by VRAM

| GPU VRAM | Recommended `batch_size` |
|---|---|
| 6 GB (RTX 3060, T4) | 4 |
| 8 GB (RTX 3070) | 6 |
| 12 GB (RTX 3080) | 8 |
| 16 GB (V100, A100 40G) | 12 |
| 24 GB+ (A10, A100 80G) | 16–24 |

Change `batch_size` in `model/params.py`:

```python
data = AttrDict(
    batch_size = 8,   # adjust to your GPU
    ...
)
```

Also update `clr.warmup_iters` and `clr.period_iters` if you change batch_size.
The formula is: `batches_per_epoch = total_images / batch_size`

```python
# Example for batch_size=8 (~400 images → ~50 batches/epoch)
clr = AttrDict(
    warmup_iters = 750,    # ~15 epochs × 50 batches
    period_iters = 20000,  # ~400 epochs × 50 batches
    ...
)
```

---

## Step 7 — Start Training

```bash
# From the project root
PYTHONPATH=$(pwd) python model/train.py
```

Or redirect logs to a file and run in background:

```bash
PYTHONPATH=$(pwd) nohup python model/train.py > training.log 2>&1 &
echo "PID: $!"
```

Expected output after startup:
```
data loaded. train:107 batches
             val_dsbi:6 batches
             val_angelina:6 batches
             test:6 batches
tensorboard --host 127.0.0.1 --logdir .../NN_results/improved_v1_.../tb_log --port 6006
Epoch[1] Complete. Time taken: 00:02:15
...
```

---

## Step 8 — Monitor Training with TensorBoard

```bash
# Copy the exact tensorboard command printed at startup, e.g.:
tensorboard --host 127.0.0.1 --logdir NN_results/improved_v1_<hash>/tb_log --port 6006
```

Then open [http://localhost:6006](http://localhost:6006) in your browser.

Key metrics to watch:
- `train:loss` — should decrease from ~0.5 to ~0.1 over thousands of epochs
- `val_dsbi:loss` / `val_angelina:loss` — should track train loss (if diverging, overfitting)
- `val:precision` / `val:recall` / `val:f1` — the actual accuracy metrics (evaluated every 100 epochs)

---

## Step 9 — Use the Trained Model

Model checkpoints are saved automatically at the end of each CLR cycle in:
```
NN_results/improved_v1_<hash>/models/clr.001.t7
NN_results/improved_v1_<hash>/models/clr.002.t7
...
```

The best model (by `val:loss`) is saved as:
```
NN_results/improved_v1_<hash>/models/best_model.t7
```

To use for inference, copy to `weights/`:
```bash
cp NN_results/improved_v1_<hash>/models/best_model.t7 weights/model.t7
cp NN_results/improved_v1_<hash>/param.txt weights/param.txt
```

Then run normally:
```bash
python run_local.py path/to/braille_image.jpg
```

---

## Troubleshooting

### CUDA out of memory
```
RuntimeError: CUDA out of memory
```
Reduce `batch_size` in `model/params.py` by half and restart.

### Module not found errors
```bash
# Make sure PYTHONPATH includes the project root
export PYTHONPATH=/path/to/hack
python model/train.py
```

### albumentations API errors (version ≥ 1.0)
The code has been patched for albumentations 2.x. If you install an older version (0.4.x as in requirements.txt), revert these changes in `data_utils/data.py`:
- `T.ImageCompression(quality_range=(30,100))` → `T.JpegCompression(quality_lower=30, quality_upper=100)`
- `albu_f.resize(img, target_shape=(h,w), ...)` → `albu_f.resize(img, height=h, width=w, ...)`
- `import albumentations as T` → `import albumentations.augmentations.transforms as T`

### Training loss is NaN
This usually means the learning rate is too high. Set `max_lr = 1e-4` in params and restart.

### louis module not found (Braille translation)
```bash
# Ubuntu/Debian
sudo apt-get install -y liblouis-dev && pip install louis

# macOS
brew install liblouis
```

---

## Expected Training Time

| Hardware | Time per epoch | Time to 1 CLR cycle (~400 epochs) |
|---|---|---|
| RTX 3060 (6 GB) | ~45 sec | ~5 hours |
| RTX 3080 (10 GB) | ~25 sec | ~3 hours |
| V100 (16 GB) | ~15 sec | ~1.7 hours |
| A100 (40 GB) | ~8 sec | ~55 min |
| T4 (Google Colab) | ~35 sec | ~4 hours |

The model generally reaches good accuracy after **2–4 CLR cycles** (800–1600 epochs).

---

## Google Colab Quick Start

```python
# Cell 1 — clone and setup
!git clone --recursive https://github.com/<your-fork>/AngelinaReader.git
%cd AngelinaReader
!pip install albumentations python-Levenshtein pytorch-ignite tensorboard
!git clone --depth=1 https://github.com/IlyaOvodov/OvoTools.git ovotools_src
!pip install -e ovotools_src/
!git clone --depth=1 https://github.com/yeluo1994/DSBI.git DSBI
!git clone --depth=1 https://github.com/IlyaOvodov/AngelinaDataset.git AngelinaDataset
!apt-get install -y liblouis-dev && pip install louis

# Cell 2 — build data lists (run the bash commands from Step 5 above)

# Cell 3 — edit device in params.py to 'cuda:0', then train
import subprocess
result = subprocess.Popen(
    ['python', 'model/train.py'],
    env={**os.environ, 'PYTHONPATH': '/content/AngelinaReader'},
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT
)
for line in result.stdout:
    print(line.decode(), end='')
```
