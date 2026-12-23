
# UDOS: Building Instance Segmentation for Dense Urban Settlements (Code for AAAI 2026)

This repository implements our paper titled **Building Instance Segmentation for Dense Urban Settlements ** 
---

## Codebase Structure

```
buildseg/
├── configs/               # YAML config files for training
├── data/                  # Dataset loader and graph builder
├── inference/             # Run end-to-end test pipeline
├── models/                # Point predictor, SAM wrapper, GNN refiner
├── train/                 # GNN training script
├── utils/                 # Geometry utils, coco saving, visualization
├── weights/               # Pretrained .pth files go here (links given below)
├── requirements.txt       
└── README.md
```

---

##  Setup Instructions

### 1. Clone the Repo

```bash
git clone https://github.com/adnan0819/udos.git 
cd udos
```

### 2. Create Environment with Conda

```bash
conda create -n udos python=3.11 -y
conda activate udos
```

### 3. Install Dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
pip install -r requirements.txt
```

---

## Pretrained Weights

Place your weights in a folder called `weights/`:

```
weights/
├── point_predictor.pth          # Pretrained ResNet-based point regressor
├── sam_vit_h_4b8939.pth         # Download from Meta's repo
└── gnn_refiner.pth              # Optional GNN .pth for inference
```

Download the SAM2 checkpoint (sam_vit_h_4b8939.pth) from Meta's Github repository
Download our pretrained point_predictor.pth from [HERE](https://www.dropbox.com/scl/fi/zoid3ze2kmvshrm8vz4hd/point_predictor.pth?rlkey=fxfuqqr7sd4h9bffz0q0bagy9&st=dkc0f7tw&dl=0)

---

## Dataset Format

Each split (`train`, `val`, `test`) should contain an `images/` and `masks/` folder.

```
datasets/myset/
├── train/
│   ├── images/
│   │   ├── 001.jpg
│   └── masks/
│       ├── 001_mask.png
├── val/
│   └── ...
└── test/
    └── ...
```

---

##  Run Inference

Run the full SAM2 + GNN pipeline :

```bash
python inference/run_pipeline.py \
  --data-root datasets/udos/test \
  --out-dir runs/udos_test \
  --point-weights weights/point_predictor.pth \
  --sam-ckpt weights/sam_vit_h_4b8939.pth \
  --gnn-weights weights/gnn_refiner.pth
```

Outputs include:
- Refined COCO-style polygons in JSON
- Optional overlays and intermediate masks

---

## Train the GNN

### 1. Configuration

Edit or review your YAML config:

```yaml
# configs/default.yaml
model:
  hidden_dim: 128
  num_gine_layers: 2
  use_aux_patch: false

train:
  epochs: 100
  lr: 0.0001
  batch_size: 1

graph:
  radius: 80
  overlap_tol: 0.1
  patch_size: 27
```

### 2. Run Training

```bash
python train/train_gnn.py \
  --config configs/default.yaml \
  --data-root datasets/myset
```

Optionally, specify a pretrained GNN checkpoint inside your YAML:
```yaml
pretrained_gnn: weights/gnn_refiner.pth
```
---

## Example Workflow

1. Organize your dataset as:
   ```
   datasets/udos/train/images/
   datasets/udos/train/masks/
   datasets/udos/val/images/
   ...
   ```

2. Run:
   ```bash
   python train/train_gnn.py --data-root datasets/udos
   ```

3. Test:
   ```bash
   python inference/run_pipeline.py --data-root datasets/udos/test ...
   ```

---

## Requirements Summary

Installable via:

```bash
pip install -r requirements.txt
```



---

## Output Format

- Refined polygons are saved as COCO-format JSONs:
  ```
  runs/udos/001_pred.json
  ```
- Optional overlay images:
  ```
  runs/udos/overlay_polygon.jpg
  ```

---

## Model Overview

- `PointPredictor` (ResNet18): predicts rough building centers.
- `SAMWrapper`: generates polygons from those centers using SAM.
- `build_graph`: converts polygons into nodes + edges.
- `GNNRefiner`: GINConv layers refine orientation, bbox, and geometry.

Each node predicts:
- x, y (center)
- width, height
- angle
- shape_id, shape_type, valid_flag

Edge features include:
- distance
- parallelism
- consistency 
- overlap 
