# AgroGuard System Architecture

**AgroGuard** extends [ChinmoyDeb/mobilenetv2-plant-disease-detection](https://github.com/ChinmoyDeb/mobilenetv2-plant-disease-detection) from a single-notebook training prototype into a modular, leakage-audited, calibrated, explainable, CPU-optimized plant disease diagnostic system.

---

## 1. End-to-End Pipeline Overview

```
Raw Datasets (PlantVillage 38-class / PlantDoc 28-class)
        │
        ▼
[1. Data Audit & Leakage Prevention]  src/agroguard/data/
  - Canonical taxonomy mapping (28 PlantDoc <-> 38 PlantVillage)
  - SHA-256 exact & 64-bit dHash perceptual deduplication
  - Leakage-free stratified group 80/20 Train/Val split + held-out Test
        │
        ▼
[2. Matched Normalization & Augmentation]  src/agroguard/data/transforms.py
  - HF MobileNetV2 [-1, 1] normalization (mean=0.5, std=0.5) vs ImageNet baseline
  - Baseline vs field_robust augmentations (crop, affine, color jitter, blur, erasing)
        │
        ▼
[3. Progressive Transfer Learning]  src/agroguard/models/ & src/agroguard/training/
  - Pretrained PlantVillage MobileNetV2 backbone (16 inverted residual blocks + conv_1x1)
  - Custom 3-layer MLP head: 1280 -> 640 -> 320 -> 28 (Xavier init, Dropout p=0.1)
  - Frozen BatchNorm2d stabilization (eval mode on frozen layers)
  - Differential LRs (head vs unfrozen backbone), AdamW / SGD+Nesterov, Warmup+Cosine
        │
        ▼
[4. Reliability, Calibration & XAI]  src/agroguard/calibration/ & src/agroguard/xai/
  - Post-hoc Temperature Scaling (L-BFGS NLL minimization on validation logits)
  - Dual-gate uncertainty abstention (calibrated confidence + normalized Shannon entropy)
  - Grad-CAM spatial attribution on conv_1x1 + deletion faithfulness & center/border diagnostics
  - Deterministic visual corruption evaluation (blur, brightness, Gaussian noise)
        │
        ▼
[5. Edge Optimization]  src/agroguard/optimization/quantize.py
  - FP32 ONNX export (opset 17)
  - PyTorch Dynamic INT8 (Linear), ONNX Dynamic INT8, ONNX Static QDQ INT8
        │
        ▼
[6. Serving & UI]  backend/app/ + frontend/
  - FastAPI REST API (/api/health, /api/model-info, /api/predict)
  - Image validation, calibrated Top-3 predictions, abstention status, Grad-CAM overlays
  - Responsive HTML/CSS/JS UI supporting file upload & WebRTC camera capture
```

---

## 2. Repository Structure

```text
.
├── backend/
│   └── app/
│       ├── main.py          # FastAPI app, lifespan model loader, static frontend mount
│       ├── schemas.py       # Pydantic response models (PredictResponse, HealthResponse, etc.)
│       └── service.py       # AgroGuardService: validation, calibration, abstention, Grad-CAM
├── frontend/
│   ├── index.html           # Responsive diagnostic UI (upload + camera + XAI + uncertainty)
│   ├── styles.css           # Styling and adaptive layout
│   └── app.js               # API integration, WebRTC camera capture, threshold slider
├── src/agroguard/
│   ├── data/
│   │   ├── taxonomy.py      # Canonical 28-class PlantDoc & 38-class PlantVillage mappings
│   │   ├── leakage.py       # SHA-256, 64-bit dHash, leakage audit, stratified group split
│   │   ├── datasets.py      # ManifestImageDataset, PlantVillageSubsetDataset, class weights
│   │   └── transforms.py    # Normalization presets, baseline/field_robust augs, corruptions
│   ├── models/
│   │   └── mobilenetv2.py   # Architecture builder, checkpoint loader, progressive unfreezing
│   ├── training/
│   │   └── trainer.py       # StageConfig, differential param groups, staged training loop
│   ├── evaluation/
│   │   └── metrics.py       # Accuracy, macro/weighted P/R/F1, NLL, confusion matrix plotter
│   ├── calibration/
│   │   └── temperature.py   # TemperatureScaler, ECE/MCE/Brier, risk-coverage, abstention
│   ├── xai/
│   │   └── gradcam.py       # GradCAM hooks on conv_1x1, overlays, deletion faithfulness
│   ├── optimization/
│   │   └── quantize.py      # PyTorch/ONNX FP32 & INT8 quantization and CPU benchmarking
│   └── utils/
│       └── reproducibility.py # Deterministic seeding, DataLoader generators, device resolver
├── scripts/
│   ├── audit_datasets.py         # Generates results/data_audit.json & plantdoc_splits.json
│   ├── eval_baselines.py         # Evaluates original checkpoint & PlantVillage zero-shot
│   ├── run_experiments.py        # Runs exp01-exp09, extra seeds, and cross-dataset PV eval
│   ├── eval_xai_and_reliability.py # Calibration, Grad-CAM study, corruption robustness
│   ├── optimize_and_benchmark.py # Exports ONNX/INT8 variants and measures CPU latency/size
│   └── plot_experiment_charts.py # Generates comparison figures in results/figures/
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_xai_calibration.py
│   └── test_backend_api.py
├── checkpoints/
│   └── agroguard_production/     # Production calibrated & optimized artifacts
├── results/                      # JSON metrics, split manifests, and figures
├── plantdoc_mobilenetv2.pth      # Preserved original baseline checkpoint (Chinmoy Deb)
├── plantdoc_transfer_learning.ipynb # Preserved original Colab notebook
├── pyproject.toml
└── requirements.txt
```

---

## 3. Core Architectural Decisions & Justification

### 3.1 Backbone & Classifier Preservation
- **Preserved**: `MobileNetV2ForImageClassification` (`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`) with the 3-layer MLP head (`1280 -> 640 -> 320 -> 28`, `ReLU`, `Dropout(p=0.1)`, Xavier uniform initialization) from `plantdoc_transfer_learning.ipynb`.
- **Added**: Offline architecture builder (`build_plantdoc_architecture`) in `src/agroguard/models/mobilenetv2.py` for zero-network inference/testing, and `build_differential_param_groups` so unfrozen backbone blocks can train at a lower learning rate (`backbone_lr`) than the randomly initialized MLP head (`head_lr`).

### 3.2 Fixing the Pretrained Normalization Mismatch
- The HuggingFace checkpoint `linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification` expects inputs scaled to `[-1, 1]` (`mean=(0.5, 0.5, 0.5)`, `std=(0.5, 0.5, 0.5)`).
- The original notebook applied ImageNet statistics (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`), introducing a systematic feature shift at initialization.
- `src/agroguard/data/transforms.py` parameterizes `norm_mode` (`"imagenet"` vs. `"hf_mobilenet_v2"`) so both the baseline reproduction and matched-normalization models can be compared under controlled conditions.

### 3.3 Leakage-Free Data Splitting & Class Imbalance Handling
- `src/agroguard/data/leakage.py` computes file SHA-256 digests and 64-bit perceptual difference hashes (`dHash`) across all PlantDoc images.
- Cross-split duplicates (`train` vs `test`) are removed from the training pool prior to splitting, and remaining near-duplicate clusters (`hamming_distance <= 4`) are grouped via union-find in `stratified_group_split` so visually similar images never straddle `train` and `val`.
- Because PlantDoc training counts span `1` to `142` samples per class, `compute_class_weights(..., power=0.5)` computes smoothed square-root inverse-frequency weights, and validation checkpoint selection optimizes **macro F1** (`selection_metric="macro_f1"`) rather than raw accuracy.

### 3.4 Uncertainty-Aware Inference & Grad-CAM Explainability
- **Calibration**: `TemperatureScaler` optimizes scalar `T` via L-BFGS on held-out validation logits to minimize negative log-likelihood (NLL) without changing argmax accuracy.
- **Abstention Gate**: `decide_abstention` flags an image as `"uncertain"` (`prediction=None`) whenever `max_prob < confidence_threshold` (default `0.45`) OR `normalized_entropy > entropy_threshold` (default `0.72`), surfacing actionable retake/agronomist guidance alongside Top-3 calibrated probabilities.
- **Grad-CAM**: `GradCAM` attaches forward and full-backward hooks to `model.mobilenet_v2.conv_1x1` (the final `7x7x1280` spatial feature map before global average pooling) to produce a `224x224` jet overlay, standalone heatmap, and `center_to_border_ratio` diagnostic.

### 3.5 Backend API & Frontend Design
- **FastAPI Backend (`backend/app/`)**:
  - `GET /api/health` — Model load state, device, source experiment, class count.
  - `GET /api/model-info` — Backbone metadata, normalization mode, fitted temperature `T`, default thresholds, and 28 class labels.
  - `POST /api/predict` — Accepts multipart image upload with optional `confidence_threshold`, `entropy_threshold`, and `include_gradcam` query params. `validate_and_decode_image` enforces non-empty files, `<= 10 MB` upload size, allowed formats (`JPEG`, `PNG`, `WEBP`), EXIF orientation transpose, minimum `32x32` dimensions, and `<= 25M` pixels, returning structured HTTP `400`/`413`/`415` JSON errors (`{"error": ..., "detail": ...}`).
- **Frontend (`frontend/`)**:
  - Vanilla HTML/CSS/JS served directly by FastAPI at `/` (`/static/*`), requiring no Node build step.
  - Supports drag-and-drop/file upload and live WebRTC camera capture, adjustable confidence threshold slider, visual tabs (`Grad-CAM Overlay`, `Original Leaf`, `Raw Heatmap`), uncertainty/abstention banner, Top-3 probability bars, and latency breakdown.
