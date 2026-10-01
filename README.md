# cmfd-detection-and-localization
Deep learning model for image forgery detection


# Copy-Move Forgery Localization

A deep learning pipeline for pixel-level localization of copy-move forgery in digital images. The model combines a multi-scale backbone, a structural-discrepancy branch, a spectral-attention branch, and a region-matching branch, fused through an attention-gated decoder.

## How It Works

A pretrained DenseNet121 backbone feeds the pipeline, with feature maps pulled from three separate depths in one pass rather than relying on just the final layer. The deepest map carries broad semantic context; two shallower, native-resolution maps retain finer spatial and texture detail that later stages depend on.

Three branches process these features in parallel:

- **Discrepancy branch** — Dilated convolutions at several rates probe the deep features for mismatches between how a region responds at different receptive-field sizes, a cue that tends to surface when a region has been duplicated and warped.
- **Spectral branch** — An FFT-based attention mechanism runs independently on each of the two shallower feature maps, picking up on frequency-domain traces (compression, noise, blur) that would otherwise be lost if everything were routed through the deepest, most downsampled layer.
- **Matching branch** — A self-similarity computation scores every spatial location against every other location in the feature map, surfacing pairs that closely resemble one another — a direct signal for duplicated content, independent of the discrepancy cues above.

Outputs from the three branches are merged and passed to a decoder that upsamples back to full resolution. An attention gate filters the finest-resolution skip connection before it reaches the decoder, letting through boundary-relevant detail while suppressing background noise. A composite loss (region overlap, boundary alignment, and class-balanced classification terms) drives training.

## Repository Structure
tensorflow>=2.10
numpy
opencv-python
pandas
openpyxl


```
src/
  feature_extraction.py   # Multi-depth backbone feature extraction
  train.py                 # Model definition + training (supports ablation configs)
  evaluate.py               # Native-resolution evaluation across all configs
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. **Extract features** from your dataset:
   ```bash
   python src/feature_extraction.py
   ```
   (edit the dataset paths at the top of the script before running)

2. **Train** a model configuration:
   ```python
   from src.train import run_in_notebook
   run_in_notebook("full_model", epochs=100, batch_size=4)
   ```
   Available configs: `baseline`, `cscdm_only`, `cscdm_spectral`, `cscdm_corr`, `full_model`, or `ALL` to run every config sequentially.

3. **Evaluate** trained models on a held-out test set:
   ```bash
   python src/evaluate.py
   ```
   Produces per-image and aggregate metrics (Precision, Recall, F1, IoU, MCC) at native image resolution.

## Requirements

See `requirements.txt`.

