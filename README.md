# Vision-Transformer-patch-camelyon
Trained a ViT from scratch using patch-camelyon dataset
# Vision Transformer from Scratch for Histopathology Tumor Classification

A Vision Transformer implemented from scratch in PyTorch (no `timm`, no pretrained weights, no library ViT) and trained on the full [PatchCamelyon (PCam)](https://github.com/basveeling/pcam) dataset to detect metastatic tissue in lymph node histopathology patches.

| Split | Accuracy | ROC-AUC |
|---|---|---|
| Validation | 82.71% | 0.9229 |
| Test | 81.01% | 0.9124 |

## Dataset

PCam contains 327,680 RGB patches (96×96) extracted from lymph node sections of the CAMELYON16 challenge. Each patch has a binary label: 1 if the **center 32×32 region** contains tumor tissue, else 0.

| Split | Patches | Fraction tumor |
|---|---|---|
| Train | 262,144 | 0.5000 |
| Valid | 32,768 | 0.4995 |
| Test | 32,768 | 0.4998 |

Before training I checked the data directly:
- Shapes and dtypes of all splits (`uint8` images, labels stored as `(N,1,1,1)` and squeezed to `(N,)`).
- Class balance on every split (above). The classes are balanced, so no class weighting was used.
- The center-32×32 labeling rule, by overlaying the provided pixel-level tumor masks on 8 patches: every positive patch had tumor pixels inside the center box, and the negatives had none.

## Model

A ViT-Tiny-scale encoder, about 5.4M parameters:

| Setting | Value |
|---|---|
| Input | 64×64 crop of the 96×96 patch |
| Patch size | 8×8 (64 tokens + 1 `[CLS]` token) |
| Embedding dim | 192 |
| Depth / heads | 12 blocks / 3 heads |
| MLP ratio | 4 (GELU) |
| Normalization | Pre-LN |
| Positional encoding | Learnable |
| Classification | Linear head on the final `[CLS]` token |


Everything is hand-written: patch embedding, multi-head self-attention, the MLP, the transformer block, and drop-path.
## Training

| Setting | Value |
|---|---|
| Initialization | Random (from scratch) |
| Optimizer | AdamW, lr 3e-4, weight decay 0.05 (not applied to biases, LayerNorm, `[CLS]`, or positional embeddings) |
| Schedule | Linear warmup over the first 5% of steps, then cosine decay to 1% of peak |
| Loss | Cross-entropy with label smoothing 0.1 |
| Batch size / epochs | 256 / 20 |
| Seed | 0 |
| Hardware | Kaggle T4 GPU, about 316 s per epoch |

The whole dataset sits on the GPU as `uint8`, and augmentation is done on the GPU:
- A random 64×64 crop that always keeps the label-defining center 32×32 region.
- Random flips and 90° rotations (exact symmetries for tissue).
- Brightness, contrast and per-channel gain jitter as a rough stain-variation proxy.

Evaluation uses a deterministic center crop. Mixup/cutmix and mixed precision were not used.

## Results

Final-epoch weights, decision threshold 0.5.

| | Valid | Test |
|---|---|---|
| Accuracy | 82.71% | 81.01% |
| ROC-AUC | 0.9229 | 0.9124 |
| Tumor precision / recall / F1 | 0.886 / 0.751 / 0.813 | 0.899 / 0.699 / 0.786 |
| No-tumor precision / recall / F1 | 0.784 / 0.904 / 0.840 | 0.754 / 0.921 / 0.829 |
| Macro F1 | 0.826 | 0.808 |

Confusion matrices (rows = true, columns = predicted; order: no tumor, tumor):

```
Validation              Test
[[14816  1583]          [[15103  1288]
 [ 4083 12286]]          [ 4934 11443]]
```

Observations:
- The model is conservative: tumor precision (0.90) is well above tumor recall (0.70 on test). At the default threshold it misses about 30% of tumor patches. For a screening setting, false negatives are usually the costlier error, so a lower decision threshold (or reporting ROC-AUC, which is threshold-independent) is the more appropriate operating point than 0.5. I did not tune the threshold.
- Test accuracy is about 1.7 points below validation.

## Limitations

- Single training run with one seed and no hyperparameter search, so differences of a point or so should not be over-read.
- Weights are from the final epoch, not selected by validation score.
- Stochastic depth was included as standard practice for training ViTs from scratch but was not ablated, so its contribution on this dataset is unmeasured.
- Only patch-level classification is evaluated, not slide-level detection.
- Evaluation uses the central 64×64 crop, so the outer border of each patch is not used at test time.

## Repository contents

- `vit_pcam.ipynb`: data loading, augmentation, model, training and evaluation
- `vit_history.json`, `vit_metrics.json`: per-epoch training curves and final metrics
- `vit_final.pt`: trained weights
