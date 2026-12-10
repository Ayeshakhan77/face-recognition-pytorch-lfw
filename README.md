# Face Recognition Baseline with PyTorch (ResNet18 on LFW)

A small, reproducible baseline for closed-set face identification, built as a first step
toward research on deep learning for biometric recognition. A pretrained ResNet18 is
fine-tuned on a subset of the Labeled Faces in the Wild (LFW) dataset, and results are
analysed per identity to look at uneven performance across classes.

## Overview
- **Task:** Closed-set face identification (multi-class classification, 12 identities)
- **Dataset:** LFW via `scikit-learn` (`fetch_lfw_people`), identities with at least 50 images (1,560 images in total)
- **Model:** ResNet18 (ImageNet pretrained), final layer replaced for 12 classes
- **Framework:** PyTorch, scikit-learn, Matplotlib

## Setup
| Item | Value |
|---|---|
| Split | 70% train (1,092) / 15% validation (234) / 15% test (234), stratified, seed 42 |
| Input size | 62x47 images resized to 224x224, ImageNet normalisation |
| Augmentation | Random horizontal flip |
| Optimizer | Adam, lr = 1e-4 |
| Batch size / Epochs | 32 / 8 |
| Model selection | Best epoch chosen on validation accuracy only; test set used once at the end |

## Results
| Metric | Value |
|---|---|
| Validation accuracy (best epoch) | 98.29% |
| Test accuracy | 98.72% |
| Macro-averaged F1 (test) | 0.98 |
| Best-worst identity accuracy gap | 0.250 |

The confusion matrix is in `confusion_matrix.png`.

![Confusion matrix](confusion_matrix.png)

### Per-identity observations
- Only 3 of 234 test images were misclassified.
- The two weakest identities were Jean Chretien (75.0% recall, 8 test images) and Ariel Sharon (90.9% recall, 11 test images). Both have relatively few images compared with George W Bush (80 test images), so the class imbalance may play a role.
- The 0.250 best-worst gap should be read with caution: with only 8 test images per smallest class, a single error changes that class's accuracy by 12.5 percentage points.

## How to run
1. Open the notebook in Google Colab and enable a GPU runtime.
2. Run all cells. LFW is downloaded automatically.

## Limitations
- LFW with a closed-set setup is a relatively easy benchmark and identities in test appear in training, so this is not a face verification or open-set evaluation.
- Only 12 identities, strongly imbalanced (one identity has about 80 test images).
- No face detection or alignment pipeline; images are low resolution (62x47) and upsampled.
- Single split and single seed, so no confidence intervals.

## Future work
- Gait recognition baseline on CASIA-B (access request planned).
- Open-set face verification with metric learning (e.g. ArcFace-style loss).
- Multiple seeds with confidence intervals, and per-group fairness analysis for biometric models.

## Author
Ayesha Khan | Software Engineering, Ziauddin University
GitHub: https://github.com/Ayeshakhan77
LinkedIn: https://www.linkedin.com/in/ayesha-khan8781/
