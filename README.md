# Road Scene Understanding with EoMT

Course project for FAMLDL at Politecnico di Torino. We adapt **EoMT**, a mask-classification segmentation model (CVPR 2025), from general COCO images to Cityscapes driving scenes, then test how well it flags unexpected objects on the road.

This is a fork of the group repository, [Shayan19950405/FAMLDL](https://github.com/Shayan19950405/FAMLDL).

## Who did what

| Member | Part |
|---|---|
| Shayan Bagheri | Comparison of pretrained EoMT models, shared evaluation modules |
| Shahrzad Shivaei | Fine-tuning: head-only, partial unfreeze, LoRA |
| Mim | ERFNet pixel-based anomaly baselines |
| **Shabab Abdullah** | **EoMT mask-based anomaly segmentation, RbA, temperature scaling** |

## Results

### Semantic segmentation on Cityscapes val

| Model | mIoU (19 classes) | mIoU (17 classes) | Trainable parameters |
|---|---|---|---|
| EoMT-COCO, zero-shot | 55.00 | 61.47 | 0% |
| Head-only | 75.52 | 77.09 | 6.9% |
| Partial (last 2 blocks) | **79.75** | **81.41** | 21.8% |
| LoRA (rank 8) | 79.34 | 80.83 | 7.2% |
| EoMT-Cityscapes checkpoint, for reference | 81.45 | 82.78 | 100% |

LoRA lands within 0.41 mIoU of partial unfreezing with a third of the trainable parameters. The 17-class score leaves out `pole` and `rider`, which have no COCO equivalent. Per-class numbers are in [STEP5_RESULTS.md](STEP5_RESULTS.md).

### Anomaly segmentation

Three EoMT checkpoints were scored with MSP, MaxLogit, MaxEntropy and RbA on five datasets. The table shows RbA; higher AuPRC and lower FPR95 are better.

| Dataset | COCO AuPRC / FPR95 | Cityscapes AuPRC / FPR95 | Fine-tuned (partial) AuPRC / FPR95 |
|---|---|---|---|
| RoadAnomaly21 | 15.63 / 84.20 | 12.32 / 93.14 | 15.65 / 92.97 |
| RoadObstacle21 | 0.43 / 93.58 | 0.37 / 99.89 | 0.84 / 90.74 |
| FS Lost & Found | 0.27 / 87.83 | 0.41 / 64.59 | 0.32 / 93.89 |
| FS Static | 1.68 / 89.33 | 2.61 / 82.05 | 2.35 / 92.59 |
| Road Anomaly | 8.19 / 94.70 | 8.65 / 91.39 | 10.57 / 92.47 |

These scores are low across all models and methods: good segmentation did not carry over to anomaly detection with these post-hoc scores. Temperature scaling barely changed the MSP results.

## Repository layout

| Path | Contents |
|---|---|
| `FAMLDL.ipynb` | Main notebook, with every step and its output |
| `STEP5_RESULTS.md` | Fine-tuning results and method |
| `p1_infra/` | Shared data loading, class mapping, mIoU and inference code |
| `eval/p4_work/step8_mask_baselines.ipynb` | EoMT anomaly experiments |
| `eval/` | ERFNet evaluation and anomaly scripts |
| `eomt/` | EoMT source, plus the [fine-tuning settings](eomt/configs/finetune/README.md) |
| `trained_models/` | Pretrained ERFNet weights |

## Running it

The notebooks are written for Google Colab with a GPU. They read Cityscapes, the anomaly datasets and the EoMT checkpoints from a Google Drive folder, `MyDrive/FAMLDL/`, and these files are not included here. The first cell of `FAMLDL.ipynb` does the setup; edit its paths to match your Drive.

## Credits

Built on the course starter code, [MaskArchitectureAnomaly_CourseProject](https://github.com/AlessandroMarinai/MaskArchitectureAnomaly_CourseProject), and on [EoMT](https://github.com/tue-mps/eomt). EoMT's license is in [`eomt/LICENSE`](eomt/LICENSE).
