# CSCI1409 — Real-World Everyday Object Classification

**Project title:** Comparing CNNs Trained from Scratch and Transfer Learning Using ResNet18  
**Course:** CSCI1409 Individual Deep Learning Final Project  
**Student:** [Enter your full name]  
**Research question:** How much better is a pretrained CNN than a CNN trained from scratch when tested on real smartphone photographs?

Classes: **book, cup, laptop, pen**. Development environment: Google Colab, Python, PyTorch, torchvision, scikit-learn, NumPy, pandas and Matplotlib.

> **Honest status:** This archive contains project code, audit tools and submission templates. The current test set has 141 images (minimum required: 150). No full training campaign or test evaluation has been run in this handoff. Do not report model results until Colab produces them.

## Current dataset status
| Class | Current test photos |
|---|---:|
| book | 34 |
| cup | 36 |
| laptop | 37 |
| pen | 34 |
| **Total** | **141** |

All 37 laptop images and every other existing test photo are preserved. Add at least 9 genuine smartphone photographs before freezing the test set. Recommended balanced addition: 4 book, 2 cup, 1 laptop, 3 pen (151 total). See `dataset/DATASET_CARD.md` and `docs/FINAL_HANDOFF.md`.

## Repository layout
```text
CSCI1409-Object-Classification/
├── dataset/
│   ├── test/{book,cup,laptop,pen}/   # independent photos; preserve after freeze
│   ├── DATASET_CARD.md
│   ├── test_flags.csv
│   └── test_exclusions.csv
├── notebooks/CSCI1409_main.ipynb     # Google Colab workflow
├── src/                              # data, models, train, evaluate, audit
├── models/README.md
├── weights/                          # generated checkpoints
├── results/
│   ├── plots/
│   ├── predictions/
│   ├── confusion_matrices/
│   └── dataset_audit_test.csv
├── docs/                              # report, defense, AI-use and handoff docs
├── experiment_log.csv
├── requirements.txt
├── requirements-colab.txt
├── report.pdf
└── presentation.pdf
```

## Models
- **CNN from scratch:** four Conv-BatchNorm-ReLU-MaxPool blocks (32, 64, 128, 256 channels), global average pooling, dropout 0.5 and a four-class linear head.
- **ResNet18 fine-tuned:** ImageNet `IMAGENET1K_V1` weights, replace `fc` with 512→4, train all layers.
- **ResNet18 frozen:** same pretrained backbone, freeze feature layers and train only the 512→4 head.

## Experiment grid
Four configurations × three seeds = 12 runs:
- `cnn_aug`: scratch CNN with augmentation
- `cnn_noaug`: scratch CNN without augmentation
- `resnet18_ft`: fine-tuned ResNet18
- `resnet18_frozen`: frozen ResNet18 feature extractor

Seeds: 42, 123, 2026. Defaults live in `src/config.py`: 224×224 RGB, batch 32, Adam, cross-entropy, weight decay 1e-4, ReduceLROnPlateau, validation macro-F1 checkpointing and early stopping. Scratch CNN: lr 1e-3 / max 30 epochs. Fine-tuned ResNet18: lr 1e-4 / max 15 epochs. Frozen ResNet18: lr 1e-3 / max 15 epochs. All settings are starting points; tune using validation data only.

## Setup and run
### Google Colab (recommended)
1. Upload/push this repository to a public GitHub repository.
2. Add the missing original test photos; visually verify labels and privacy.
3. Open `notebooks/CSCI1409_main.ipynb` in Colab and select a GPU runtime.
4. Set `REPO_URL` to your repository.
5. Follow the notebook. It blocks training until the final test-set commit has tag `test-set-frozen`.
6. Training data is prepared from Open Images V7; this can take time and requires internet access.
7. Run all 12 experiments, evaluate, aggregate and inspect the errors.

### Local commands
```bash
pip install -r requirements.txt
python src/audit_dataset.py --root dataset/test --out results/dataset_audit_test.csv
python src/validate_project.py
# after the final 150+ photos have been visually reviewed:
python src/make_test_manifest.py
# Commit dataset/test and dataset/test_manifest.csv, then tag test-set-frozen BEFORE training.
python src/prepare_training_data.py --per-class 600 --download-per-label 1200
python src/check_leakage.py
for exp in cnn_aug cnn_noaug resnet18_ft resnet18_frozen; do
  for seed in 42 123 2026; do python src/train.py --exp "$exp" --seed "$seed"; done
done
python src/evaluate.py --all
python src/aggregate.py
python src/error_analysis.py --run resnet18_ft_seed42 --run cnn_aug_seed42
```

For Colab, retain the runtime's CUDA-enabled PyTorch installation and install supporting packages using `requirements-colab.txt`. Save exact environment versions after the real run (`pip freeze`) as `requirements-colab-lock.txt`.

## Evaluation and deliverables
`src/evaluate.py` saves accuracy, macro precision/recall/F1, per-class report, confusion matrix, predictions and class probabilities. `src/aggregate.py` calculates mean and sample standard deviation across seeds. `src/error_analysis.py` creates a gallery and a CSV for manual classification of mistakes.

Report and presentation templates are included as PDFs and editable Markdown sources. **They intentionally contain result placeholders** until real experiments have completed. The defense guide is in `docs/defense_guide.md`. AI-use disclosure: `docs/ai_use_disclosure.md` — personalise it to match actual use and course policy.

## Reproducibility / integrity
- Test data is never loaded during training.
- Validation data alone drives checkpoint selection and early stopping.
- SHA-256 manifest verifies test-set integrity.
- Failed experiments remain in `experiment_log.csv`.
- No empirical results are fabricated in this repository.
