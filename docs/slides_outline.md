# Five-slide individual defense (8–10 minutes)

This is a content outline. Replace placeholders only after the actual experiments. The current test set has 141 images and must reach at least 150 before training.

## Slide 1 — Problem and research question (1 min)
- Real-world everyday object classification: book, cup, laptop, pen.
- Research question: how much better is ImageNet-pretrained ResNet18 than a CNN trained from scratch on original smartphone photos?
- Motivation: domain shift between public training photos and phone photographs.

## Slide 2 — Dataset and leakage prevention (2 min)
- Current test count: 141 (book 34, cup 36, laptop 37, pen 34); minimum 150 not yet met.
- Add original phone photos, manually verify labels/originality, preserve all current images.
- Training/validation: Open Images V7, separate from test.
- SHA-256 test manifest committed/tagged before training; exact/near duplicate check across splits.
- Preprocessing and augmentation.

## Slide 3 — Models and training (2 min)
- CNN scratch: four convolution blocks, pooling, GAP, dropout, classifier.
- ResNet18 fine-tuned vs frozen feature extractor.
- Cross-entropy, Adam, weight decay, scheduler, early stopping.
- Four experiment configurations × three seeds (42, 123, 2026).

## Slide 4 — Results (2 min)
- Insert actual mean ± sample SD of test macro-F1 and accuracy for all four configurations.
- Insert generated confusion matrices and loss curves.
- Answer the research question with measured difference only.
- Discuss any negative or unexpected result.

## Slide 5 — Error analysis, demo and conclusion (1–3 min)
- Show representative actual errors and manual categories.
- One-cell inference demonstration on a new image.
- Limitations: dataset size/diversity, class imbalance, domain shift, source licensing/coverage.
- Conclusion and next improvement.
- AI-use disclosure.
