# Defense guide — CSCI1409 individual examination (8–10 minutes)

How to use: read Part A (concepts) once, then practise Part B out loud. For every answer,
say the **general idea** in one sentence, then **where it is in my project** (file + number).

---------------------------------------------------------------------------------------------

## Part A — Concepts in simple words, linked to the project

### 1. CNN architecture (my SimpleCNN, `src/models.py`)
A CNN is a stack of layers that turns pixels into class scores. Early layers find edges and
colours, middle layers find textures and parts (a handle, a keyboard), last layers combine
them into objects. Mine: 4 blocks of Conv3×3 → BatchNorm → ReLU → MaxPool, channels
32→64→128→256, image size 224→112→56→28→14, then global average pooling → dropout 0.5 →
linear layer → 4 logits. 389,924 parameters.

### 2. Convolution
A small filter (3×3×channels) slides over the image; at every position it multiplies its
weights with the pixels under it and sums them → one number in the output "feature map".
- **Weight sharing**: the same filter is used everywhere → far fewer parameters than a
  fully-connected layer, and a pen is detected wherever it is in the photo.
- Parameters of a conv layer = k·k·C_in·C_out (+ C_out bias). Block 1: 3·3·3·32 = 864.
- `padding=1` keeps height and width the same for a 3×3 filter.

### 3. Pooling
MaxPool 2×2 keeps the largest value in each 2×2 window → halves height and width.
It reduces computation, makes the network tolerant to small shifts, and increases the
receptive field (each later neuron "sees" a bigger part of the image).
Global average pooling at the end averages each of the 256 feature maps to one number →
the classifier has only 256 inputs, so fewer parameters and less overfitting.

### 4. ReLU
ReLU(x) = max(0, x). It adds non-linearity (without it, stacked layers are just one linear
function), it is cheap, and its gradient is 1 for positive inputs, so gradients do not vanish
like with sigmoid.

### 5. Cross-entropy loss
Softmax turns the 4 logits into probabilities that sum to 1: p_i = e^{z_i} / Σ e^{z_j}.
Cross-entropy for one image = −log(p of the true class).
- Correct and confident (p = 0.9) → loss 0.105. Wrong and confident (p = 0.1) → loss 2.30.
- Random guessing with 4 classes → −log(0.25) = 1.386. So a first-epoch loss near 1.39 is normal.
PyTorch's `nn.CrossEntropyLoss` takes raw logits (softmax is inside), which is why the model
has no softmax layer.

### 6. Backpropagation
Forward pass: compute predictions and loss. Backward pass (`loss.backward()`): the chain rule
computes ∂loss/∂w for every weight, from the last layer back to the first. The optimizer then
changes each weight a little in the direction that lowers the loss (`optimizer.step()`).
`optimizer.zero_grad()` is needed because PyTorch adds gradients up by default.

### 7. SGD
w ← w − lr · gradient. Plain SGD uses one learning rate for all weights; usually with
momentum (keeps moving in the average recent direction). Often generalises very well, but
needs more tuning of lr and schedule.

### 8. Adam (what I used)
Adam keeps for every weight a running mean of gradients (momentum, β1 = 0.9) and a running
mean of squared gradients (β2 = 0.999). The step is mean / √(squared mean): weights with large,
noisy gradients get smaller steps, rare weights get bigger steps. It works well with default
settings, which matters because I have no time for big hyperparameter searches.
`weight_decay=1e-4` adds L2 regularisation (pulls weights towards zero).
Why lr 1e-4 for fine-tuning but 1e-3 for scratch: pretrained weights are already good; a
large lr would destroy them ("catastrophic forgetting").

### 9. Transfer learning
Re-use a network trained on a big dataset (ImageNet, 1.28 M images, 1000 classes) for a new
task. Its early layers (edges, textures, shapes) are general and useful for my 4 classes.
ImageNet even contains related classes (e.g. coffee mug, notebook computer), so its features
fit my task well. I replaced the final 512→1000 layer with 512→4.

### 10. Fine-tuning vs feature extraction
- **Fine-tuning** (`resnet18_ft`): all 11.2 M weights are updated, small lr. More flexible,
  can adapt to phone photos, but can overfit if data is very small.
- **Feature extraction** (`resnet18_frozen`): pretrained weights frozen (`requires_grad=False`),
  only 2,052 weights in the new layer learn. Very fast, hard to overfit, but cannot adapt the
  features. I also keep BatchNorm in eval mode so its ImageNet statistics are not changed.

### 11. Overfitting
The model memorises the training images instead of learning general patterns: training loss
keeps going down while validation loss goes up. How I see it: the loss curves in
`results/plots/loss_*.png`. How I fight it: data augmentation, dropout, weight decay, global
average pooling, early stopping, and pretrained features.

### 12. Data augmentation
Random changes to training images each epoch, so the model sees "new" versions:
random crop (zoom/framing), horizontal flip, ±15° rotation, colour jitter (light, contrast).
They imitate real phone photos. Only on training data — never on validation/test, because
those must measure performance on real, unchanged images. My ablation `cnn_aug` vs
`cnn_noaug` measures its effect.

### 13. Metrics
- Accuracy = correct / total.
- Precision (class c) = of the photos predicted c, how many really are c. TP / (TP + FP).
- Recall (class c) = of the real c photos, how many were found. TP / (TP + FN).
- F1 = 2·P·R / (P + R) (harmonic mean, low if either is low).
- **Macro-F1** = average of the 4 class F1 scores, each class counts equally. Better than
  accuracy when classes are unbalanced: a model that is bad on the small laptop class cannot
  hide behind good results on the big classes.

### 14. Confusion matrix
4×4 table: row = true class, column = predicted class. Diagonal = correct. Off-diagonal shows
WHICH classes are confused (e.g. pen predicted as book). Row sums = number of test photos per
class.

### 15. Random seeds
A seed fixes the random numbers: weight initialisation, data shuffling, augmentation, dropout.
Same seed + same code + same hardware → same result (I tested this). Different seeds give
different results, so one run can be lucky. I use 3 seeds (42, 123, 2026) and report
mean ± standard deviation. If the difference between models is much bigger than the std, the
conclusion is reliable.

### 16. Data leakage
Information from the test set reaching training or model selection → results look better than
they really are. My protections: test photos from a different source (my phone vs Open
Images); test set frozen by SHA-256 and committed before training; duplicate check
(`check_leakage.py`); early stopping and checkpoints use only validation data; train/val split
by source image; test set evaluated only once at the end.

### 17. Validation vs test
Validation = used during development (choose best epoch, early stopping, lr schedule, compare
settings). Test = used once at the end for the final, unbiased number. If I tuned on the test
set, it would become a second validation set and the result would be too optimistic.

### 18. System deployment
Pipeline: photo → EXIF rotation → pad to square → resize 224 → normalise → model → softmax →
class + confidence (`src/predict.py`). Deployment options: export to TorchScript/ONNX, serve
with a small API (FastAPI) or run on the phone (PyTorch Mobile / ONNX Runtime). Practical
concerns: latency and model size (ResNet18 ≈ 45 MB, SimpleCNN ≈ 1.6 MB), a confidence threshold
to answer "unsure", monitoring new photos for drift, privacy of user photos.

---------------------------------------------------------------------------------------------

## Part B — Realistic instructor questions with answers

Replace [X] with your real numbers before the exam.

**Q1. Summarise your project in one minute.**
I compare a CNN trained from scratch with ResNet18 transfer learning for 4 everyday objects.
Models are trained on Open Images internet photos and tested on [X] of my own phone photos, so
the test measures real-world performance under domain shift. With 3 seeds each, fine-tuned
ResNet18 reached macro-F1 [X ± X] versus [X ± X] for the scratch CNN.

**Q2. Why is the pretrained model better?** (only say this if your results show it)
It starts with features learned from 1.28 M images, so it needs much less data to learn my 4
classes, and its features are more robust to light, background and angle. My scratch CNN
learns everything from about [X] images, so it learns weaker, more dataset-specific features.

**Q3. Why did you use macro-F1 and not only accuracy?**
Macro-F1 gives each class equal weight, so weak performance on one class is visible. It is
also the agreed main metric of the project; I report accuracy too.

**Q4. How do you know there is no data leakage?**
(Part A §16.) Plus: my test images were committed with a hash manifest before any training —
the commit date in GitHub proves it, and `evaluate.py` refuses to run if any test file changed.

**Q5. What did you do with the test photos before using them?**
I audited them: 40 of 152 files were removed — 30 laptop images were not my own photos (product
or downloaded photos), 1 exact and 3 near duplicates, 3 wrong/ambiguous pens (correction pen,
styluses), 3 photos with two classes. Then I took [X] new photos so each class has ≥[X].

**Q6. Why 224×224? Why pad instead of crop?**
224 is ResNet18's ImageNet input size and I use the same size for all models so only the model
differs. Padding keeps the whole object — a centre crop would cut the ends of long pens.

**Q7. Explain the shapes in your CNN.**
3×224×224 → conv keeps size, pool halves it: 32×112×112 → 64×56×56 → 128×28×28 → 256×14×14
→ global average pool → 256 → linear → 4.

**Q8. How many parameters does the first conv layer have?** 3·3·3·32 = 864 (no bias, because
BatchNorm follows). BatchNorm adds 2·32 = 64 trainable.

**Q9. Why BatchNorm?** It normalises each channel's activations over the batch, which keeps
training stable, allows a higher learning rate and makes the scratch CNN converge faster.

**Q10. What does the frozen model learn exactly?** Only the final linear layer: 512·4 + 4 =
2,052 weights. It is like logistic regression on ImageNet features.

**Q11. Frozen vs fine-tuned — which won and why?** [Use your result.] If fine-tuning won: the
features could adapt to phone photos. If frozen was close: ImageNet features already separate
these 4 classes well, and fine-tuning adds little with this amount of data.

**Q12. Show me overfitting in your plots.** Open `results/plots/loss_cnn_noaug.png`: point to
where validation loss stops falling while training loss keeps falling. Early stopping saved
the checkpoint from the best validation epoch ([X]).

**Q13. Did augmentation help?** [cnn_aug X ± X vs cnn_noaug X ± X.] If not: say it honestly —
this is my negative result; possible reasons: the training set already varies a lot, or the
augmentations do not match the real differences of my phone photos (background, clutter).

**Q14. Why 3 seeds? Is the difference significant?** One run can be lucky. With 3 seeds I can
compare the difference of means with the std. If the gap is [X] and std ≈ [X], the gap is many
times larger than run-to-run variation. 3 seeds is too few for a formal significance test — I
would say that honestly.

**Q15. What is the most common mistake and why?** [From error_analysis.csv.] Example answer
form: "Pens were predicted as books when lying on a table with paper: background interference."

**Q16. Why is test performance lower than validation?** Domain shift: validation photos come
from the same source as training (Open Images), test photos are my phone photos with different
light, backgrounds and framing. This gap is exactly what the project measures.

**Q17. Why Adam and not SGD?** Adam adapts the step size per weight and works well with default
settings, which is important with limited time and compute. SGD with momentum can generalise
slightly better but needs more lr tuning. Not tested here — a possible future experiment.

**Q18. What does the learning-rate scheduler do?** ReduceLROnPlateau halves the lr if
validation loss did not improve for 3 epochs, so the model takes smaller, more precise steps
near a minimum.

**Q19. What would you change with more time?** More, more varied test photos from other people
and places; more training data from phone-like photos; try SGD and stronger augmentation;
test-time augmentation; a confidence threshold for "unknown" objects.

**Q20. What happens if I show your model a banana?** It must still choose one of 4 classes —
softmax always sums to 1. It has no "other" class. In deployment I would add a confidence
threshold or an "other" class trained on random objects.

**Q21. Run the demo / reproduce one number.**
`python src/evaluate.py --run resnet18_ft_seed42` → prints test accuracy and macro-F1 that
match `experiment_log.csv`. `python src/predict.py --weights weights/resnet18_ft_seed42.pt --image <photo>`.

**Q22. Which parts did you write and which were AI-assisted?** Answer exactly as in
`docs/ai_use_disclosure.md`, then prove understanding by explaining any file they choose.

**Q23. Where is the test set never used in training? Show me in the code.**
`src/train.py` imports only `TRAIN_DIR` and `VAL_DIR`; `TEST_DIR` is only used in
`src/evaluate.py`, which runs after training.

**Q24. Why do you keep BatchNorm in eval mode in the frozen model?** In train mode BatchNorm
would update its running mean/variance with my small batches, changing the "frozen" features.

---------------------------------------------------------------------------------------------

## Part C — Practice plan
1. Day 1: Part A §1–8, write the CNN shape table from memory.
2. Day 2: Part A §9–18; open each `src/` file and explain it out loud in 1 minute.
3. Day 3: fill every [X] with real numbers; answer Part B out loud with a timer (≤ 1 min each).
4. Day 4: full mock defense: 5 slides in 6 minutes + demo + 3 random questions.
