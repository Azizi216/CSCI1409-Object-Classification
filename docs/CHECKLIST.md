# Step-by-step checklist (do them in this order)

## Stage 1 — Finish and freeze the test set (BEFORE any training)
- [ ] Read `dataset/test_exclusions.csv` and `dataset/test_flags.csv`; agree or move files back.
- [ ] Take new photos: laptop +32, book +6, pen +6 (not on the orange table), cup +4 → ≥40 per class.
- [ ] `python src/strip_metadata.py --src new_laptop/ --dst dataset/test/laptop/` (same for others).
- [ ] `python src/audit_dataset.py --root dataset/test --out results/dataset_audit_test.csv`
      → 0 duplicates, 0 GPS, ≥150 total.
- [ ] `python src/make_test_manifest.py`
- [ ] Create the public GitHub repo, push everything, then:
      `git tag test-set-frozen && git push --tags`
- [ ] From now on: never change `dataset/test/`.

## Stage 2 — Experiments (Colab, `notebooks/CSCI1409_main.ipynb`)
- [ ] Cells 1–5: verify test set, build Open Images training data, leakage check, look at crops.
- [ ] Fill the counts and leakage result into `dataset/DATASET_CARD.md`.
- [ ] Cell 6: 12 runs (≈1–2 h on a T4). Note any crash / change in `experiment_log.csv` notes.
- [ ] Cells 7–10: evaluation, mean ± std, plots, error gallery.
- [ ] Fill `error_category` for ≥10 errors in `results/error_analysis.csv`.
- [ ] Cell 12: lock versions; commit results, log, seed-42 weights, `training_sources.csv`.

## Stage 3 — Write-up
- [ ] `docs/report_draft.md` → replace every [FILL] with real numbers → export `report.pdf` (≤2 pages).
- [ ] `docs/slides_outline.md` → 5 slides → `presentation.pdf`.
- [ ] Update the results table in `README.md` from `results/summary.md`.
- [ ] Make `docs/ai_use_disclosure.md` true and complete; paste into the report.

## Stage 4 — Defense
- [ ] `docs/defense_guide.md` Part C practice plan.
- [ ] Test the demo cell and `src/evaluate.py --run resnet18_ft_seed42` the day before.
