# Project handoff: what is ready and what remains

## Completed in this archive
- Preserved all 141 test images byte-for-byte, including all 37 files in `dataset/test/laptop/`.
- Audited readability, exact duplicates, near duplicates, GPS EXIF, image dimensions, brightness and sharpness.
- Added a pre-flight validator and safer training-data preparation checks.
- Retained the three model implementations and four experiment configurations.
- Added Colab-specific dependency guidance and revised the notebook to enforce test-set freezing before training.
- Prepared report and five-slide defense PDF templates without fabricated results.
- Retained the original source and documentation, updating contradictory dataset statements.

## Mandatory remaining work
1. Manually verify that all candidate files are original smartphone photographs and that friend-contributed photos may be used/shared. If all 141 are eligible, add at least 9 genuine originals (suggested +4 book, +2 cup, +1 laptop, +3 pen = 151 total). If any current candidate is not eligible, retain it but exclude it from the independent evaluation set and add enough eligible originals to reach 150.
2. Visually verify every label and confirm each test photo is original and contains one main target class. The automated audit cannot establish originality or semantic correctness.
3. Remove EXIF metadata from any newly added images before freezing; do not edit existing test files unless you deliberately rebuild and document the final set before the freeze.
4. Run `python src/validate_project.py`, then create `dataset/test_manifest.csv`.
5. Commit the final `dataset/test/` and manifest to GitHub and create/push tag `test-set-frozen`. Do this before training.
6. Generate training/validation images from Open Images V7 using `src/prepare_training_data.py`; commit `dataset/training_sources.csv`.
7. Run the exact 12 training runs (4 configurations × 3 seeds), retaining failed attempts in `experiment_log.csv`.
8. Run evaluation, aggregate results, inspect at least ten actual mistakes (if available), and fill report/slide placeholders from the generated artifacts.
9. Update the AI disclosure to match the work actually performed and your instructor's rules.

## Current audit snapshot
- Candidate test files: 141 total — book 34, cup 36, laptop 37, pen 34. This is not proof that all files meet the original-smartphone-photo criterion; manually verify provenance, contributor permission and labels.
- All 141 images opened successfully.
- No exact duplicate files found by MD5.
- No near-duplicate pairs found at dHash distance <= 6.
- No GPS EXIF found.
- Image metadata fields did not identify a camera model (blank).
- Sharpness/brightness are heuristic signals, not grounds for automatic deletion.
- The 150-image minimum is not yet met. No photo has been removed by this completion pass.
