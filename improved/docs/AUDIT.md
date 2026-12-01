# Audit of the original study (verified against the files)

## Data
- 86,437 JPEGs, 496x248, 3 identical channels (effectively grey). File names `OAS1_xxxx_MRy_mpr-z_sss.jpg` all parse.
- **347 subjects, 366 sessions, 1,417 scans, 61 slices per scan (100-160)**. The manuscript implied 416 (full OASIS-1).
- Subjects per class: Non Demented 266, Very Mild 58, Mild 21, **Moderate 2 (OAS1_0308, OAS1_0351)**.
- No subject appears under two class labels. No demographics (age/sex) exist in the folder.

## Leakage in the original image-level split (from `test_prediction_categorized.csv`)
- **347 of 347 test subjects also occur outside the test set.**
- 99.26 % of test images have the same slice number from another repeat (mpr) of the same session outside the test set.
- 97.55 % have an immediately adjacent slice of the same scan outside the test set.

## Errors found in the manuscript / notebook
1. Horizontal flip is described as mirroring left/right hemispheres. The slices are stored with the anterior-posterior
   axis horizontal, so it mirrors front/back. A left-right mirror is a vertical flip here.
2. The 7.57 M-parameter claim is correct; the "dataset has 86,437 images" framing hides that n = 347 people.
3. Moderate Dementia: 73 test images come from 2 people, both of whom were in training. Moderate results are not evidence.
4. Repeated acquisitions of one session (mpr-1..4) are near duplicates; image count is not sample size.
5. The Non Demented class of OASIS-1 includes young adults; without age metadata, age confounding cannot be excluded.
