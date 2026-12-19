# Experimental orientation ranker

This directory contains documentation and evaluation reports produced by
`tools/train_orientation_ranking_model.py` and
`tools/train_mixed_orientation_ranking_model.py`.

The model ranks the 24 axis-aligned **proper rotations** of a user-supplied
three-dimensional brain mask. It excludes all 24 reflected transformations.
It is a candidate-shortlisting experiment, not a registration result and not
a scientific approval mechanism.

Required safeguards:

1. Validate the uploaded MRI and matching brain mask first.
2. Verify the model shortlist with fast masked affine registration to the
   locked Gubra reference.
3. Show the verified candidates to the user for explicit confirmation.
4. Offer a manual browser containing all 24 proper rotations if the shortlist
   is rejected.
5. Freeze the confirmed orientation before deformable registration.
6. Never publish atlas labels from the model prediction alone.

Validation must keep all rotated copies of one mouse inside the same split.
The current training tool therefore reports leave-one-subject-out top-1,
top-3, and top-5 accuracy rather than a randomly shuffled image split.

`orientation_ranker_v1.npz` is the clean-cohort baseline. It is retained with
its failed thick-slice stress test and must not be integrated.

`orientation_ranker_v2.npz` adds identifiable thick-slice masks. Repeated
scans with the same mouse number are held out together, and anonymous masks
remain outside fitting. Version 2 is still experimental: it may shortlist
orientations for affine verification, but it may not choose an orientation or
release atlas labels without user confirmation.

## Source and reproducibility

- `app/engines/orientation_ranking_model.py` implements feature extraction,
  training, ranking, abstention, and model serialization.
- `tools/train_orientation_ranking_model.py` trains and evaluates the clean
  cohort baseline.
- `tools/train_mixed_orientation_ranking_model.py` performs mouse-group-held-out
  evaluation and fits the mixed-resolution version.
- `tests/test_orientation_ranking_model.py` verifies rotation ranking,
  serialization, and input safeguards with synthetic data.

Example mixed-resolution training command, run from `backend`:

```powershell
py tools/train_mixed_orientation_ranking_model.py `
  --bnl-mask-directory <BNL-mask-folder> `
  --thick-mask-directory <thick-slice-mask-folder> `
  --additional-external-mask <external-test-mask>
```

The repository excludes `*.npz` model weights and source NIfTI data. The JSON
reports record the generated artifact checksum, evaluation design, metrics, and
limitations. A model artifact must be recreated from authorized masks before
the experimental ranker can be enabled in a fresh installation.
