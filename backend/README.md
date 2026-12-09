# Mouse MRI Brain Atlas API

FastAPI integration for the mouse MRI registration and region-mapping engines.

## Configure the atlas

Place the Ma/NITRC BNL_NHMFL in-vivo C57BL/6J package at:

```text
../references/ma-in-vivo/package/BNL_NHMFL_In-vivo
```

The application validates the 11 MRI/label subject pairs once at startup. `/ready`
returns HTTP 503 until this Ma/NITRC multi-atlas package and its official label
table pass validation.

The processing pipeline uses the Ma/NITRC `Xe2` subject as the primary practical
single-atlas result while still registering all 11 labelled subjects for QC. Each
atlas label map is warped into the uploaded MRI space. If the 11-atlas
`MultiLabelSTAPLE` fusion passes automatic agreement and brain-mask checks, the
fused labels become the final `transformed_labels.nii.gz`. If fusion confidence is
low, the backend falls back to the primary `Xe2` label map and records the failed
11-atlas QC evidence in the case summary. The user-facing API still exposes one
registered MRI artifact and one transformed label artifact, not 11 separate atlas
results.

The official Ma/NITRC label table from the project readme is stored at:

```text
data/atlas/ma_nitrc_regions.csv
```

Startup replaces the database region table with those Ma/NITRC label IDs and
anatomical names.

## Run

From the `backend` directory:

```powershell
py -m pip install -r requirements.txt
py -m uvicorn app.main:app --reload
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Workflow

1. `POST /api/v1/cases` uploads and validates one case package:
   MRI NIfTI, required brain-mask NIfTI, optional JSON metadata, case name,
   and mouse metadata.
2. `POST /api/v1/cases/{case_id}/process` profiles acquisition geometry, then queues
   preprocessing, registration, and label transformation.
3. `GET /api/v1/cases/{case_id}` returns status and artifact availability.
4. Viewer, coordinate, and region endpoints provide the 2D frontend data.

## Acquisition harmonization

Before preprocessing, the backend compares the uploaded MRI dimensions, voxel
spacing, orientation, physical field of view, slice thickness, and thick-axis
slice count with the selected atlas reference. If valid JSON metadata contains a
`SliceThickness` field, that value is used; otherwise, the largest NIfTI spacing
is retained as a conservative proxy.

The resulting profile assigns one of four processing tiers: `fine`, `standard`,
`coarse_only`, or `unsupported`. Automatic registration uses the normal dense
SyN recipe for supported acquisitions and blocks inputs outside the supported
resolution envelope. Standard acquisitions are restricted to trusted atlas
regions, while coarse acquisitions are restricted to macro-region output.
Resampling is never described as recovering anatomical detail that was not
acquired. A regularized coarse recipe remains available for experiments but is
not selected automatically because the initial Ma/NITRC benchmark did not show
consistent improvement across subjects.

The complete profile is stored in the preprocessing and registration summary
JSON fields. Current tier thresholds and the coarse recipe are marked
provisional until they are tuned on resolution-stratified scans with
ground-truth labels.

The SQLite database contains paths, metadata, statuses, mask checks, locked atlas
provenance and terminology, registration attempts, candidate evidence,
scientific QC, per-region confidence, published-result pointers, and job history.
MRI and label voxel arrays remain in local storage files. The complete current
schema and its publication rules are documented in [DATABASE_ER.md](DATABASE_ER.md).

## Experimental BrainGlobe route

### Locked reference foundation

The new harmonization route has one validated scientific reference:
`perens_stereotaxic_mri_mouse_25um`, BrainGlobe atlas version 3.0. Registration
uses its anti-aliased 100 um working representation while retaining the official
25 um atlas identity and provenance.

At application startup, `LockedReferenceEngine` validates the source atlas
manifest, working-grid manifest, intensity volume, annotation volume, hemisphere
volume, and official terminology table against
`data/atlas/gubra_reference_lock.json`. It checks SHA-256 fingerprints, file
sizes, atlas identity, version, orientation, resolution, array geometry, label
types, hemisphere identifiers, and annotation-to-terminology coverage. Any
change fails closed for the new route and is reported by `GET
/api/v1/reference`. The older Ma/NITRC routes remain frozen baselines while the
new route is assembled.

The runtime package location can be changed with
`BRAIN_ATLAS_LOCKED_REFERENCE_RUNTIME_ROOT`; an alternative lock manifest can be
selected with `BRAIN_ATLAS_LOCKED_REFERENCE_MANIFEST_PATH`. Changing either does
not bypass validation.

### MRI and mask compatibility gateway

Every uploaded MRI/mask pair now passes through
`MriMaskCompatibilityEngine` during upload and again immediately before
processing. Registration is allowed only when both files are 3D and have the
same dimensions, spacing, orientation, handedness, and physical corner
coordinates within one tenth of the smallest acquired voxel. The gateway also
rejects non-finite mask values, unusable foreground coverage, non-finite MRI
signal inside the mask, and constant or effectively empty masked MRI signal.

Binary masks are preferred but not required. Every finite nonzero mask value,
including negative or multi-label values, is converted to brain. A nonbinary
mask produces a warning rather than an invented rejection. Boundary contact is
also reported so a user can detect a cropped brain. The original pair is never
silently repaired or resampled to make validation pass; nearest-neighbor mask
resampling is permitted only later, after compatibility has been proven, when
MRI preprocessing creates a new working grid.

### Explicit orientation confirmation

After a compatible upload, `OrientationConfirmationEngine` reorients a bounded
preview copy to canonical RAS display space and renders synchronized axial,
coronal, and sagittal center views. Each view contains MRI anatomy, the supplied
mask outline, and explicit anatomical direction markers. Source NIfTI files are
never rewritten by this review step.

The proposal is bound to the MRI and mask geometry and file identity by a
SHA-256 signature. The user must confirm that exact proposal before the case
returns to `Validated`; rejecting it leaves registration blocked. Replacing or
changing either file invalidates the earlier decision. The database stores only
the compact proposal, signature, decision, and timestamps in
`orientation_confirmations`; preview pixels remain transient.

Endpoints:

1. `GET /api/v1/cases/{case_id}/orientation` returns the current proposal and decision.
2. `GET /api/v1/cases/{case_id}/orientation/previews/{plane}` returns a signed PNG preview.
3. `POST /api/v1/cases/{case_id}/orientation/confirm` records confirm or reject.

### User-approved initial alignment

After orientation confirmation, the new route runs only its masked rigid and
affine initialization stage. It evaluates the five predeclared starts
(centered rigid, mask-center rigid, centered affine, mask-center affine, and a
rigid-seeded affine), applies reflection, scale, compression, expansion,
directional-distortion, and mask-overlap QC, then exposes at most the three
strongest candidates that passed those rules. It does not run a nonlinear warp
or generate atlas labels at this checkpoint.

Interrupted attempts are never overwritten. A retry with the same signed inputs
uses a new `-retryN` evidence folder; a completed signed result is reused.

The review shows synchronized axial, coronal, and sagittal overlays. Cyan is the
uploaded subject-mask boundary, yellow is the transformed atlas-mask boundary,
and the orange layer is the affine-transformed atlas MRI. The user must accept
one exact signed candidate or reject them all. A changed MRI, mask, orientation
proposal, reference fingerprint, or stale run signature invalidates the
decision. Every matrix, MRI, mask, and transformed preview artifact is also
SHA-256 fingerprinted before approval. The nonlinear worker verifies those
fingerprints again and reuses the exact approved affine matrix; it cannot
silently select a different affine start. Approvals created before artifact
fingerprinting must be rebuilt and approved again. SQLite stores the compact
metrics, plan, selected candidate, status, and paths; NIfTI volumes, matrices,
reports, and PNG evidence remain in local result folders.

Endpoints:

1. `POST /api/v1/cases/{case_id}/initial-alignment` prepares candidates.
2. `GET /api/v1/cases/{case_id}/initial-alignment` returns public review metadata.
3. `GET /api/v1/cases/{case_id}/initial-alignment/candidates/{name}/previews/{plane}` returns a signed QC preview.
4. `POST /api/v1/cases/{case_id}/initial-alignment/decision` accepts one candidate or rejects all.
5. `POST /api/v1/cases/{case_id}/process` continues from the approved affine
   into the BrainReg/NiftyReg nonlinear and scientific-QC stages.

For locked-reference runs, the worker loads the startup-validated 100 um cache
directly instead of reopening BrainGlobe's catalog. This avoids catalog/network
stalls while preserving the exact fingerprinted reference. The standalone
positive-control command is:

```powershell
py tools/run_initial_alignment_review.py
```

The current ANTs and multi-atlas implementations remain available as frozen
baselines. They are not modified by the isolated BrainGlobe proof route.

Create a dedicated runtime and install the pinned official command-line stack:

```powershell
py -m venv ../.venv-brainreg
../.venv-brainreg/Scripts/python.exe -m pip install -r requirements-brainglobe.txt
```

`BrainGlobeRoutePlanner` consumes the existing acquisition-harmonization result,
validates orientation, preserves label-detail suppression, and pins the
documented NiftyReg settings. The active experiment uses the official
Perens/Gubra MRI atlas on a 100 um working grid. The earlier ANTs, multi-atlas,
and alternative-reference routes remain frozen baselines.

Every case must contain both the MRI and its matching user-supplied brain mask.
The backend never estimates or substitutes that mask. The mask-guided
harmonization route:

1. validates the MRI/mask grid and mask support;
2. checks the header-declared orientation against all 24 proper anatomical
   rotations using mask-shape profiles, physical aspect ratios, and internal
   structural-gradient profiles; all 24 reflected arrangements are forbidden;
3. keeps the declared orientation when anatomy is consistent, but when it is
   suspicious sends at most three proper-rotation alternatives plus the
   declared route through masked affine QC; an automatic correction requires
   gains of at least 0.02 in affine score and 0.01 in affine Dice;
4. applies 3D mask-aware percentile normalization and skips BrainGlobe's
   microscopy-oriented plane filter;
5. evaluates five masked rigid/affine initializations;
6. rejects reflections, excessive scale, compression, or directional distortion;
7. requires one user-approved, artifact-fingerprinted affine start and evaluates
   two deformable NMI baselines from that exact matrix: the original
   intensity-only route and a mask-supported route;
8. derives physical 4 mm support margins from the supplied subject mask and
   atlas mask for the mask-supported variant, preserving boundary context while
   excluding distant field-of-view background;
9. keeps a signed mask-distance channel available as an experimental option,
   but disables it by default because controlled `ab1` tests reduced coverage;
10. carries the effective native sampling through isotropic preparation and
   remaps it after any orientation correction; when an axis is at least 1.5x
   coarser, resolution-matches only the atlas intensity along that axis and
   widens the NiftyReg B-spline control-point spacing to at least four native
   samples, without smoothing masks or labels;
11. measures affine-stage intensity and internal-edge agreement, then adds at
   most two adaptive retries from the approved affine start: LNCC for
   similar positive T2 contrast, MIND-SSC for structurally corresponding but
   weak/reversed contrast, and gradient-magnitude NMI when edge evidence is
   credible; adaptive planning failure leaves both NMI baselines untouched;
12. rejects physically implausible deformation even when no voxel folds: it
    measures the 1st/99th percentiles of the Jacobian relative to the accepted
    affine scale, the standard deviation of log-Jacobian, and the 95th-percentile
    plus maximum non-linear residual displacement relative to brain size;
13. ranks only candidates that pass overlap, internal structural-edge, and
    deformation-plausibility QC, then independently registers up to four of the
    strongest candidates in the reverse direction and composes each transform
    pair;
14. requires every retained candidate's forward/reverse round-trip p95 error to
    remain below an acquisition-aware limit based on native sampling and brain
    size, while recording p99 and maximum error as diagnostic evidence;
15. requires at least three fully forward/reverse-QC-approved candidates before
    uncertainty can be evaluated;
16. transforms the official annotation volume with nearest-neighbor sampling for
    every approved candidate, measures support for the selected candidate at
    each voxel, and creates a separate strict-majority consensus label map;
17. keeps the strongest QC-approved registration as the primary user result,
    exports confidence and uncertainty NIfTI volumes plus a per-region JSON
    report, and exposes the strict consensus map as a conservative companion
    artifact instead of replacing the primary labels; and
18. withholds all labels when the ensemble is too small or strict consensus
    covers less than 70 percent of candidate-consensus atlas foreground.

All candidates, variants, rejections, metrics, deformable mask roles, metric
weights, and the selected attempt are written to
`registration_harmonization.json`. Each attempt also stores its exact NiftyReg
command. The report explicitly preserves the acquired sampling, working-grid
spacing, per-axis atlas smoothing, per-axis control-point spacing, adaptive
contrast classification, and exact similarity arguments; it never describes
isotropic interpolation as improved resolution. It also stores Jacobian and
non-linear residual-displacement maps, the independently estimated reverse
transforms, round-trip-error maps, candidate label maps, the strict consensus
labels, selected-label confidence and uncertainty maps, and per-region
agreement assessments. Candidate agreement is a stability measure among
correlated registration attempts, not a calibrated probability of anatomical
correctness and not a substitute for manual region ground truth. Internal
artifact folders use compact
identifiers so long case and atlas names remain usable on Windows; descriptive
candidate names remain in the report. Thresholds, the 4 mm support margin,
resolution-aware deformation parameters, adaptive metric rules, and physical-QC
and uncertainty limits are provisional and must be locked with a development
cohort before an untouched validation cohort is run.

The first proof uses the published BNL/NHMFL `ab1` MRI. The finite nonzero
footprint of its companion annotation is binarized as a benchmark-only brain
mask; its region IDs are ignored. The active registration reference and every
transformed output label remain exclusively Perens/Gubra. The proof command also calculates foreground
overlap, physical boundary distances, and structural-gradient agreement, then
renders a three-plane QC image. It deliberately does not report region Dice
because this cohort has no independent expert segmentation in Gubra space:

```powershell
py tools/run_brainglobe_ccfv3_proof.py
```

The MRI-atlas benchmark applies the same subject preparation, BrainGlobe
NiftyReg parameters, 100 um working grid, and QC to the official Duke, Dorr,
and Perens/Gubra atlases. Atlases finer than the acquired image are cached at
100 um: intensity volumes are reduced with anti-aliased averaging and label
volumes with nearest-neighbor sampling. This avoids pretending that upsampling
the subject created anatomical information that was never acquired:

```powershell
py tools/run_brainglobe_mri_atlas_benchmark.py
```

### Published-cohort batch validation

`BatchValidationEngine` freezes and validates the official NITRC BNL/NHMFL
in-vivo release before it runs the locked Perens/Gubra route. The release
contains 11 adult C57BL/6J T2-weighted 3D MRIs and 11 corresponding manually
delineated NIfTI label volumes. The publication reports 100 um isotropic 9.4 T
imaging and 20 macro-regions; the current files contain 20 nonzero IDs in ten
subjects and 19 in `y81`. That observed difference is recorded rather than
silently repaired. The dataset is distributed under CC BY-NC-SA 4.0, including
a non-commercial restriction.

The validator fingerprints all 22 NIfTI files, checks MRI/label shape, affine,
spacing, finiteness, and integer values, and binarizes only the finite nonzero
annotation footprint as the required benchmark brain mask. The 20-region IDs
never enter registration, voting, scoring, or user output. Perens/Gubra is the
only registration reference and output ontology. It separates affine preparation
from nonlinear execution so a candidate cannot be changed after review:

```powershell
py tools/run_gubra_batch_validation.py --phase inventory
py tools/run_gubra_batch_validation.py --phase prepare --case Av1 --case y11
# Review the three-plane PNGs and edit approvals.json with human_expert decisions.
py tools/run_gubra_batch_validation.py --phase run --case Av1 --case y11
```

When no qualified reviewer is available, an explicitly exploratory run can use
the rank-1 affine QC candidate. Its reports are permanently marked as automatic
and not human-approved:

```powershell
py tools/run_gubra_batch_validation.py --phase all-exploratory `
  --case Av1 --case y11 --allow-exploratory-auto-selection
```

The first exploratory two-case pilot had no runtime failures, but labels were
withheld for both subjects. Best-candidate whole-brain Dice was 0.9286 for
`Av1` and 0.9016 for `y11` (median 0.9151); median structural-gradient
correlation was 0.4224, inverse round-trip p95 was 0.4520 mm, and SD
log-Jacobian was 0.0422. `Av1` had only two fully approved nonlinear candidates
and 51.6 percent released consensus foreground. `y11` had only one fully
approved candidate; three alternatives exceeded the 0.500 mm inverse p95 limit.
These are credible individual registration-geometry results but an unstable
ensemble, so the system correctly released neither regional label map.

The batch report deliberately separates best-candidate geometry from safely
released output. It does not calculate region-wise Gubra Dice because this
cohort does not contain independent expert annotations in the Perens/Gubra
ontology. The source annotation is used only after binarization as a mask. This cohort is
suitable for developing and calibrating registration QC, but expert candidate
review, a locked development/holdout split, and an external user-like cohort
remain necessary before production accuracy claims.

The orientation-aware positive control `ab1` detects a suspicious shape cue but
retains the declared `lpi` route because no alternative materially outperforms
it during affine QC. With registration uncertainty active, four candidates pass
all forward, deformation, and reverse-consistency gates. The selected
gradient-NMI route retains foreground Dice 0.9075,
structural-gradient correlation 0.4542, zero non-positive Jacobian voxels,
relative Jacobian p01/p99 of approximately 1.02/1.11, and independent round-trip
p95 error 0.372 mm against a 0.500 mm fine-acquisition limit. Strict-majority
consensus covers 75.24 percent of candidate-consensus foreground; the complete
selected labels and the conservative consensus labels are exported separately.
The maximum
round-trip outliers occur where the supplied brain reaches the image boundary
and remain visible in the report rather than being hidden.
On the 0.4 mm thick-slice `p30` case, four candidates also pass and the selected
MIND-SSC route retains foreground Dice 0.9211. Strict-majority consensus covers
72.78 percent of candidate-consensus foreground, while acquisition policy still
limits user-facing interpretation to macro regions because resampling cannot
recover missing through-plane anatomy.
On the previously failing `Av1` case, the proper `lsp` rotation exceeds the
declared route by 0.140 affine score and 0.113 affine Dice. The final registration
reaches foreground Dice 0.9179, structural-gradient correlation approximately
0.414, mean symmetric surface distance 0.307 mm, and zero folding. This is a
successful registration-geometry result, not proof that all 668 transferred
regional labels are anatomically correct.

The benchmark ranks whole-brain overlap and structural agreement only. A high
foreground Dice is necessary but does not validate individual region labels;
region-level validation requires independent expert landmarks or annotations
defined against the Perens/Gubra reference and terminology.
