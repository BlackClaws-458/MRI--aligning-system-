# Mouse MRI Atlas Explorer

A full-stack research application for guided mouse-brain MRI registration,
atlas-based region mapping, and interactive NIfTI visualization.

The project combines a Python/FastAPI backend with a React/TypeScript frontend
and a NiiVue viewer. Its focus is reducing registration setup errors, preserving
scientific provenance, and keeping uncertain output separate from released
results.

> Research prototype, not a clinical or independently validated diagnostic tool.
> Passing automated quality checks does not establish anatomical accuracy.

## Main capabilities

- Case creation with an MRI NIfTI, a required brain mask, and optional JSON
  acquisition metadata.
- MRI/mask compatibility checks for geometry, spacing, orientation, and signal.
- Acquisition harmonization with explicit limitations for thick or anisotropic
  voxels; resampling is not treated as recovered anatomical detail.
- An experimental mask-based model that ranks the 24 proper axis-aligned
  orientations, presents the best five as a shortlist, and keeps all 24
  available for manual review.
- User confirmation of orientation and review of initial affine candidates.
- A locked Perens/Gubra MRI reference, accessed through the BrainGlobe ecosystem.
- BrainReg/NiftyReg deformable registration continued from the approved affine.
- Quality checks, candidate-agreement evidence, region-level confidence, and
  label-withholding decisions.
- NiiVue axial, coronal, and sagittal viewing, overlays, region lookup, and
  coordinate-based exploration.
- SQLite persistence for case metadata, exact input file identities, registration
  attempts, decisions, QC, and generated-file paths.
- Historical ANTsPy single-atlas and multi-atlas experiments retained for
  comparison, not presented as the current Gubra workflow.

## Technology

| Layer | Tools |
| --- | --- |
| Frontend | React, TypeScript, Vite, NiiVue, Lucide |
| API | Python, FastAPI, Pydantic |
| Imaging | NiBabel, SimpleITK, SciPy, NumPy |
| Active registration route | BrainGlobe / brainreg / NiftyReg |
| Earlier registration experiments | ANTsPy |
| Persistence | SQLite and local file storage |
| Verification | pytest, pytest-asyncio, FastAPI TestClient |

## Workflow

```text
MRI + mask + optional JSON
  -> compatibility validation and acquisition assessment
  -> orientation confirmation
  -> initial affine candidates and user review
  -> deformable registration
  -> scientific QC and region-agreement assessment
  -> released labels or withheld result
  -> NiiVue exploration and downloads
```

One registration run owns its candidates, initial-alignment review, QC, artifacts,
and region results. Retrying creates a separate run. Input NIfTI arrays and
generated volumes remain files rather than database blobs.

## Experimental orientation ranker

The orientation ranker is a deliberately narrow model. It receives a validated
three-dimensional brain mask and voxel spacing, extracts normalized shape and
distance features, and ranks the 24 proper rotations. Reflections are excluded.
The model only shortlists candidates: it cannot approve an orientation, replace
the masked Gubra affine check, or release atlas labels. The user must confirm an
orientation before deformable registration can continue.

- [Model implementation](backend/app/engines/orientation_ranking_model.py)
- [Baseline training and evaluation](backend/tools/train_orientation_ranking_model.py)
- [Mixed-resolution grouped training](backend/tools/train_mixed_orientation_ranking_model.py)
- [Model tests](backend/tests/test_orientation_ranking_model.py)
- [Validation reports and safeguards](backend/data/orientation_model/README.md)

Generated `.npz` weights and all training images are intentionally excluded from
version control. The reports retain the model checksum, evaluation design,
metrics, and limitations without publishing source MRI data.

## Repository layout

```text
backend/app/          API, workflow services, and scientific engines
backend/tests/        Unit and API tests using synthetic inputs and test doubles
backend/tools/        Research, benchmark, and reference-preparation commands
backend/data/atlas/   Small provenance manifests and terminology/mapping tables
backend/data/orientation_model/  Orientation-model reports and safeguards
frontend/src/        Application and NiiVue integration
frontend/public/     Application artwork
docs/                Database ER diagram
```

See [the database model](backend/DATABASE_ER.md) and
[the ER diagram PDF](docs/mouse_mri_atlas_er_diagram.pdf).

## Local setup

### Backend

From a Python environment compatible with the imaging dependencies:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API documentation: `http://127.0.0.1:8000/docs`.

### Frontend

With Node.js and npm installed, in a separate terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173` while the backend is running.

### Registration reference and separate runtime

The scientific worker uses a separate Python environment containing the pinned
`backend/requirements-brainglobe.txt` dependencies. MRI scans, atlas volumes,
working caches, and the worker environment are deliberately **not** committed.

Full registration therefore requires separately obtaining the reference assets
under their upstream terms and preparing the expected working cache. The tracked
`backend/data/atlas/gubra_reference_lock.json` describes the exact reference
identity, geometry, and checksums; it is not the reference volume itself.

Configure these environment variables before starting the backend if the assets
or worker are installed elsewhere:

- `BRAIN_ATLAS_LOCKED_REFERENCE_RUNTIME_ROOT`
- `BRAIN_ATLAS_LOCKED_REFERENCE_MANIFEST_PATH`
- `BRAIN_ATLAS_BRAINGLOBE_PYTHON_EXECUTABLE`
- `BRAIN_ATLAS_BRAINGLOBE_CONFIG_DIR`

Consult [the backend documentation](backend/README.md) for the scientific workflow
and runtime details. Some earlier sections document frozen Ma/NITRC experiments;
the locked Perens/Gubra section describes the newer route. The API can start
without atlas data, but reference-dependent processing fails closed until startup
validation succeeds. A fresh clone is not a bundled one-command scientific demo.

## Verification

```powershell
cd backend
py -m pytest -q
```

```powershell
cd frontend
npm run build
```

Software tests validate behavior and data handling. They do not demonstrate
neuroanatomical performance; that requires independent expert labels and
dataset-specific evaluation.

## Scientific and deployment limitations

- The intended scope is supported adult mouse structural MRI with a supplied
  compatible brain mask, not arbitrary species, ages, or modalities.
- Atlas terminology richness is not evidence that every region can be resolved
  in a particular acquisition.
- Candidate agreement is not a calibrated probability of anatomical correctness.
- This is a local research MVP. Authentication, authorization, job durability,
  storage controls, and operational security require review before any public or
  multi-user deployment. Do not expose the development server to the Internet.
- The repository excludes real user data, local account databases, generated
  registration results, downloaded atlases, and virtual environments.

## Acknowledgements

This application builds on established scientific software rather than replacing
its registration algorithms:

- [BrainGlobe and brainreg](https://brainglobe.info/documentation/brainreg/index.html)
- [Perens et al., 2023](https://doi.org/10.1007/s12021-023-09623-9)
- [NiftyReg](https://github.com/KCL-BMEIS/niftyreg)
- [ANTsPy](https://github.com/ANTsX/ANTsPy)
- [NiiVue](https://github.com/niivue/niivue)
- [NiBabel](https://nipy.org/nibabel/) and [SimpleITK](https://simpleitk.org/)

Third-party software and reference data retain their own licenses. No new
project-wide license is granted by this repository.
