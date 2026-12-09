# Database and ER Diagram

The production database stores identities, metadata, workflow state, scientific
QC, atlas terminology, and paths to generated files. MRI volumes, label volumes,
transforms, and preview images remain in local storage; voxel arrays are not
copied into SQLite.

The active scientific route uses one locked Gubra reference. `atlas_regions` is
the authoritative, atlas-scoped terminology table for that route. The older
`regions` table is retained only so historical frozen-route records remain
readable; new Gubra results do not use it.

`uploaded_files` is the parent of the three file-specific metadata tables. A
registration run stores the exact MRI, mask, and optional JSON upload IDs it
used. The run is created before affine preparation, so its candidates and its
single initial-alignment review remain attached to the same attempt. A retry
creates another run and another review instead of overwriting history.

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#ffffff","primaryTextColor":"#000000","primaryBorderColor":"#000000","lineColor":"#555555","secondaryColor":"#eeeeee","tertiaryColor":"#f7f7f7"}}}%%
erDiagram
    USERS ||--o{ CASES : owns
    CASES ||--o{ UPLOADED_FILES : contains
    CASES ||--o| MOUSE_METADATA : describes
    UPLOADED_FILES ||--o| NIFTI_METADATA : MRI_metadata
    UPLOADED_FILES ||--o| MASK_METADATA : mask_metadata
    UPLOADED_FILES ||--o| JSON_METADATA : JSON_metadata
    CASES ||--o| ORIENTATION_CONFIRMATIONS : confirms
    CASES ||--o{ REGISTRATION_RUNS : attempts
    CASES ||--o{ PROCESSING_JOBS : records
    CASES ||--o| CASE_RESULTS : publishes

    ATLAS_REFERENCES ||--o{ ATLAS_REGIONS : defines
    ATLAS_REFERENCES ||--o{ REGISTRATION_RUNS : used_by
    ATLAS_REGIONS o|--o{ ATLAS_REGIONS : parent_of

    UPLOADED_FILES ||--o{ REGISTRATION_RUNS : exact_inputs
    REGISTRATION_RUNS ||--o| INITIAL_ALIGNMENT_REVIEWS : reviewed_by
    REGISTRATION_RUNS ||--o{ REGISTRATION_CANDIDATES : evaluates
    REGISTRATION_CANDIDATES o|--o| INITIAL_ALIGNMENT_REVIEWS : selected_by
    REGISTRATION_RUNS ||--o| REGISTRATION_QC : validates
    REGISTRATION_RUNS ||--o{ REGISTRATION_ARTIFACTS : produces
    REGISTRATION_RUNS ||--o{ CASE_REGION_RESULTS : measures
    REGISTRATION_RUNS ||--o{ PROCESSING_JOBS : logs
    REGISTRATION_RUNS o|--o| CASE_RESULTS : published_as
    ATLAS_REGIONS ||--o{ CASE_REGION_RESULTS : identifies

    USERS {
        text user_id PK
        text name
        text email UK
        text password_hash
        datetime created_at_utc
        datetime last_login_at_utc
        boolean is_active
    }

    CASES {
        text case_id PK
        text user_id FK
        text case_name
        text original_filename
        text uploaded_file_path
        text status
        datetime created_at_utc
        datetime updated_at_utc
    }

    UPLOADED_FILES {
        integer file_id PK
        text case_id FK
        text file_role
        text filename
        text file_path
        text upload_status
        datetime uploaded_at_utc
    }

    MOUSE_METADATA {
        text case_id PK,FK
        text strain
        text acquisition_context
        integer age_value
        text age_unit
        text sex
        text condition
        text imaging_type
        boolean contrast_agent
        boolean skull_stripped
    }

    NIFTI_METADATA {
        integer file_id PK,FK
        json metadata_json
        json dimensions_json
        json spacing_json
        json affine_matrix_json
        json orientation_json
    }

    MASK_METADATA {
        integer file_id PK,FK
        boolean is_binary
        boolean shape_matches_mri
        boolean spacing_matches_mri
        boolean orientation_matches_mri
        boolean affine_matches_mri
        real foreground_fraction
        boolean is_valid_mask
    }

    JSON_METADATA {
        integer file_id PK,FK
        boolean is_valid_json
        json extracted_fields_json
    }

    ORIENTATION_CONFIRMATIONS {
        text case_id PK,FK
        text proposal_signature
        json proposal_json
        boolean confirmed
        datetime confirmed_at_utc
    }

    INITIAL_ALIGNMENT_REVIEWS {
        text review_id PK
        text run_id FK
        text run_signature
        text reference_fingerprint
        text status
        integer selected_candidate_id FK
        boolean accepted
        text failure_reason
    }

    ATLAS_REFERENCES {
        text reference_id PK
        text atlas_name
        text atlas_version
        text atlas_orientation
        json source_resolution_um_json
        json working_resolution_um_json
        text fingerprint_sha256 UK
        text citation
        text reference_path
        text annotation_path
        text terminology_path
        integer region_count
        boolean is_locked
        boolean is_active
    }

    ATLAS_REGIONS {
        integer atlas_region_key PK
        text reference_id FK
        integer ontology_identifier
        integer annotation_value
        text name
        text acronym
        integer parent_identifier
        integer parent_region_key FK
        text root_identifier_path
        text color
    }

    REGISTRATION_RUNS {
        text run_id PK
        text case_id FK
        text reference_id FK
        text route
        text run_signature
        integer attempt_number
        integer mri_file_id FK
        integer mask_file_id FK
        integer json_file_id FK
        text approved_affine_candidate
        text selected_deformable_candidate
        text status
        text labels_status
        text output_directory
        text failure_reason
        datetime started_at_utc
        datetime completed_at_utc
    }

    REGISTRATION_CANDIDATES {
        integer candidate_id PK
        text run_id FK
        text stage
        text candidate_name
        text variant_name
        real score
        text qc_status
        boolean accepted
        json rejection_reasons_json
        json evidence_json
    }

    REGISTRATION_QC {
        text run_id PK,FK
        boolean labels_released
        real whole_brain_dice
        real whole_brain_jaccard
        real gradient_magnitude_correlation
        real inverse_consistency_p95_mm
        real sd_log_jacobian
        integer ensemble_size
        real strict_majority_voxel_fraction
        json withholding_reasons_json
        json metrics_json
    }

    REGISTRATION_ARTIFACTS {
        integer artifact_id PK
        text run_id FK
        text artifact_role
        text file_path
        text sha256
        integer size_bytes
        text media_type
        boolean is_user_visible
    }

    CASE_REGION_RESULTS {
        text run_id PK,FK
        integer atlas_region_key PK,FK
        integer raw_consensus_voxels
        integer released_voxels
        real volume_mm3
        text confidence
        integer candidate_presence_count
        real mean_vote_fraction
        boolean region_confidence_qualified
        boolean user_visible
        json reasons_json
    }

    PROCESSING_JOBS {
        integer job_id PK
        text case_id FK
        text run_id FK
        text job_type
        text status
        text message
        datetime created_at_utc
    }

    CASE_RESULTS {
        text case_id PK,FK
        text published_registration_run_id FK
        json validation_report_json
        json preprocessing_summary_json
        json registration_summary_json
        text registered_mri_path
        text transformed_labels_path
        json export_paths_json
        datetime updated_at_utc
    }

    REGIONS {
        integer region_id PK
        text name
        text acronym
        text parent
        text color
    }
```

## Publication rule

Every registration attempt receives its own immutable `registration_runs` row.
Candidates, QC, artifacts, and per-region evidence belong to that run. A run can
become the case's published result only when `labels_status = 'released'` and
`registration_qc.labels_released = 1`. Withheld or failed labels remain hidden
and cannot replace the last scientifically accepted result.

## Active reference

Application startup validates and synchronizes the locked Gubra identity and its
official terminology into `atlas_references` and `atlas_regions`. This keeps
region identifiers tied to the exact atlas fingerprint rather than treating a
region number as globally interchangeable between unrelated atlases.
