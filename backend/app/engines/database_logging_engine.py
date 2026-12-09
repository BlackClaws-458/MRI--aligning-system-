from __future__ import annotations

import json
import hashlib
import hmac
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import uuid4

from app.engines.atlas_loader_engine import AtlasRegionRecord


MRI_FILE_ROLE = "MRI_NIFTI"
BRAIN_MASK_FILE_ROLE = "BRAIN_MASK"
JSON_METADATA_FILE_ROLE = "JSON_METADATA"


class DatabaseLoggingError(Exception):
    """Base error raised by the database logging engine."""


class CaseNotFoundError(DatabaseLoggingError):
    """Raised when an operation references a case that is not in the database."""


class DuplicateCaseError(DatabaseLoggingError):
    """Raised when trying to create a case that already exists."""


class DuplicateUserError(DatabaseLoggingError):
    """Raised when trying to register an email that already exists."""


class AuthenticationError(DatabaseLoggingError):
    """Raised when a login request cannot be authenticated."""


class DatabasePayloadTooLargeError(DatabaseLoggingError):
    """Raised when metadata/report JSON is too large for the intended metadata-only database."""


class OrientationConfirmationError(DatabaseLoggingError):
    """Raised when an orientation decision does not match the current proposal."""


class InitialAlignmentReviewError(DatabaseLoggingError):
    """Raised when an initial-alignment decision is stale or invalid."""


@dataclass(frozen=True)
class CaseStatusResult:
    """Compact case status returned to the API layer."""

    case_id: str
    status: str
    updated_at_utc: str

    def to_dict(self) -> dict[str, str]:
        return {
            "case_id": self.case_id,
            "status": self.status,
            "updated_at_utc": self.updated_at_utc,
        }


class DatabaseLoggingEngine:
    """
    SQLite MVP database layer for case paths, statuses, metadata summaries, jobs, and regions.

    This engine intentionally stores only metadata and file paths. Full MRI volumes,
    atlas labels, transformed labels, previews, and reports remain in backend storage folders.
    """

    def __init__(
        self,
        *,
        database_path: str | Path,
        auto_initialize: bool = True,
        max_json_chars: int = 500_000,
    ) -> None:
        self.database_path = Path(database_path)
        self.max_json_chars = max_json_chars
        self._connection: sqlite3.Connection | None = None

        if self.max_json_chars <= 0:
            raise ValueError("max_json_chars must be greater than zero")
        if auto_initialize:
            self.initialize_schema()

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def initialize_schema(self) -> None:
        connection = self._connect()
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                name TEXT,
                display_name TEXT,
                email TEXT UNIQUE,
                password_hash TEXT,
                created_at_utc TEXT NOT NULL,
                last_login_at_utc TEXT,
                is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
            );

            CREATE TABLE IF NOT EXISTS cases (
                case_id TEXT PRIMARY KEY,
                user_id TEXT,
                case_name TEXT,
                original_filename TEXT NOT NULL,
                uploaded_file_path TEXT NOT NULL,
                uploaded_at_utc TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS uploaded_files (
                file_id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                file_role TEXT NOT NULL CHECK (
                    file_role IN ('MRI_NIFTI', 'BRAIN_MASK', 'JSON_METADATA')
                ),
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                is_required INTEGER NOT NULL CHECK (is_required IN (0, 1)),
                upload_status TEXT NOT NULL,
                uploaded_at_utc TEXT NOT NULL,
                UNIQUE(case_id, file_role),
                FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS mouse_metadata (
                case_id TEXT PRIMARY KEY,
                strain TEXT NOT NULL,
                acquisition_context TEXT NOT NULL DEFAULT 'in_vivo',
                age_value INTEGER,
                age_unit TEXT,
                sex TEXT,
                condition TEXT,
                imaging_type TEXT NOT NULL,
                contrast_agent INTEGER NOT NULL CHECK (contrast_agent IN (0, 1)),
                skull_stripped INTEGER NOT NULL CHECK (skull_stripped IN (0, 1)),
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS nifti_metadata (
                file_id INTEGER PRIMARY KEY,
                metadata_json TEXT NOT NULL,
                dimensions_json TEXT NOT NULL,
                spacing_json TEXT NOT NULL,
                affine_matrix_json TEXT NOT NULL,
                orientation_json TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (file_id) REFERENCES uploaded_files(file_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS mask_metadata (
                file_id INTEGER PRIMARY KEY,
                metadata_json TEXT NOT NULL,
                is_binary INTEGER NOT NULL CHECK (is_binary IN (0, 1)),
                shape_matches_mri INTEGER NOT NULL CHECK (shape_matches_mri IN (0, 1)),
                spacing_matches_mri INTEGER NOT NULL CHECK (spacing_matches_mri IN (0, 1)),
                orientation_matches_mri INTEGER NOT NULL CHECK (orientation_matches_mri IN (0, 1)),
                affine_matches_mri INTEGER NOT NULL CHECK (affine_matches_mri IN (0, 1)),
                foreground_fraction REAL,
                is_valid_mask INTEGER NOT NULL CHECK (is_valid_mask IN (0, 1)),
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (file_id) REFERENCES uploaded_files(file_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS json_metadata (
                file_id INTEGER PRIMARY KEY,
                is_valid_json INTEGER NOT NULL CHECK (is_valid_json IN (0, 1)),
                extracted_fields_json TEXT,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (file_id) REFERENCES uploaded_files(file_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS atlas_references (
                reference_id TEXT PRIMARY KEY,
                atlas_name TEXT NOT NULL,
                atlas_version TEXT NOT NULL,
                atlas_orientation TEXT NOT NULL,
                source_resolution_um_json TEXT NOT NULL,
                working_resolution_um_json TEXT NOT NULL,
                shape_json TEXT NOT NULL,
                fingerprint_sha256 TEXT NOT NULL UNIQUE,
                citation TEXT,
                reference_path TEXT NOT NULL,
                annotation_path TEXT NOT NULL,
                hemispheres_path TEXT NOT NULL,
                terminology_path TEXT NOT NULL,
                region_count INTEGER NOT NULL CHECK (region_count > 0),
                annotation_label_count INTEGER NOT NULL CHECK (annotation_label_count > 0),
                is_locked INTEGER NOT NULL DEFAULT 1 CHECK (is_locked IN (0, 1)),
                is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
                validated_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS atlas_regions (
                atlas_region_key INTEGER PRIMARY KEY AUTOINCREMENT,
                reference_id TEXT NOT NULL,
                ontology_identifier INTEGER NOT NULL,
                annotation_value INTEGER NOT NULL,
                name TEXT NOT NULL,
                acronym TEXT,
                parent_identifier INTEGER,
                parent_region_key INTEGER,
                root_identifier_path TEXT,
                color TEXT,
                present_in_annotation INTEGER CHECK (
                    present_in_annotation IS NULL OR present_in_annotation IN (0, 1)
                ),
                UNIQUE(reference_id, ontology_identifier),
                UNIQUE(reference_id, annotation_value),
                FOREIGN KEY (reference_id) REFERENCES atlas_references(reference_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (parent_region_key) REFERENCES atlas_regions(atlas_region_key)
                    ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS registration_runs (
                run_id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL,
                reference_id TEXT NOT NULL,
                route TEXT NOT NULL,
                run_signature TEXT,
                continuation_signature TEXT,
                attempt_number INTEGER NOT NULL DEFAULT 1 CHECK (attempt_number > 0),
                mri_file_id INTEGER,
                mask_file_id INTEGER,
                json_file_id INTEGER,
                approved_affine_candidate TEXT,
                selected_deformable_candidate TEXT,
                status TEXT NOT NULL,
                labels_status TEXT NOT NULL DEFAULT 'pending' CHECK (
                    labels_status IN ('pending', 'released', 'withheld', 'failed')
                ),
                output_directory TEXT,
                harmonization_report_path TEXT,
                summary_path TEXT,
                failure_reason TEXT,
                started_at_utc TEXT NOT NULL,
                completed_at_utc TEXT,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE,
                FOREIGN KEY (reference_id) REFERENCES atlas_references(reference_id),
                FOREIGN KEY (mri_file_id) REFERENCES uploaded_files(file_id),
                FOREIGN KEY (mask_file_id) REFERENCES uploaded_files(file_id),
                FOREIGN KEY (json_file_id) REFERENCES uploaded_files(file_id)
            );

            CREATE INDEX IF NOT EXISTS idx_registration_runs_case
                ON registration_runs(case_id, started_at_utc);
            CREATE INDEX IF NOT EXISTS idx_registration_runs_reference
                ON registration_runs(reference_id);

            CREATE TABLE IF NOT EXISTS registration_candidates (
                candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                stage TEXT NOT NULL CHECK (stage IN ('affine', 'deformable')),
                candidate_name TEXT NOT NULL,
                variant_name TEXT,
                score REAL,
                qc_status TEXT,
                accepted INTEGER CHECK (accepted IS NULL OR accepted IN (0, 1)),
                rejection_reasons_json TEXT,
                artifact_directory TEXT,
                evidence_json TEXT,
                created_at_utc TEXT NOT NULL,
                UNIQUE(run_id, stage, candidate_name),
                FOREIGN KEY (run_id) REFERENCES registration_runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS registration_qc (
                run_id TEXT PRIMARY KEY,
                labels_released INTEGER NOT NULL CHECK (labels_released IN (0, 1)),
                whole_brain_dice REAL,
                whole_brain_jaccard REAL,
                foreground_precision REAL,
                foreground_recall REAL,
                gradient_magnitude_correlation REAL,
                inverse_consistency_p95_mm REAL,
                sd_log_jacobian REAL,
                nonpositive_jacobian_fraction REAL,
                ensemble_size INTEGER,
                strict_majority_voxel_fraction REAL,
                released_foreground_fraction REAL,
                withholding_reasons_json TEXT,
                metrics_json TEXT,
                evaluated_at_utc TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES registration_runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS registration_artifacts (
                artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                artifact_role TEXT NOT NULL,
                file_path TEXT NOT NULL,
                sha256 TEXT,
                size_bytes INTEGER,
                media_type TEXT,
                is_user_visible INTEGER NOT NULL DEFAULT 0 CHECK (is_user_visible IN (0, 1)),
                created_at_utc TEXT NOT NULL,
                UNIQUE(run_id, artifact_role),
                FOREIGN KEY (run_id) REFERENCES registration_runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS case_region_results (
                run_id TEXT NOT NULL,
                atlas_region_key INTEGER NOT NULL,
                raw_consensus_voxels INTEGER,
                released_voxels INTEGER,
                volume_mm3 REAL,
                confidence TEXT,
                candidate_presence_count INTEGER,
                mean_vote_fraction REAL,
                strict_majority_coverage_fraction REAL,
                median_candidate_dice_to_consensus REAL,
                minimum_candidate_dice_to_consensus REAL,
                region_confidence_qualified INTEGER CHECK (
                    region_confidence_qualified IS NULL
                    OR region_confidence_qualified IN (0, 1)
                ),
                user_visible INTEGER NOT NULL DEFAULT 0 CHECK (user_visible IN (0, 1)),
                reasons_json TEXT,
                PRIMARY KEY (run_id, atlas_region_key),
                FOREIGN KEY (run_id) REFERENCES registration_runs(run_id) ON DELETE CASCADE,
                FOREIGN KEY (atlas_region_key) REFERENCES atlas_regions(atlas_region_key)
            );

            CREATE TABLE IF NOT EXISTS processing_jobs (
                job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                run_id TEXT,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE,
                FOREIGN KEY (run_id) REFERENCES registration_runs(run_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS case_results (
                case_id TEXT PRIMARY KEY,
                validation_report_json TEXT,
                preprocessing_summary_json TEXT,
                registration_summary_json TEXT,
                label_transformation_summary_json TEXT,
                preprocessed_mri_path TEXT,
                registered_mri_path TEXT,
                transformed_labels_path TEXT,
                forward_transform_paths_json TEXT,
                inverse_transform_paths_json TEXT,
                similarity_metric REAL,
                export_paths_json TEXT,
                published_registration_run_id TEXT,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE,
                FOREIGN KEY (published_registration_run_id)
                    REFERENCES registration_runs(run_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS orientation_confirmations (
                case_id TEXT PRIMARY KEY,
                proposal_signature TEXT NOT NULL,
                proposal_json TEXT NOT NULL,
                confirmed INTEGER CHECK (confirmed IN (0, 1)),
                confirmed_at_utc TEXT,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (case_id) REFERENCES cases(case_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS initial_alignment_reviews (
                review_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL UNIQUE,
                run_signature TEXT NOT NULL,
                reference_fingerprint TEXT NOT NULL,
                status TEXT NOT NULL,
                harmonization_json TEXT,
                plan_json TEXT,
                output_directory TEXT,
                report_path TEXT,
                selected_candidate_id INTEGER,
                accepted INTEGER CHECK (accepted IN (0, 1)),
                failure_reason TEXT,
                prepared_at_utc TEXT,
                decided_at_utc TEXT,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES registration_runs(run_id) ON DELETE CASCADE,
                FOREIGN KEY (selected_candidate_id)
                    REFERENCES registration_candidates(candidate_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS regions (
                region_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                acronym TEXT,
                parent TEXT,
                color TEXT
            );

            DROP TABLE IF EXISTS case_notes;

            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique
                ON users(email)
                WHERE email IS NOT NULL;
            """
        )
        self._ensure_column(connection, "users", "name", "TEXT")
        self._ensure_column(connection, "users", "password_hash", "TEXT")
        self._ensure_column(connection, "users", "last_login_at_utc", "TEXT")
        self._ensure_column(
            connection,
            "users",
            "is_active",
            "INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))",
        )
        self._ensure_column(connection, "cases", "case_name", "TEXT")
        self._ensure_column(
            connection,
            "mouse_metadata",
            "acquisition_context",
            "TEXT NOT NULL DEFAULT 'in_vivo'",
        )
        self._ensure_column(
            connection,
            "processing_jobs",
            "run_id",
            "TEXT REFERENCES registration_runs(run_id) ON DELETE SET NULL",
        )
        self._ensure_column(
            connection,
            "case_results",
            "published_registration_run_id",
            "TEXT REFERENCES registration_runs(run_id) ON DELETE SET NULL",
        )
        self._backfill_uploaded_files_from_cases(connection)
        self._migrate_file_metadata_tables(connection)
        self._ensure_column(
            connection,
            "registration_runs",
            "mri_file_id",
            "INTEGER REFERENCES uploaded_files(file_id)",
        )
        self._ensure_column(
            connection,
            "registration_runs",
            "mask_file_id",
            "INTEGER REFERENCES uploaded_files(file_id)",
        )
        self._ensure_column(
            connection,
            "registration_runs",
            "json_file_id",
            "INTEGER REFERENCES uploaded_files(file_id)",
        )
        self._backfill_registration_run_files(connection)
        self._migrate_initial_alignment_reviews(connection)
        connection.commit()

    def create_user(
        self,
        *,
        user_id: str,
        display_name: str | None = None,
        email: str | None = None,
    ) -> None:
        clean_user_id = self._required_text(user_id, "user_id")
        now = self._now()
        self._connect().execute(
            """
            INSERT INTO users (user_id, name, display_name, email, created_at_utc)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                name = excluded.name,
                display_name = excluded.display_name,
                email = excluded.email
            """,
            (clean_user_id, display_name, display_name, self._normalized_email(email), now),
        )
        self._connect().commit()

    def create_user_account(self, *, name: str, email: str, password: str) -> dict[str, str]:
        clean_name = self._required_text(name, "name")
        clean_email = self._required_email(email)
        clean_password = self._required_password(password)
        user_id = uuid4().hex
        now = self._now()
        try:
            self._connect().execute(
                """
                INSERT INTO users (
                    user_id, name, display_name, email, password_hash,
                    created_at_utc, is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    user_id,
                    clean_name,
                    clean_name,
                    clean_email,
                    self._hash_password(clean_password),
                    now,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateUserError("A user with this email already exists") from exc

        self._connect().commit()
        return {
            "user_id": user_id,
            "name": clean_name,
            "email": clean_email,
            "created_at_utc": now,
        }

    def authenticate_user(self, *, email: str, password: str) -> dict[str, str]:
        clean_email = self._required_email(email)
        clean_password = self._required_text(password, "password")
        row = self._connect().execute(
            """
            SELECT user_id, name, display_name, email, password_hash, created_at_utc, is_active
            FROM users
            WHERE email = ?
            """,
            (clean_email,),
        ).fetchone()
        if row is None or not bool(row["is_active"]) or not row["password_hash"]:
            raise AuthenticationError("Email or password is incorrect")
        if not self._verify_password(clean_password, row["password_hash"]):
            raise AuthenticationError("Email or password is incorrect")

        now = self._now()
        self._connect().execute(
            "UPDATE users SET last_login_at_utc = ? WHERE user_id = ?",
            (now, row["user_id"]),
        )
        self._connect().commit()
        return {
            "user_id": row["user_id"],
            "name": row["name"] or row["display_name"] or "",
            "email": row["email"],
            "created_at_utc": row["created_at_utc"],
            "last_login_at_utc": now,
        }

    def create_uploaded_case(
        self,
        *,
        case_id: str,
        user_id: str | None = None,
        original_filename: str,
        stored_file_path: str,
        uploaded_at_utc: datetime,
        status: str,
        case_name: str | None = None,
        brain_mask_filename: str | None = None,
        brain_mask_file_path: str | None = None,
        json_metadata_filename: str | None = None,
        json_metadata_file_path: str | None = None,
        mouse_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        clean_case_id = self._required_case_id(case_id)
        clean_user_id = self._optional_text(user_id)
        clean_case_name = self._optional_text(case_name) or self._required_text(
            original_filename,
            "original_filename",
        )
        now = self._now()
        try:
            self._connect().execute(
                """
                INSERT INTO cases (
                    case_id, user_id, case_name, original_filename, uploaded_file_path, uploaded_at_utc,
                    status, created_at_utc, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_case_id,
                    clean_user_id,
                    clean_case_name,
                    self._required_text(original_filename, "original_filename"),
                    self._required_text(stored_file_path, "stored_file_path"),
                    self._datetime_to_text(uploaded_at_utc),
                    self._required_text(status, "status"),
                    now,
                    now,
                ),
            )
        except sqlite3.IntegrityError as exc:
            if "FOREIGN KEY" in str(exc).upper():
                raise DatabaseLoggingError(f"User does not exist: {clean_user_id}") from exc
            raise DuplicateCaseError(f"Case already exists: {clean_case_id}") from exc

        self._record_uploaded_file(
            case_id=clean_case_id,
            file_role=MRI_FILE_ROLE,
            filename=original_filename,
            file_path=stored_file_path,
            is_required=True,
            upload_status=status,
            uploaded_at_utc=uploaded_at_utc,
        )
        if brain_mask_filename is not None or brain_mask_file_path is not None:
            self._record_uploaded_file(
                case_id=clean_case_id,
                file_role=BRAIN_MASK_FILE_ROLE,
                filename=self._required_text(brain_mask_filename, "brain_mask_filename"),
                file_path=self._required_text(brain_mask_file_path, "brain_mask_file_path"),
                is_required=True,
                upload_status=status,
                uploaded_at_utc=uploaded_at_utc,
            )
        if json_metadata_filename is not None or json_metadata_file_path is not None:
            self._record_uploaded_file(
                case_id=clean_case_id,
                file_role=JSON_METADATA_FILE_ROLE,
                filename=self._required_text(json_metadata_filename, "json_metadata_filename"),
                file_path=self._required_text(json_metadata_file_path, "json_metadata_file_path"),
                is_required=False,
                upload_status=status,
                uploaded_at_utc=uploaded_at_utc,
            )
        if mouse_metadata is not None:
            self.save_mouse_metadata(case_id=clean_case_id, mouse_metadata=mouse_metadata, commit=False)

        self._ensure_case_results_row(clean_case_id)
        self._log_job(clean_case_id, "upload", status)
        self._connect().commit()

    def save_mouse_metadata(
        self,
        *,
        case_id: str,
        mouse_metadata: Mapping[str, Any],
        commit: bool = True,
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        now = self._now()
        self._connect().execute(
            """
            INSERT INTO mouse_metadata (
                case_id, strain, acquisition_context, age_value, age_unit, sex,
                condition, imaging_type, contrast_agent, skull_stripped, updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(case_id) DO UPDATE SET
                strain = excluded.strain,
                acquisition_context = excluded.acquisition_context,
                age_value = excluded.age_value,
                age_unit = excluded.age_unit,
                sex = excluded.sex,
                condition = excluded.condition,
                imaging_type = excluded.imaging_type,
                contrast_agent = excluded.contrast_agent,
                skull_stripped = excluded.skull_stripped,
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                clean_case_id,
                self._required_text(mouse_metadata.get("strain"), "strain"),
                self._required_text(
                    mouse_metadata.get("acquisition_context") or "in_vivo",
                    "acquisition_context",
                ),
                self._optional_int(mouse_metadata.get("age_value")),
                self._optional_text(mouse_metadata.get("age_unit")),
                self._optional_text(mouse_metadata.get("sex")),
                self._optional_text(mouse_metadata.get("condition")),
                self._required_text(mouse_metadata.get("imaging_type"), "imaging_type"),
                self._bool_to_int(mouse_metadata.get("contrast_agent")),
                self._bool_to_int(mouse_metadata.get("skull_stripped")),
                now,
            ),
        )
        if commit:
            self._connect().commit()

    def save_mask_metadata(
        self,
        *,
        case_id: str,
        mask_metadata: Mapping[str, Any],
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        file_id = self._required_uploaded_file_id(
            case_id=clean_case_id,
            file_role=BRAIN_MASK_FILE_ROLE,
        )
        now = self._now()
        self._connect().execute(
            """
            INSERT INTO mask_metadata (
                file_id, metadata_json, is_binary, shape_matches_mri,
                spacing_matches_mri, orientation_matches_mri, affine_matches_mri,
                foreground_fraction, is_valid_mask, updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_id) DO UPDATE SET
                metadata_json = excluded.metadata_json,
                is_binary = excluded.is_binary,
                shape_matches_mri = excluded.shape_matches_mri,
                spacing_matches_mri = excluded.spacing_matches_mri,
                orientation_matches_mri = excluded.orientation_matches_mri,
                affine_matches_mri = excluded.affine_matches_mri,
                foreground_fraction = excluded.foreground_fraction,
                is_valid_mask = excluded.is_valid_mask,
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                file_id,
                self._json_dumps(dict(mask_metadata), "mask_metadata"),
                self._bool_to_int(mask_metadata.get("is_binary")),
                self._bool_to_int(mask_metadata.get("shape_matches_mri")),
                self._bool_to_int(mask_metadata.get("spacing_matches_mri")),
                self._bool_to_int(mask_metadata.get("orientation_matches_mri")),
                self._bool_to_int(mask_metadata.get("affine_matches_mri")),
                self._optional_float(mask_metadata.get("foreground_fraction")),
                self._bool_to_int(mask_metadata.get("is_valid_mask")),
                now,
            ),
        )
        self._connect().commit()

    def save_json_metadata(
        self,
        *,
        case_id: str,
        json_file_path: str,
        is_valid_json: bool,
        extracted_fields: Mapping[str, Any] | list[Any] | None = None,
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        file_row = self._uploaded_file(
            case_id=clean_case_id,
            file_role=JSON_METADATA_FILE_ROLE,
        )
        if file_row is None:
            raise DatabaseLoggingError(
                f"Case {clean_case_id} has no uploaded JSON metadata file"
            )
        clean_json_path = self._required_text(json_file_path, "json_file_path")
        if clean_json_path != str(file_row["file_path"]):
            raise DatabaseLoggingError(
                "JSON metadata must describe the exact uploaded JSON file"
            )
        file_id = int(file_row["file_id"])
        now = self._now()
        self._connect().execute(
            """
            INSERT INTO json_metadata (
                file_id, is_valid_json, extracted_fields_json, updated_at_utc
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(file_id) DO UPDATE SET
                is_valid_json = excluded.is_valid_json,
                extracted_fields_json = excluded.extracted_fields_json,
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                file_id,
                self._bool_to_int(is_valid_json),
                self._json_dumps(extracted_fields, "json_metadata")
                if extracted_fields is not None
                else None,
                now,
            ),
        )
        self._connect().commit()

    def save_validation_report(
        self,
        *,
        case_id: str,
        status: str,
        validation_report: dict[str, Any],
        metadata_summary: dict[str, Any],
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        now = self._now()
        metadata_json = self._json_dumps(metadata_summary, "metadata_summary")
        validation_json = self._json_dumps(validation_report, "validation_report")

        self._update_case_status(clean_case_id, status, now)
        self._ensure_case_results_row(clean_case_id)
        self._connect().execute(
            """
            UPDATE case_results
            SET validation_report_json = ?, updated_at_utc = ?
            WHERE case_id = ?
            """,
            (validation_json, now, clean_case_id),
        )
        self._connect().execute(
            """
            INSERT INTO nifti_metadata (
                file_id, metadata_json, dimensions_json, spacing_json,
                affine_matrix_json, orientation_json, updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_id) DO UPDATE SET
                metadata_json = excluded.metadata_json,
                dimensions_json = excluded.dimensions_json,
                spacing_json = excluded.spacing_json,
                affine_matrix_json = excluded.affine_matrix_json,
                orientation_json = excluded.orientation_json,
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                self._required_uploaded_file_id(
                    case_id=clean_case_id,
                    file_role=MRI_FILE_ROLE,
                ),
                metadata_json,
                self._json_dumps(metadata_summary.get("dimensions", []), "dimensions"),
                self._json_dumps(metadata_summary.get("spacing", []), "spacing"),
                self._json_dumps(metadata_summary.get("affine_matrix", []), "affine_matrix"),
                self._json_dumps(metadata_summary.get("orientation", []), "orientation"),
                now,
            ),
        )
        self._log_job(clean_case_id, "validation", status)
        self._connect().commit()

    def save_orientation_proposal(
        self,
        *,
        case_id: str,
        proposal: Mapping[str, Any],
        status: str = "Awaiting Orientation Confirmation",
    ) -> None:
        """Store a file-bound orientation proposal and require a new user decision."""
        clean_case_id = self._existing_case_id(case_id)
        signature = self._required_text(proposal.get("signature"), "proposal_signature")
        proposal_json = self._json_dumps(dict(proposal), "orientation_proposal")
        now = self._now()
        self._connect().execute(
            """
            INSERT INTO orientation_confirmations (
                case_id, proposal_signature, proposal_json, confirmed,
                confirmed_at_utc, updated_at_utc
            )
            VALUES (?, ?, ?, NULL, NULL, ?)
            ON CONFLICT(case_id) DO UPDATE SET
                proposal_signature = excluded.proposal_signature,
                proposal_json = excluded.proposal_json,
                confirmed = CASE
                    WHEN orientation_confirmations.proposal_signature = excluded.proposal_signature
                    THEN orientation_confirmations.confirmed
                    ELSE NULL
                END,
                confirmed_at_utc = CASE
                    WHEN orientation_confirmations.proposal_signature = excluded.proposal_signature
                    THEN orientation_confirmations.confirmed_at_utc
                    ELSE NULL
                END,
                updated_at_utc = excluded.updated_at_utc
            """,
            (clean_case_id, signature, proposal_json, now),
        )
        existing = self._connect().execute(
            "SELECT confirmed FROM orientation_confirmations WHERE case_id = ?",
            (clean_case_id,),
        ).fetchone()
        if existing is None or existing["confirmed"] is None:
            self._update_case_status(clean_case_id, status, now)
            self._log_job(clean_case_id, "orientation_confirmation", status)
        self._connect().commit()

    def save_orientation_confirmation(
        self,
        *,
        case_id: str,
        proposal_signature: str,
        confirmed: bool,
    ) -> dict[str, Any]:
        """Record the user's decision only for the exact proposal they reviewed."""
        clean_case_id = self._existing_case_id(case_id)
        clean_signature = self._required_text(proposal_signature, "proposal_signature")
        row = self._connect().execute(
            """
            SELECT proposal_signature
            FROM orientation_confirmations
            WHERE case_id = ?
            """,
            (clean_case_id,),
        ).fetchone()
        if row is None:
            raise OrientationConfirmationError(
                "No orientation proposal exists for this case"
            )
        if row["proposal_signature"] != clean_signature:
            raise OrientationConfirmationError(
                "The orientation proposal is stale; reload the case before deciding"
            )

        now = self._now()
        next_status = "Validated" if confirmed else "Orientation Rejected"
        self._connect().execute(
            """
            UPDATE orientation_confirmations
            SET confirmed = ?, confirmed_at_utc = ?, updated_at_utc = ?
            WHERE case_id = ?
            """,
            (self._bool_to_int(confirmed), now, now, clean_case_id),
        )
        self._update_case_status(clean_case_id, next_status, now)
        self._log_job(
            clean_case_id,
            "orientation_confirmation",
            next_status,
            "User confirmed the displayed orientation"
            if confirmed
            else "User rejected the displayed orientation",
        )
        self._connect().commit()
        result = self.get_orientation_confirmation(case_id=clean_case_id)
        if result is None:
            raise OrientationConfirmationError("Orientation decision could not be stored")
        return result

    def get_orientation_confirmation(self, *, case_id: str) -> dict[str, Any] | None:
        clean_case_id = self._existing_case_id(case_id)
        row = self._connect().execute(
            """
            SELECT proposal_signature, proposal_json, confirmed,
                   confirmed_at_utc, updated_at_utc
            FROM orientation_confirmations
            WHERE case_id = ?
            """,
            (clean_case_id,),
        ).fetchone()
        if row is None:
            return None
        confirmed = None if row["confirmed"] is None else bool(row["confirmed"])
        return {
            "proposal": self._json_loads(row["proposal_json"]),
            "proposal_signature": row["proposal_signature"],
            "confirmed": confirmed,
            "status": "pending" if confirmed is None else "confirmed" if confirmed else "rejected",
            "confirmed_at_utc": row["confirmed_at_utc"],
            "updated_at_utc": row["updated_at_utc"],
        }

    def start_initial_alignment_review(
        self,
        *,
        case_id: str,
        run_signature: str,
        reference_fingerprint: str,
    ) -> dict[str, Any]:
        clean_case_id = self._existing_case_id(case_id)
        clean_signature = self._required_text(run_signature, "run_signature")
        clean_fingerprint = self._required_text(
            reference_fingerprint, "reference_fingerprint"
        )
        reference = self._connect().execute(
            """
            SELECT reference_id FROM atlas_references
            WHERE fingerprint_sha256 = ? AND is_active = 1
            """,
            (clean_fingerprint,),
        ).fetchone()
        if reference is None:
            raise InitialAlignmentReviewError(
                "The active locked atlas reference is not registered in the database"
            )
        run = self.create_registration_run(
            case_id=clean_case_id,
            reference_id=str(reference["reference_id"]),
            route="perens_gubra_harmonized",
            run_signature=clean_signature,
            continuation_signature=None,
            approved_affine_candidate=None,
            output_directory=None,
            status="Preparing Initial Alignment",
            log_job=False,
        )
        run_id = str(run["run_id"])
        review_id = uuid4().hex
        now = self._now()
        try:
            self._connect().execute(
                """
                INSERT INTO initial_alignment_reviews (
                    review_id, run_id, run_signature, reference_fingerprint,
                    status, accepted, updated_at_utc
                )
                VALUES (?, ?, ?, ?, 'preparing', NULL, ?)
                """,
                (
                    review_id,
                    run_id,
                    clean_signature,
                    clean_fingerprint,
                    now,
                ),
            )
        except Exception:
            self._connect().execute(
                "DELETE FROM registration_runs WHERE run_id = ?",
                (run_id,),
            )
            self._connect().commit()
            raise
        self._update_case_status(clean_case_id, "Preparing Initial Alignment", now)
        self._log_job(
            clean_case_id,
            "initial_alignment",
            "Preparing Initial Alignment",
            run_id=run_id,
        )
        self._connect().commit()
        result = self.get_initial_alignment_review(case_id=clean_case_id)
        if result is None:
            raise InitialAlignmentReviewError(
                "Initial-alignment review could not be created"
            )
        return result

    def save_initial_alignment_result(
        self,
        *,
        case_id: str,
        run_signature: str,
        status: str,
        candidates: list[dict[str, Any]],
        harmonization: dict[str, Any],
        plan: dict[str, Any],
        output_directory: str,
        report_path: str,
        failure_reason: str | None = None,
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        clean_signature = self._required_text(run_signature, "run_signature")
        clean_status = self._required_text(status, "alignment_status").casefold()
        if clean_status not in {"ready", "failed"}:
            raise InitialAlignmentReviewError("Initial-alignment result status is invalid")
        row = self._initial_alignment_review_row(case_id=clean_case_id)
        if row is None or row["run_signature"] != clean_signature:
            raise InitialAlignmentReviewError(
                "Initial-alignment result does not match the active signed run"
            )
        now = self._now()
        case_status = (
            "Awaiting Initial Alignment Review"
            if clean_status == "ready"
            else "Initial Alignment Failed"
        )
        run_id = str(row["run_id"])
        self.replace_registration_candidates(
            run_id=run_id,
            stage="affine",
            candidates=candidates,
        )
        self._connect().execute(
            """
            UPDATE initial_alignment_reviews
            SET status = ?, harmonization_json = ?, plan_json = ?,
                output_directory = ?, report_path = ?, failure_reason = ?,
                prepared_at_utc = ?, updated_at_utc = ?
            WHERE review_id = ?
            """,
            (
                clean_status,
                self._json_dumps(harmonization, "initial_alignment_harmonization"),
                self._json_dumps(plan, "initial_alignment_plan"),
                self._required_text(output_directory, "output_directory"),
                self._required_text(report_path, "report_path"),
                self._optional_text(failure_reason),
                now,
                now,
                row["review_id"],
            ),
        )
        self._connect().execute(
            """
            UPDATE registration_runs
            SET status = ?, output_directory = ?, failure_reason = ?,
                labels_status = CASE WHEN ? = 'failed' THEN 'failed' ELSE 'pending' END,
                completed_at_utc = CASE WHEN ? = 'failed' THEN ? ELSE NULL END,
                updated_at_utc = ?
            WHERE run_id = ?
            """,
            (
                case_status,
                self._required_text(output_directory, "output_directory"),
                self._optional_text(failure_reason),
                clean_status,
                clean_status,
                now,
                now,
                run_id,
            ),
        )
        self._update_case_status(clean_case_id, case_status, now)
        self._log_job(
            clean_case_id,
            "initial_alignment",
            case_status,
            failure_reason,
            run_id=run_id,
        )
        self._connect().commit()

    def save_initial_alignment_failure(
        self,
        *,
        case_id: str,
        run_signature: str,
        failure_reason: str,
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        clean_signature = self._required_text(run_signature, "run_signature")
        reason = self._required_text(failure_reason, "failure_reason")
        row = self._initial_alignment_review_row(case_id=clean_case_id)
        if row is None or row["run_signature"] != clean_signature:
            raise InitialAlignmentReviewError(
                "Initial-alignment failure does not match the active signed run"
            )
        now = self._now()
        self._connect().execute(
            """
            UPDATE initial_alignment_reviews
            SET status = 'failed', failure_reason = ?, updated_at_utc = ?
            WHERE review_id = ?
            """,
            (reason, now, row["review_id"]),
        )
        self._connect().execute(
            """
            UPDATE registration_runs
            SET status = 'Initial Alignment Failed', labels_status = 'failed',
                failure_reason = ?, completed_at_utc = ?, updated_at_utc = ?
            WHERE run_id = ?
            """,
            (reason, now, now, row["run_id"]),
        )
        self._update_case_status(clean_case_id, "Initial Alignment Failed", now)
        self._log_job(
            clean_case_id,
            "initial_alignment",
            "Initial Alignment Failed",
            reason,
            run_id=row["run_id"],
        )
        self._connect().commit()

    def save_initial_alignment_decision(
        self,
        *,
        case_id: str,
        run_signature: str,
        accepted: bool,
        candidate_name: str | None = None,
    ) -> dict[str, Any]:
        clean_case_id = self._existing_case_id(case_id)
        clean_signature = self._required_text(run_signature, "run_signature")
        row = self._initial_alignment_review_row(case_id=clean_case_id)
        if row is None:
            raise InitialAlignmentReviewError(
                "No initial-alignment review exists for this case"
            )
        if row["run_signature"] != clean_signature:
            raise InitialAlignmentReviewError(
                "The initial-alignment review is stale; reload the case before deciding"
            )
        if row["status"] not in {"ready", "accepted", "rejected"}:
            raise InitialAlignmentReviewError(
                "Initial-alignment candidates are not ready for a decision"
            )
        selected_name = self._optional_text(candidate_name)
        candidates = self.list_registration_candidates(run_id=row["run_id"])
        selected_candidate_id: int | None = None
        if accepted:
            if selected_name is None:
                raise InitialAlignmentReviewError(
                    "An accepted initial alignment requires a candidate"
                )
            candidate = next(
                (
                    item
                    for item in candidates
                    if item.get("stage") == "affine"
                    and item.get("candidate_name") == selected_name
                ),
                None,
            )
            if candidate is None or not candidate.get("accepted"):
                raise InitialAlignmentReviewError(
                    "The selected initial alignment is not a QC-approved candidate"
                )
            selected_candidate_id = int(candidate["candidate_id"])
        else:
            selected_name = None

        now = self._now()
        review_status = "accepted" if accepted else "rejected"
        case_status = (
            "Initial Alignment Approved"
            if accepted
            else "Initial Alignment Rejected"
        )
        self._connect().execute(
            """
            UPDATE initial_alignment_reviews
            SET status = ?, selected_candidate_id = ?, accepted = ?,
                decided_at_utc = ?, updated_at_utc = ?
            WHERE review_id = ?
            """,
            (
                review_status,
                selected_candidate_id,
                self._bool_to_int(accepted),
                now,
                now,
                row["review_id"],
            ),
        )
        self._connect().execute(
            """
            UPDATE registration_runs
            SET approved_affine_candidate = ?, status = ?,
                labels_status = CASE WHEN ? = 1 THEN 'pending' ELSE 'failed' END,
                failure_reason = CASE
                    WHEN ? = 1 THEN NULL
                    ELSE 'User rejected all affine candidates'
                END,
                completed_at_utc = CASE WHEN ? = 1 THEN NULL ELSE ? END,
                updated_at_utc = ?
            WHERE run_id = ?
            """,
            (
                selected_name,
                case_status,
                self._bool_to_int(accepted),
                self._bool_to_int(accepted),
                self._bool_to_int(accepted),
                now,
                now,
                row["run_id"],
            ),
        )
        self._update_case_status(clean_case_id, case_status, now)
        self._log_job(
            clean_case_id,
            "initial_alignment_review",
            case_status,
            f"User accepted {selected_name}" if accepted else "User rejected all candidates",
            run_id=row["run_id"],
        )
        self._connect().commit()
        result = self.get_initial_alignment_review(case_id=clean_case_id)
        if result is None:
            raise InitialAlignmentReviewError("Initial-alignment decision was not stored")
        return result

    def get_initial_alignment_review(self, *, case_id: str) -> dict[str, Any] | None:
        clean_case_id = self._existing_case_id(case_id)
        row = self._initial_alignment_review_row(case_id=clean_case_id)
        if row is None:
            return None
        accepted = None if row["accepted"] is None else bool(row["accepted"])
        candidates = [
            dict(candidate.get("evidence") or {})
            for candidate in self.list_registration_candidates(run_id=row["run_id"])
            if candidate.get("stage") == "affine"
        ]
        return {
            "review_id": row["review_id"],
            "run_id": row["run_id"],
            "run_signature": row["run_signature"],
            "reference_fingerprint": row["reference_fingerprint"],
            "status": row["status"],
            "candidates": candidates,
            "harmonization": self._json_loads(row["harmonization_json"]) or {},
            "plan": self._json_loads(row["plan_json"]) or {},
            "output_directory": row["output_directory"],
            "report_path": row["report_path"],
            "selected_candidate_name": row["selected_candidate_name"],
            "accepted": accepted,
            "failure_reason": row["failure_reason"],
            "prepared_at_utc": row["prepared_at_utc"],
            "decided_at_utc": row["decided_at_utc"],
            "updated_at_utc": row["updated_at_utc"],
        }

    def _initial_alignment_review_row(self, *, case_id: str) -> sqlite3.Row | None:
        return self._connect().execute(
            """
            SELECT review.review_id, review.run_id, review.run_signature,
                   review.reference_fingerprint, review.status,
                   review.harmonization_json, review.plan_json,
                   review.output_directory, review.report_path,
                   review.selected_candidate_id,
                   selected.candidate_name AS selected_candidate_name,
                   review.accepted, review.failure_reason,
                   review.prepared_at_utc, review.decided_at_utc,
                   review.updated_at_utc
            FROM initial_alignment_reviews AS review
            JOIN registration_runs AS run ON run.run_id = review.run_id
            LEFT JOIN registration_candidates AS selected
              ON selected.candidate_id = review.selected_candidate_id
            WHERE run.case_id = ?
            ORDER BY run.started_at_utc DESC, run.attempt_number DESC
            LIMIT 1
            """,
            (case_id,),
        ).fetchone()

    def save_preprocessed_result(
        self,
        *,
        case_id: str,
        preprocessed_file_path: str,
        status: str,
        preprocessing_summary: dict[str, Any],
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        now = self._now()
        self._update_case_status(clean_case_id, status, now)
        self._ensure_case_results_row(clean_case_id)
        self._connect().execute(
            """
            UPDATE case_results
            SET preprocessed_mri_path = ?, preprocessing_summary_json = ?, updated_at_utc = ?
            WHERE case_id = ?
            """,
            (
                self._required_text(preprocessed_file_path, "preprocessed_file_path"),
                self._json_dumps(preprocessing_summary, "preprocessing_summary"),
                now,
                clean_case_id,
            ),
        )
        self._log_job(clean_case_id, "preprocessing", status)
        self._connect().commit()

    def update_case_status(
        self,
        *,
        case_id: str,
        status: str,
        job_type: str,
        message: str | None = None,
        run_id: str | None = None,
    ) -> None:
        """Record an orchestration-level case status without storing voxel data."""
        clean_case_id = self._existing_case_id(case_id)
        clean_status = self._required_text(status, "status")
        clean_job_type = self._required_text(job_type, "job_type")
        now = self._now()
        self._update_case_status(clean_case_id, clean_status, now)
        clean_run_id = self._optional_text(run_id)
        if clean_run_id is not None:
            self._existing_run_id(clean_run_id)
        self._log_job(
            clean_case_id,
            clean_job_type,
            clean_status,
            message,
            run_id=clean_run_id,
        )
        self._connect().commit()

    def update_registration_status(
        self,
        *,
        case_id: str,
        status: str,
        message: str | None = None,
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        now = self._now()
        self._update_case_status(clean_case_id, status, now)
        self._log_job(clean_case_id, "registration", status, message)
        self._connect().commit()

    def save_registration_result(
        self,
        *,
        case_id: str,
        registered_mri_path: str,
        forward_transform_paths: list[str],
        inverse_transform_paths: list[str],
        status: str,
        registration_summary: dict[str, Any],
        similarity_metric: float | None,
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        now = self._now()
        self._update_case_status(clean_case_id, status, now)
        self._ensure_case_results_row(clean_case_id)
        self._connect().execute(
            """
            UPDATE case_results
            SET registered_mri_path = ?,
                forward_transform_paths_json = ?,
                inverse_transform_paths_json = ?,
                registration_summary_json = ?,
                similarity_metric = ?,
                updated_at_utc = ?
            WHERE case_id = ?
            """,
            (
                self._required_text(registered_mri_path, "registered_mri_path"),
                self._json_dumps(forward_transform_paths, "forward_transform_paths"),
                self._json_dumps(inverse_transform_paths, "inverse_transform_paths"),
                self._json_dumps(registration_summary, "registration_summary"),
                similarity_metric,
                now,
                clean_case_id,
            ),
        )
        self._log_job(clean_case_id, "registration", status)
        self._connect().commit()

    def update_label_transformation_status(
        self,
        *,
        case_id: str,
        status: str,
        message: str | None = None,
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        now = self._now()
        self._update_case_status(clean_case_id, status, now)
        self._log_job(clean_case_id, "label_transformation", status, message)
        self._connect().commit()

    def save_transformed_labels_result(
        self,
        *,
        case_id: str,
        transformed_labels_path: str,
        status: str,
        transformation_summary: dict[str, Any],
    ) -> None:
        clean_case_id = self._existing_case_id(case_id)
        now = self._now()
        self._update_case_status(clean_case_id, status, now)
        self._ensure_case_results_row(clean_case_id)
        self._connect().execute(
            """
            UPDATE case_results
            SET transformed_labels_path = ?,
                label_transformation_summary_json = ?,
                updated_at_utc = ?
            WHERE case_id = ?
            """,
            (
                self._required_text(transformed_labels_path, "transformed_labels_path"),
                self._json_dumps(transformation_summary, "transformation_summary"),
                now,
                clean_case_id,
            ),
        )
        self._log_job(clean_case_id, "label_transformation", status)
        self._connect().commit()

    def save_export_paths(self, *, case_id: str, export_paths: Mapping[str, str]) -> None:
        clean_case_id = self._existing_case_id(case_id)
        now = self._now()
        self._ensure_case_results_row(clean_case_id)
        self._connect().execute(
            """
            UPDATE case_results
            SET export_paths_json = ?, updated_at_utc = ?
            WHERE case_id = ?
            """,
            (self._json_dumps(dict(export_paths), "export_paths"), now, clean_case_id),
        )
        self._connect().commit()

    def get_transformed_labels_path(self, *, case_id: str) -> str | None:
        clean_case_id = self._existing_case_id(case_id)
        row = self._connect().execute(
            "SELECT transformed_labels_path FROM case_results WHERE case_id = ?",
            (clean_case_id,),
        ).fetchone()
        return row["transformed_labels_path"] if row is not None else None

    def get_viewer_file_paths(self, *, case_id: str) -> dict[str, str | None]:
        clean_case_id = self._existing_case_id(case_id)
        row = self._connect().execute(
            """
            SELECT c.uploaded_file_path, r.preprocessed_mri_path, r.registered_mri_path,
                   r.transformed_labels_path
            FROM cases c
            LEFT JOIN case_results r ON c.case_id = r.case_id
            WHERE c.case_id = ?
            """,
            (clean_case_id,),
        ).fetchone()
        if row is None:
            raise CaseNotFoundError(f"Case does not exist: {clean_case_id}")

        return {
            "mri_file_path": row["preprocessed_mri_path"] or row["uploaded_file_path"],
            "uploaded_file_path": row["uploaded_file_path"],
            "brain_mask_file_path": self.get_uploaded_file_path(
                case_id=clean_case_id,
                file_role=BRAIN_MASK_FILE_ROLE,
            ),
            "preprocessed_mri_path": row["preprocessed_mri_path"],
            "registered_mri_path": row["registered_mri_path"],
            "transformed_labels_path": row["transformed_labels_path"],
        }

    def get_uploaded_file_path(self, *, case_id: str, file_role: str) -> str | None:
        clean_case_id = self._existing_case_id(case_id)
        clean_file_role = self._required_text(file_role, "file_role")
        row = self._connect().execute(
            """
            SELECT file_path FROM uploaded_files
            WHERE case_id = ? AND file_role = ?
            """,
            (clean_case_id, clean_file_role),
        ).fetchone()
        return row["file_path"] if row is not None else None

    def get_case_status(self, *, case_id: str) -> CaseStatusResult:
        clean_case_id = self._existing_case_id(case_id)
        row = self._connect().execute(
            "SELECT case_id, status, updated_at_utc FROM cases WHERE case_id = ?",
            (clean_case_id,),
        ).fetchone()
        if row is None:
            raise CaseNotFoundError(f"Case does not exist: {clean_case_id}")

        return CaseStatusResult(
            case_id=row["case_id"],
            status=row["status"],
            updated_at_utc=row["updated_at_utc"],
        )

    def get_case_results(self, *, case_id: str) -> dict[str, Any]:
        clean_case_id = self._existing_case_id(case_id)
        row = self._connect().execute(
            """
            SELECT c.case_id, c.case_name, c.original_filename, c.uploaded_file_path, c.uploaded_at_utc,
                   c.status, c.created_at_utc, c.updated_at_utc,
                   r.validation_report_json, r.preprocessing_summary_json,
                   r.registration_summary_json, r.label_transformation_summary_json,
                   r.preprocessed_mri_path, r.registered_mri_path, r.transformed_labels_path,
                   r.forward_transform_paths_json, r.inverse_transform_paths_json,
                   r.similarity_metric, r.export_paths_json,
                   r.published_registration_run_id
            FROM cases c
            LEFT JOIN case_results r ON c.case_id = r.case_id
            WHERE c.case_id = ?
            """,
            (clean_case_id,),
        ).fetchone()
        if row is None:
            raise CaseNotFoundError(f"Case does not exist: {clean_case_id}")

        return {
            "case_id": row["case_id"],
            "case_name": row["case_name"] or row["original_filename"],
            "original_filename": row["original_filename"],
            "uploaded_file_path": row["uploaded_file_path"],
            "brain_mask_file_path": self.get_uploaded_file_path(
                case_id=clean_case_id,
                file_role=BRAIN_MASK_FILE_ROLE,
            ),
            "json_metadata_file_path": self.get_uploaded_file_path(
                case_id=clean_case_id,
                file_role=JSON_METADATA_FILE_ROLE,
            ),
            "uploaded_files": self._list_uploaded_files(clean_case_id),
            "mouse_metadata": self._get_mouse_metadata(clean_case_id),
            "mask_metadata": self._get_mask_metadata(clean_case_id),
            "json_metadata": self._get_json_metadata(clean_case_id),
            "uploaded_at_utc": row["uploaded_at_utc"],
            "status": row["status"],
            "created_at_utc": row["created_at_utc"],
            "updated_at_utc": row["updated_at_utc"],
            "metadata": self._get_nifti_metadata(clean_case_id),
            "validation_report": self._json_loads(row["validation_report_json"]),
            "orientation_confirmation": self.get_orientation_confirmation(case_id=clean_case_id),
            "initial_alignment_review": self.get_initial_alignment_review(case_id=clean_case_id),
            "preprocessing_summary": self._json_loads(row["preprocessing_summary_json"]),
            "registration_summary": self._json_loads(row["registration_summary_json"]),
            "label_transformation_summary": self._json_loads(row["label_transformation_summary_json"]),
            "preprocessed_mri_path": row["preprocessed_mri_path"],
            "registered_mri_path": row["registered_mri_path"],
            "transformed_labels_path": row["transformed_labels_path"],
            "forward_transform_paths": self._json_loads(row["forward_transform_paths_json"]) or [],
            "inverse_transform_paths": self._json_loads(row["inverse_transform_paths_json"]) or [],
            "similarity_metric": row["similarity_metric"],
            "export_paths": self._json_loads(row["export_paths_json"]) or {},
            "published_registration_run_id": row["published_registration_run_id"],
            "registration_runs": self.list_registration_runs(case_id=clean_case_id),
        }

    def list_cases(self, *, user_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        clean_user_id = self._optional_text(user_id)
        clean_limit = max(1, min(int(limit), 200))
        where_clause = "WHERE c.user_id = ? OR c.user_id IS NULL" if clean_user_id is not None else ""
        parameters: tuple[Any, ...]
        parameters = (clean_user_id, clean_limit) if clean_user_id is not None else (clean_limit,)
        rows = self._connect().execute(
            f"""
            SELECT c.case_id, c.case_name, c.original_filename, c.uploaded_at_utc,
                   c.status, c.created_at_utc, c.updated_at_utc,
                   r.preprocessed_mri_path, r.registered_mri_path, r.transformed_labels_path,
                   r.export_paths_json
            FROM cases c
            LEFT JOIN case_results r ON c.case_id = r.case_id
            {where_clause}
            ORDER BY c.updated_at_utc DESC, c.uploaded_at_utc DESC
            LIMIT ?
            """,
            parameters,
        ).fetchall()

        return [
            {
                "case_id": row["case_id"],
                "case_name": row["case_name"] or row["original_filename"],
                "original_filename": row["original_filename"],
                "uploaded_at_utc": row["uploaded_at_utc"],
                "status": row["status"],
                "created_at_utc": row["created_at_utc"],
                "updated_at_utc": row["updated_at_utc"],
                "mouse_metadata": self._get_mouse_metadata(row["case_id"]),
                "metadata": self._get_nifti_metadata(row["case_id"]),
                "artifacts": {
                    "preprocessed_mri": bool(row["preprocessed_mri_path"]),
                    "registered_mri": bool(row["registered_mri_path"]),
                    "transformed_labels": bool(row["transformed_labels_path"]),
                    "exports": sorted((self._json_loads(row["export_paths_json"]) or {}).keys()),
                },
            }
            for row in rows
        ]

    def list_processing_jobs(self, *, case_id: str) -> list[dict[str, Any]]:
        clean_case_id = self._existing_case_id(case_id)
        rows = self._connect().execute(
            """
            SELECT job_id, case_id, run_id, job_type, status, message, created_at_utc
            FROM processing_jobs
            WHERE case_id = ?
            ORDER BY job_id ASC
            """,
            (clean_case_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def upsert_atlas_reference(
        self,
        *,
        reference: Mapping[str, Any],
        is_locked: bool = True,
        is_active: bool = True,
    ) -> dict[str, Any]:
        reference_id = self._required_text(reference.get("reference_id"), "reference_id")
        now = self._now()
        if is_active:
            self._connect().execute(
                "UPDATE atlas_references SET is_active = 0 WHERE reference_id <> ?",
                (reference_id,),
            )
        self._connect().execute(
            """
            INSERT INTO atlas_references (
                reference_id, atlas_name, atlas_version, atlas_orientation,
                source_resolution_um_json, working_resolution_um_json, shape_json,
                fingerprint_sha256, citation, reference_path, annotation_path,
                hemispheres_path, terminology_path, region_count,
                annotation_label_count, is_locked, is_active,
                validated_at_utc, updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(reference_id) DO UPDATE SET
                atlas_name = excluded.atlas_name,
                atlas_version = excluded.atlas_version,
                atlas_orientation = excluded.atlas_orientation,
                source_resolution_um_json = excluded.source_resolution_um_json,
                working_resolution_um_json = excluded.working_resolution_um_json,
                shape_json = excluded.shape_json,
                fingerprint_sha256 = excluded.fingerprint_sha256,
                citation = excluded.citation,
                reference_path = excluded.reference_path,
                annotation_path = excluded.annotation_path,
                hemispheres_path = excluded.hemispheres_path,
                terminology_path = excluded.terminology_path,
                region_count = excluded.region_count,
                annotation_label_count = excluded.annotation_label_count,
                is_locked = excluded.is_locked,
                is_active = excluded.is_active,
                validated_at_utc = excluded.validated_at_utc,
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                reference_id,
                self._required_text(reference.get("atlas_name"), "atlas_name"),
                self._required_text(reference.get("atlas_version"), "atlas_version"),
                self._required_text(reference.get("atlas_orientation"), "atlas_orientation"),
                self._json_dumps(reference.get("source_resolution_um"), "source_resolution_um"),
                self._json_dumps(
                    reference.get("working_resolution_um"),
                    "working_resolution_um",
                ),
                self._json_dumps(reference.get("shape"), "atlas_shape"),
                self._required_text(
                    reference.get("fingerprint_sha256"),
                    "fingerprint_sha256",
                ),
                self._optional_text(reference.get("citation")),
                self._required_text(reference.get("reference_path"), "reference_path"),
                self._required_text(reference.get("annotation_path"), "annotation_path"),
                self._required_text(reference.get("hemispheres_path"), "hemispheres_path"),
                self._required_text(reference.get("terminology_path"), "terminology_path"),
                int(reference.get("region_count")),
                int(reference.get("annotation_label_count")),
                self._bool_to_int(is_locked),
                self._bool_to_int(is_active),
                now,
                now,
            ),
        )
        self._connect().commit()
        stored = self.get_atlas_reference(reference_id=reference_id)
        if stored is None:
            raise DatabaseLoggingError("Atlas reference could not be stored")
        return stored

    def get_atlas_reference(self, *, reference_id: str) -> dict[str, Any] | None:
        clean_reference_id = self._required_text(reference_id, "reference_id")
        row = self._connect().execute(
            "SELECT * FROM atlas_references WHERE reference_id = ?",
            (clean_reference_id,),
        ).fetchone()
        return self._atlas_reference_from_row(row) if row is not None else None

    def list_atlas_references(self) -> list[dict[str, Any]]:
        rows = self._connect().execute(
            "SELECT * FROM atlas_references ORDER BY is_active DESC, reference_id"
        ).fetchall()
        return [self._atlas_reference_from_row(row) for row in rows]

    def sync_atlas_regions(
        self,
        *,
        reference_id: str,
        regions: Iterable[Mapping[str, Any]],
    ) -> None:
        clean_reference_id = self._existing_reference_id(reference_id)
        records = [dict(region) for region in regions]
        if not records:
            raise DatabaseLoggingError("Atlas region terminology cannot be empty")

        ontology_identifiers: set[int] = set()
        annotation_values: set[int] = set()
        normalized: list[dict[str, Any]] = []
        for record in records:
            ontology_identifier = int(record["ontology_identifier"])
            annotation_value = int(record["annotation_value"])
            if ontology_identifier in ontology_identifiers:
                raise DatabaseLoggingError(
                    f"Atlas terminology repeats ontology identifier {ontology_identifier}"
                )
            if annotation_value in annotation_values:
                raise DatabaseLoggingError(
                    f"Atlas terminology repeats annotation value {annotation_value}"
                )
            ontology_identifiers.add(ontology_identifier)
            annotation_values.add(annotation_value)
            normalized.append(
                {
                    "ontology_identifier": ontology_identifier,
                    "annotation_value": annotation_value,
                    "name": self._required_text(record.get("name"), "region_name"),
                    "acronym": self._optional_text(record.get("acronym")),
                    "parent_identifier": self._optional_int(record.get("parent_identifier")),
                    "root_identifier_path": self._optional_text(
                        record.get("root_identifier_path")
                    ),
                    "color": self._optional_text(record.get("color")),
                    "present_in_annotation": (
                        None
                        if record.get("present_in_annotation") is None
                        else self._bool_to_int(record.get("present_in_annotation"))
                    ),
                }
            )

        connection = self._connect()
        for record in normalized:
            connection.execute(
                """
                INSERT INTO atlas_regions (
                    reference_id, ontology_identifier, annotation_value, name,
                    acronym, parent_identifier, root_identifier_path, color,
                    present_in_annotation
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(reference_id, ontology_identifier) DO UPDATE SET
                    annotation_value = excluded.annotation_value,
                    name = excluded.name,
                    acronym = excluded.acronym,
                    parent_identifier = excluded.parent_identifier,
                    root_identifier_path = excluded.root_identifier_path,
                    color = excluded.color,
                    present_in_annotation = excluded.present_in_annotation
                """,
                (
                    clean_reference_id,
                    record["ontology_identifier"],
                    record["annotation_value"],
                    record["name"],
                    record["acronym"],
                    record["parent_identifier"],
                    record["root_identifier_path"],
                    record["color"],
                    record["present_in_annotation"],
                ),
            )

        placeholders = ",".join("?" for _ in ontology_identifiers)
        stale_rows = connection.execute(
            f"""
            SELECT atlas_region_key FROM atlas_regions
            WHERE reference_id = ?
              AND ontology_identifier NOT IN ({placeholders})
            """,
            (clean_reference_id, *sorted(ontology_identifiers)),
        ).fetchall()
        for row in stale_rows:
            used = connection.execute(
                "SELECT 1 FROM case_region_results WHERE atlas_region_key = ? LIMIT 1",
                (row["atlas_region_key"],),
            ).fetchone()
            if used is not None:
                raise DatabaseLoggingError(
                    "Atlas terminology cannot remove a region used by a scientific result"
                )
            connection.execute(
                "DELETE FROM atlas_regions WHERE atlas_region_key = ?",
                (row["atlas_region_key"],),
            )

        connection.execute(
            """
            UPDATE atlas_regions AS child
            SET parent_region_key = (
                SELECT parent.atlas_region_key
                FROM atlas_regions AS parent
                WHERE parent.reference_id = child.reference_id
                  AND parent.ontology_identifier = child.parent_identifier
            )
            WHERE child.reference_id = ?
            """,
            (clean_reference_id,),
        )
        connection.commit()

    def list_atlas_regions(self, *, reference_id: str) -> list[dict[str, Any]]:
        clean_reference_id = self._existing_reference_id(reference_id)
        rows = self._connect().execute(
            """
            SELECT atlas_region_key, reference_id, ontology_identifier,
                   annotation_value, name, acronym, parent_identifier,
                   parent_region_key, root_identifier_path, color,
                   present_in_annotation
            FROM atlas_regions
            WHERE reference_id = ?
            ORDER BY annotation_value
            """,
            (clean_reference_id,),
        ).fetchall()
        return [
            {
                **dict(row),
                "present_in_annotation": (
                    None
                    if row["present_in_annotation"] is None
                    else bool(row["present_in_annotation"])
                ),
            }
            for row in rows
        ]

    def create_registration_run(
        self,
        *,
        case_id: str,
        reference_id: str,
        route: str,
        run_signature: str | None,
        continuation_signature: str | None,
        approved_affine_candidate: str | None,
        output_directory: str | None,
        status: str = "running",
        mri_file_id: int | None = None,
        mask_file_id: int | None = None,
        json_file_id: int | None = None,
        log_job: bool = True,
    ) -> dict[str, Any]:
        clean_case_id = self._existing_case_id(case_id)
        clean_reference_id = self._existing_reference_id(reference_id)
        resolved_mri_file_id = self._registration_input_file_id(
            case_id=clean_case_id,
            file_role=MRI_FILE_ROLE,
            file_id=mri_file_id,
            required=True,
        )
        resolved_mask_file_id = self._registration_input_file_id(
            case_id=clean_case_id,
            file_role=BRAIN_MASK_FILE_ROLE,
            file_id=mask_file_id,
            required=True,
        )
        resolved_json_file_id = self._registration_input_file_id(
            case_id=clean_case_id,
            file_role=JSON_METADATA_FILE_ROLE,
            file_id=json_file_id,
            required=False,
        )
        clean_continuation = self._optional_text(continuation_signature)
        if clean_continuation is None:
            row = self._connect().execute(
                """
                SELECT COALESCE(MAX(attempt_number), 0) + 1 AS next_attempt
                FROM registration_runs
                WHERE case_id = ? AND run_signature IS ?
                """,
                (clean_case_id, self._optional_text(run_signature)),
            ).fetchone()
            attempt_number = int(row["next_attempt"])
        else:
            row = self._connect().execute(
                """
                SELECT COALESCE(MAX(attempt_number), 0) + 1 AS next_attempt
                FROM registration_runs
                WHERE case_id = ? AND continuation_signature = ?
                """,
                (clean_case_id, clean_continuation),
            ).fetchone()
            attempt_number = int(row["next_attempt"])
        run_id = uuid4().hex
        now = self._now()
        self._connect().execute(
            """
            INSERT INTO registration_runs (
                run_id, case_id, reference_id, route, run_signature,
                continuation_signature, attempt_number, mri_file_id, mask_file_id,
                json_file_id, approved_affine_candidate, status, labels_status,
                output_directory, started_at_utc, updated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
            """,
            (
                run_id,
                clean_case_id,
                clean_reference_id,
                self._required_text(route, "route"),
                self._optional_text(run_signature),
                clean_continuation,
                attempt_number,
                resolved_mri_file_id,
                resolved_mask_file_id,
                resolved_json_file_id,
                self._optional_text(approved_affine_candidate),
                self._required_text(status, "status"),
                self._optional_text(output_directory),
                now,
                now,
            ),
        )
        if log_job:
            self._log_job(
                clean_case_id,
                "gubra_registration",
                status,
                run_id=run_id,
            )
        self._connect().commit()
        result = self.get_registration_run(run_id=run_id)
        if result is None:
            raise DatabaseLoggingError("Registration run could not be created")
        return result

    def continue_registration_run(
        self,
        *,
        run_id: str,
        continuation_signature: str,
        approved_affine_candidate: str,
        output_directory: str,
        status: str,
    ) -> dict[str, Any]:
        clean_run_id = self._existing_run_id(run_id)
        now = self._now()
        self._connect().execute(
            """
            UPDATE registration_runs
            SET continuation_signature = ?, approved_affine_candidate = ?,
                output_directory = ?, status = ?, failure_reason = NULL,
                completed_at_utc = NULL, updated_at_utc = ?
            WHERE run_id = ?
            """,
            (
                self._required_text(
                    continuation_signature, "continuation_signature"
                ),
                self._required_text(
                    approved_affine_candidate, "approved_affine_candidate"
                ),
                self._required_text(output_directory, "output_directory"),
                self._required_text(status, "status"),
                now,
                clean_run_id,
            ),
        )
        self._connect().commit()
        result = self.get_registration_run(run_id=clean_run_id)
        if result is None:
            raise DatabaseLoggingError("Registration run could not be continued")
        return result

    def finish_registration_run(
        self,
        *,
        run_id: str,
        status: str,
        labels_status: str,
        selected_deformable_candidate: str | None = None,
        harmonization_report_path: str | None = None,
        summary_path: str | None = None,
        failure_reason: str | None = None,
    ) -> dict[str, Any]:
        clean_run_id = self._existing_run_id(run_id)
        clean_labels_status = self._required_text(labels_status, "labels_status")
        if clean_labels_status not in {"released", "withheld", "failed"}:
            raise DatabaseLoggingError(f"Unsupported labels status: {clean_labels_status}")
        now = self._now()
        self._connect().execute(
            """
            UPDATE registration_runs
            SET status = ?, labels_status = ?, selected_deformable_candidate = ?,
                harmonization_report_path = ?, summary_path = ?, failure_reason = ?,
                completed_at_utc = ?, updated_at_utc = ?
            WHERE run_id = ?
            """,
            (
                self._required_text(status, "status"),
                clean_labels_status,
                self._optional_text(selected_deformable_candidate),
                self._optional_text(harmonization_report_path),
                self._optional_text(summary_path),
                self._optional_text(failure_reason),
                now,
                now,
                clean_run_id,
            ),
        )
        if clean_labels_status != "released":
            self._connect().execute(
                """
                UPDATE registration_artifacts
                SET is_user_visible = 0
                WHERE run_id = ?
                """,
                (clean_run_id,),
            )
            self._connect().execute(
                """
                UPDATE case_region_results
                SET user_visible = 0
                WHERE run_id = ?
                """,
                (clean_run_id,),
            )
        self._connect().commit()
        result = self.get_registration_run(run_id=clean_run_id)
        if result is None:
            raise DatabaseLoggingError("Registration run could not be updated")
        return result

    def get_registration_run(self, *, run_id: str) -> dict[str, Any] | None:
        clean_run_id = self._required_text(run_id, "run_id")
        row = self._connect().execute(
            "SELECT * FROM registration_runs WHERE run_id = ?",
            (clean_run_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_registration_runs(self, *, case_id: str) -> list[dict[str, Any]]:
        clean_case_id = self._existing_case_id(case_id)
        rows = self._connect().execute(
            """
            SELECT * FROM registration_runs
            WHERE case_id = ?
            ORDER BY started_at_utc, attempt_number
            """,
            (clean_case_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def replace_registration_candidates(
        self,
        *,
        run_id: str,
        stage: str,
        candidates: Iterable[Mapping[str, Any]],
    ) -> None:
        clean_run_id = self._existing_run_id(run_id)
        clean_stage = self._required_text(stage, "candidate_stage")
        if clean_stage not in {"affine", "deformable"}:
            raise DatabaseLoggingError(f"Unsupported registration candidate stage: {clean_stage}")
        now = self._now()
        self._connect().execute(
            "DELETE FROM registration_candidates WHERE run_id = ? AND stage = ?",
            (clean_run_id, clean_stage),
        )
        for candidate in candidates:
            record = dict(candidate)
            candidate_name = self._required_text(
                record.get("attempt_name") or record.get("name"),
                "candidate_name",
            )
            assessment = record.get("assessment")
            reasons = record.get("rejection_reasons")
            if reasons is None and isinstance(assessment, Mapping):
                reasons = assessment.get("reasons")
            accepted_value = record.get("accepted")
            if accepted_value is None and record.get("status") is not None:
                accepted_value = str(record.get("status")) == "labels_approved"
            artifact_directory = record.get("artifact_directory")
            if artifact_directory is None and record.get("affine_path"):
                artifact_directory = str(Path(str(record["affine_path"])).parent)
            self._connect().execute(
                """
                INSERT INTO registration_candidates (
                    run_id, stage, candidate_name, variant_name, score,
                    qc_status, accepted, rejection_reasons_json,
                    artifact_directory, evidence_json, created_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_run_id,
                    clean_stage,
                    candidate_name,
                    self._optional_text(record.get("variant_name")),
                    self._optional_float(record.get("score")),
                    self._optional_text(record.get("status")),
                    None if accepted_value is None else self._bool_to_int(accepted_value),
                    self._json_dumps(reasons or [], "candidate_rejection_reasons"),
                    self._optional_text(artifact_directory),
                    self._json_dumps(record, "registration_candidate_evidence"),
                    now,
                ),
            )
        self._connect().commit()

    def list_registration_candidates(self, *, run_id: str) -> list[dict[str, Any]]:
        clean_run_id = self._existing_run_id(run_id)
        rows = self._connect().execute(
            """
            SELECT candidate_id, run_id, stage, candidate_name, variant_name,
                   score, qc_status, accepted, rejection_reasons_json,
                   artifact_directory, evidence_json, created_at_utc
            FROM registration_candidates
            WHERE run_id = ?
            ORDER BY stage, score DESC, candidate_id
            """,
            (clean_run_id,),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            result = dict(row)
            result["accepted"] = (
                None if result["accepted"] is None else bool(result["accepted"])
            )
            result["rejection_reasons"] = self._json_loads(
                result.pop("rejection_reasons_json")
            ) or []
            result["evidence"] = self._json_loads(result.pop("evidence_json")) or {}
            results.append(result)
        return results

    def save_registration_qc(
        self,
        *,
        run_id: str,
        harmonization_report: Mapping[str, Any],
        labels_released: bool,
    ) -> dict[str, Any]:
        clean_run_id = self._existing_run_id(run_id)
        final = dict(harmonization_report.get("final_registration") or {})
        overlap = dict(final.get("overlap") or {})
        inverse = dict(final.get("inverse_consistency") or {})
        deformation = dict(final.get("deformation_plausibility") or {})
        uncertainty = dict(harmonization_report.get("registration_uncertainty") or {})
        reasons = [
            str(value)
            for value in (
                *(final.get("reasons") or ()),
                *(uncertainty.get("reasons") or ()),
            )
            if str(value).strip()
        ]
        compact_uncertainty = {
            key: value
            for key, value in uncertainty.items()
            if key not in {"regions", "pairwise_agreement", "artifacts"}
        }
        metrics = {
            "status": harmonization_report.get("status"),
            "final_registration": final,
            "registration_uncertainty": compact_uncertainty,
        }
        now = self._now()
        self._connect().execute(
            """
            INSERT INTO registration_qc (
                run_id, labels_released, whole_brain_dice, whole_brain_jaccard,
                foreground_precision, foreground_recall,
                gradient_magnitude_correlation, inverse_consistency_p95_mm,
                sd_log_jacobian, nonpositive_jacobian_fraction, ensemble_size,
                strict_majority_voxel_fraction, released_foreground_fraction,
                withholding_reasons_json, metrics_json, evaluated_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                labels_released = excluded.labels_released,
                whole_brain_dice = excluded.whole_brain_dice,
                whole_brain_jaccard = excluded.whole_brain_jaccard,
                foreground_precision = excluded.foreground_precision,
                foreground_recall = excluded.foreground_recall,
                gradient_magnitude_correlation = excluded.gradient_magnitude_correlation,
                inverse_consistency_p95_mm = excluded.inverse_consistency_p95_mm,
                sd_log_jacobian = excluded.sd_log_jacobian,
                nonpositive_jacobian_fraction = excluded.nonpositive_jacobian_fraction,
                ensemble_size = excluded.ensemble_size,
                strict_majority_voxel_fraction = excluded.strict_majority_voxel_fraction,
                released_foreground_fraction = excluded.released_foreground_fraction,
                withholding_reasons_json = excluded.withholding_reasons_json,
                metrics_json = excluded.metrics_json,
                evaluated_at_utc = excluded.evaluated_at_utc
            """,
            (
                clean_run_id,
                self._bool_to_int(labels_released),
                self._optional_float(overlap.get("dice")),
                self._optional_float(overlap.get("jaccard")),
                self._optional_float(overlap.get("precision")),
                self._optional_float(overlap.get("recall")),
                self._optional_float(final.get("gradient_magnitude_correlation")),
                self._optional_float(inverse.get("percentile_95_error_mm")),
                self._optional_float(deformation.get("sd_log_jacobian")),
                self._optional_float(
                    deformation.get("nonpositive_jacobian_fraction")
                    if deformation
                    else final.get("nonpositive_jacobian_fraction")
                ),
                self._optional_int(uncertainty.get("ensemble_size")),
                self._optional_float(uncertainty.get("strict_majority_voxel_fraction")),
                self._optional_float(uncertainty.get("released_foreground_fraction")),
                self._json_dumps(list(dict.fromkeys(reasons)), "withholding_reasons"),
                self._json_dumps(metrics, "registration_qc_metrics"),
                now,
            ),
        )
        self._connect().commit()
        result = self.get_registration_qc(run_id=clean_run_id)
        if result is None:
            raise DatabaseLoggingError("Registration QC could not be stored")
        return result

    def get_registration_qc(self, *, run_id: str) -> dict[str, Any] | None:
        clean_run_id = self._existing_run_id(run_id)
        row = self._connect().execute(
            "SELECT * FROM registration_qc WHERE run_id = ?",
            (clean_run_id,),
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["labels_released"] = bool(result["labels_released"])
        result["withholding_reasons"] = self._json_loads(
            result.pop("withholding_reasons_json")
        ) or []
        result["metrics"] = self._json_loads(result.pop("metrics_json")) or {}
        return result

    def upsert_registration_artifact(
        self,
        *,
        run_id: str,
        artifact_role: str,
        file_path: str,
        sha256: str | None = None,
        size_bytes: int | None = None,
        media_type: str | None = None,
        is_user_visible: bool = False,
    ) -> None:
        clean_run_id = self._existing_run_id(run_id)
        self._connect().execute(
            """
            INSERT INTO registration_artifacts (
                run_id, artifact_role, file_path, sha256, size_bytes,
                media_type, is_user_visible, created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, artifact_role) DO UPDATE SET
                file_path = excluded.file_path,
                sha256 = excluded.sha256,
                size_bytes = excluded.size_bytes,
                media_type = excluded.media_type,
                is_user_visible = excluded.is_user_visible,
                created_at_utc = excluded.created_at_utc
            """,
            (
                clean_run_id,
                self._required_text(artifact_role, "artifact_role"),
                self._required_text(file_path, "artifact_path"),
                self._optional_text(sha256),
                self._optional_int(size_bytes),
                self._optional_text(media_type),
                self._bool_to_int(is_user_visible),
                self._now(),
            ),
        )
        self._connect().commit()

    def list_registration_artifacts(self, *, run_id: str) -> list[dict[str, Any]]:
        clean_run_id = self._existing_run_id(run_id)
        rows = self._connect().execute(
            """
            SELECT artifact_id, run_id, artifact_role, file_path, sha256,
                   size_bytes, media_type, is_user_visible, created_at_utc
            FROM registration_artifacts
            WHERE run_id = ?
            ORDER BY artifact_role
            """,
            (clean_run_id,),
        ).fetchall()
        return [
            {**dict(row), "is_user_visible": bool(row["is_user_visible"])}
            for row in rows
        ]

    def replace_case_region_results(
        self,
        *,
        run_id: str,
        reference_id: str,
        regions: Iterable[Mapping[str, Any]],
        labels_released: bool,
        voxel_volume_mm3: float | None = None,
    ) -> None:
        clean_run_id = self._existing_run_id(run_id)
        clean_reference_id = self._existing_reference_id(reference_id)
        connection = self._connect()
        connection.execute("DELETE FROM case_region_results WHERE run_id = ?", (clean_run_id,))
        for region in regions:
            record = dict(region)
            annotation_value = int(record["region_id"])
            atlas_region = connection.execute(
                """
                SELECT atlas_region_key FROM atlas_regions
                WHERE reference_id = ? AND annotation_value = ?
                """,
                (clean_reference_id, annotation_value),
            ).fetchone()
            if atlas_region is None:
                raise DatabaseLoggingError(
                    f"Region {annotation_value} is absent from reference {clean_reference_id}"
                )
            released_voxels = self._optional_int(record.get("released_voxels"))
            volume_mm3 = (
                float(released_voxels) * float(voxel_volume_mm3)
                if released_voxels is not None and voxel_volume_mm3 is not None
                else None
            )
            region_released = bool(record.get("released"))
            connection.execute(
                """
                INSERT INTO case_region_results (
                    run_id, atlas_region_key, raw_consensus_voxels,
                    released_voxels, volume_mm3, confidence,
                    candidate_presence_count, mean_vote_fraction,
                    strict_majority_coverage_fraction,
                    median_candidate_dice_to_consensus,
                    minimum_candidate_dice_to_consensus,
                    region_confidence_qualified, user_visible, reasons_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_run_id,
                    atlas_region["atlas_region_key"],
                    self._optional_int(record.get("raw_consensus_voxels")),
                    released_voxels,
                    volume_mm3,
                    self._optional_text(record.get("confidence")),
                    self._optional_int(record.get("candidate_presence_count")),
                    self._optional_float(record.get("mean_vote_fraction")),
                    self._optional_float(
                        record.get("strict_majority_coverage_fraction")
                    ),
                    self._optional_float(
                        record.get("median_candidate_dice_to_consensus")
                    ),
                    self._optional_float(
                        record.get("minimum_candidate_dice_to_consensus")
                    ),
                    (
                        None
                        if record.get("region_confidence_qualified") is None
                        else self._bool_to_int(
                            record.get("region_confidence_qualified")
                        )
                    ),
                    self._bool_to_int(labels_released and region_released),
                    self._json_dumps(record.get("reasons") or [], "region_reasons"),
                ),
            )
        connection.commit()

    def list_case_region_results(self, *, run_id: str) -> list[dict[str, Any]]:
        clean_run_id = self._existing_run_id(run_id)
        rows = self._connect().execute(
            """
            SELECT result.run_id, result.atlas_region_key, region.reference_id,
                   region.annotation_value AS region_id, region.name, region.acronym,
                   result.raw_consensus_voxels, result.released_voxels,
                   result.volume_mm3, result.confidence,
                   result.candidate_presence_count, result.mean_vote_fraction,
                   result.strict_majority_coverage_fraction,
                   result.median_candidate_dice_to_consensus,
                   result.minimum_candidate_dice_to_consensus,
                   result.region_confidence_qualified, result.user_visible,
                   result.reasons_json
            FROM case_region_results AS result
            JOIN atlas_regions AS region
              ON region.atlas_region_key = result.atlas_region_key
            WHERE result.run_id = ?
            ORDER BY region.annotation_value
            """,
            (clean_run_id,),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            result = dict(row)
            result["region_confidence_qualified"] = (
                None
                if result["region_confidence_qualified"] is None
                else bool(result["region_confidence_qualified"])
            )
            result["user_visible"] = bool(result["user_visible"])
            result["reasons"] = self._json_loads(result.pop("reasons_json")) or []
            results.append(result)
        return results

    def publish_registration_run(self, *, case_id: str, run_id: str) -> None:
        clean_case_id = self._existing_case_id(case_id)
        clean_run_id = self._existing_run_id(run_id)
        row = self._connect().execute(
            "SELECT case_id, labels_status FROM registration_runs WHERE run_id = ?",
            (clean_run_id,),
        ).fetchone()
        if row["case_id"] != clean_case_id:
            raise DatabaseLoggingError("Registration run belongs to a different case")
        if row["labels_status"] != "released":
            raise DatabaseLoggingError("Only a released registration run can be published")
        self._ensure_case_results_row(clean_case_id)
        self._connect().execute(
            """
            UPDATE case_results
            SET published_registration_run_id = ?, updated_at_utc = ?
            WHERE case_id = ?
            """,
            (clean_run_id, self._now(), clean_case_id),
        )
        self._connect().commit()

    def upsert_regions(self, regions: Iterable[AtlasRegionRecord | Mapping[str, Any]]) -> None:
        records = [self._region_from_record(region) for region in regions]
        if not records:
            return

        self._connect().executemany(
            """
            INSERT INTO regions (region_id, name, acronym, parent, color)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(region_id) DO UPDATE SET
                name = excluded.name,
                acronym = excluded.acronym,
                parent = excluded.parent,
                color = excluded.color
            """,
            [
                (region.region_id, region.name, region.acronym, region.parent, region.color)
                for region in records
            ],
        )
        self._connect().commit()

    def replace_regions(self, regions: Iterable[AtlasRegionRecord | Mapping[str, Any]]) -> None:
        records = [self._region_from_record(region) for region in regions]
        if not records:
            raise DatabaseLoggingError("Region replacement requires at least one region")

        connection = self._connect()
        connection.execute("DELETE FROM regions")
        connection.executemany(
            """
            INSERT INTO regions (region_id, name, acronym, parent, color)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (region.region_id, region.name, region.acronym, region.parent, region.color)
                for region in records
            ],
        )
        connection.commit()

    def list_regions(self) -> list[AtlasRegionRecord]:
        rows = self._connect().execute(
            "SELECT region_id, name, acronym, parent, color FROM regions ORDER BY region_id ASC"
        ).fetchall()
        return [self._region_from_row(row) for row in rows]

    def get_region_by_id(self, *, region_id: int) -> AtlasRegionRecord | None:
        row = self._connect().execute(
            "SELECT region_id, name, acronym, parent, color FROM regions WHERE region_id = ?",
            (int(region_id),),
        ).fetchone()
        return self._region_from_row(row) if row is not None else None

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            if str(self.database_path) != ":memory:":
                self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(str(self.database_path))
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA foreign_keys = ON")

        return self._connection

    def _ensure_column(
        self,
        connection: sqlite3.Connection,
        table_name: str,
        column_name: str,
        column_definition: str,
    ) -> None:
        columns = {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
        }
        if column_name not in columns:
            connection.execute(
                f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_definition}"
            )

    def _migrate_file_metadata_tables(self, connection: sqlite3.Connection) -> None:
        """Move legacy case-scoped metadata onto its exact uploaded-file row."""
        migrations = (
            (
                "nifti_metadata",
                MRI_FILE_ROLE,
                """
                CREATE TABLE nifti_metadata (
                    file_id INTEGER PRIMARY KEY,
                    metadata_json TEXT NOT NULL,
                    dimensions_json TEXT NOT NULL,
                    spacing_json TEXT NOT NULL,
                    affine_matrix_json TEXT NOT NULL,
                    orientation_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    FOREIGN KEY (file_id) REFERENCES uploaded_files(file_id)
                        ON DELETE CASCADE
                )
                """,
                """
                INSERT INTO nifti_metadata (
                    file_id, metadata_json, dimensions_json, spacing_json,
                    affine_matrix_json, orientation_json, updated_at_utc
                )
                SELECT uf.file_id, legacy.metadata_json, legacy.dimensions_json,
                       legacy.spacing_json, legacy.affine_matrix_json,
                       legacy.orientation_json, legacy.updated_at_utc
                FROM nifti_metadata_legacy AS legacy
                JOIN uploaded_files AS uf
                  ON uf.case_id = legacy.case_id AND uf.file_role = ?
                """,
            ),
            (
                "mask_metadata",
                BRAIN_MASK_FILE_ROLE,
                """
                CREATE TABLE mask_metadata (
                    file_id INTEGER PRIMARY KEY,
                    metadata_json TEXT NOT NULL,
                    is_binary INTEGER NOT NULL CHECK (is_binary IN (0, 1)),
                    shape_matches_mri INTEGER NOT NULL CHECK (shape_matches_mri IN (0, 1)),
                    spacing_matches_mri INTEGER NOT NULL CHECK (spacing_matches_mri IN (0, 1)),
                    orientation_matches_mri INTEGER NOT NULL CHECK (orientation_matches_mri IN (0, 1)),
                    affine_matches_mri INTEGER NOT NULL CHECK (affine_matches_mri IN (0, 1)),
                    foreground_fraction REAL,
                    is_valid_mask INTEGER NOT NULL CHECK (is_valid_mask IN (0, 1)),
                    updated_at_utc TEXT NOT NULL,
                    FOREIGN KEY (file_id) REFERENCES uploaded_files(file_id)
                        ON DELETE CASCADE
                )
                """,
                """
                INSERT INTO mask_metadata (
                    file_id, metadata_json, is_binary, shape_matches_mri,
                    spacing_matches_mri, orientation_matches_mri,
                    affine_matches_mri, foreground_fraction, is_valid_mask,
                    updated_at_utc
                )
                SELECT uf.file_id, legacy.metadata_json, legacy.is_binary,
                       legacy.shape_matches_mri, legacy.spacing_matches_mri,
                       legacy.orientation_matches_mri, legacy.affine_matches_mri,
                       legacy.foreground_fraction, legacy.is_valid_mask,
                       legacy.updated_at_utc
                FROM mask_metadata_legacy AS legacy
                JOIN uploaded_files AS uf
                  ON uf.case_id = legacy.case_id AND uf.file_role = ?
                """,
            ),
            (
                "json_metadata",
                JSON_METADATA_FILE_ROLE,
                """
                CREATE TABLE json_metadata (
                    file_id INTEGER PRIMARY KEY,
                    is_valid_json INTEGER NOT NULL CHECK (is_valid_json IN (0, 1)),
                    extracted_fields_json TEXT,
                    updated_at_utc TEXT NOT NULL,
                    FOREIGN KEY (file_id) REFERENCES uploaded_files(file_id)
                        ON DELETE CASCADE
                )
                """,
                """
                INSERT INTO json_metadata (
                    file_id, is_valid_json, extracted_fields_json, updated_at_utc
                )
                SELECT uf.file_id, legacy.is_valid_json,
                       legacy.extracted_fields_json, legacy.updated_at_utc
                FROM json_metadata_legacy AS legacy
                JOIN uploaded_files AS uf
                  ON uf.case_id = legacy.case_id AND uf.file_role = ?
                """,
            ),
        )
        for table_name, file_role, create_sql, copy_sql in migrations:
            columns = {
                str(row["name"])
                for row in connection.execute(
                    f"PRAGMA table_info({table_name})"
                ).fetchall()
            }
            if "case_id" not in columns or "file_id" in columns:
                continue
            legacy_name = f"{table_name}_legacy"
            connection.execute(f"ALTER TABLE {table_name} RENAME TO {legacy_name}")
            connection.execute(create_sql)
            legacy_count = int(
                connection.execute(
                    f"SELECT COUNT(*) AS count FROM {legacy_name}"
                ).fetchone()["count"]
            )
            connection.execute(copy_sql, (file_role,))
            migrated_count = int(
                connection.execute(
                    f"SELECT COUNT(*) AS count FROM {table_name}"
                ).fetchone()["count"]
            )
            if migrated_count != legacy_count:
                raise DatabaseLoggingError(
                    f"Could not associate every {table_name} row with an uploaded file"
                )
            connection.execute(f"DROP TABLE {legacy_name}")

    def _backfill_uploaded_files_from_cases(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        """Give pre-upload-table MRI cases a stable file identity before migration."""
        rows = connection.execute(
            """
            SELECT cases.case_id, cases.original_filename,
                   cases.uploaded_file_path, cases.uploaded_at_utc, cases.status
            FROM cases
            LEFT JOIN uploaded_files AS uploaded
              ON uploaded.case_id = cases.case_id
             AND uploaded.file_role = ?
            WHERE uploaded.file_id IS NULL
            """,
            (MRI_FILE_ROLE,),
        ).fetchall()
        for row in rows:
            connection.execute(
                """
                INSERT INTO uploaded_files (
                    case_id, file_role, filename, file_type, file_path,
                    is_required, upload_status, uploaded_at_utc
                )
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    row["case_id"],
                    MRI_FILE_ROLE,
                    row["original_filename"],
                    self._file_type_from_filename(row["original_filename"]),
                    row["uploaded_file_path"],
                    row["status"],
                    row["uploaded_at_utc"],
                ),
            )

    def _backfill_registration_run_files(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        for column_name, file_role in (
            ("mri_file_id", MRI_FILE_ROLE),
            ("mask_file_id", BRAIN_MASK_FILE_ROLE),
            ("json_file_id", JSON_METADATA_FILE_ROLE),
        ):
            connection.execute(
                f"""
                UPDATE registration_runs
                SET {column_name} = (
                    SELECT uploaded.file_id
                    FROM uploaded_files AS uploaded
                    WHERE uploaded.case_id = registration_runs.case_id
                      AND uploaded.file_role = ?
                )
                WHERE {column_name} IS NULL
                """,
                (file_role,),
            )

    def _migrate_initial_alignment_reviews(
        self,
        connection: sqlite3.Connection,
    ) -> None:
        columns = {
            str(row["name"])
            for row in connection.execute(
                "PRAGMA table_info(initial_alignment_reviews)"
            ).fetchall()
        }
        if "review_id" in columns and "run_id" in columns:
            return
        if "case_id" not in columns:
            raise DatabaseLoggingError(
                "Initial-alignment review schema is not recognized"
            )

        connection.execute(
            "ALTER TABLE initial_alignment_reviews RENAME TO initial_alignment_reviews_legacy"
        )
        connection.execute(
            """
            CREATE TABLE initial_alignment_reviews (
                review_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL UNIQUE,
                run_signature TEXT NOT NULL,
                reference_fingerprint TEXT NOT NULL,
                status TEXT NOT NULL,
                harmonization_json TEXT,
                plan_json TEXT,
                output_directory TEXT,
                report_path TEXT,
                selected_candidate_id INTEGER,
                accepted INTEGER CHECK (accepted IN (0, 1)),
                failure_reason TEXT,
                prepared_at_utc TEXT,
                decided_at_utc TEXT,
                updated_at_utc TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES registration_runs(run_id)
                    ON DELETE CASCADE,
                FOREIGN KEY (selected_candidate_id)
                    REFERENCES registration_candidates(candidate_id) ON DELETE SET NULL
            )
            """
        )
        rows = connection.execute(
            "SELECT * FROM initial_alignment_reviews_legacy"
        ).fetchall()
        for row in rows:
            reference = connection.execute(
                """
                SELECT reference_id FROM atlas_references
                WHERE fingerprint_sha256 = ?
                """,
                (row["reference_fingerprint"],),
            ).fetchone()
            if reference is None:
                raise DatabaseLoggingError(
                    "A legacy alignment review has no matching locked atlas reference"
                )
            run = connection.execute(
                """
                SELECT run_id FROM registration_runs
                WHERE case_id = ? AND run_signature = ?
                ORDER BY started_at_utc DESC LIMIT 1
                """,
                (row["case_id"], row["run_signature"]),
            ).fetchone()
            run_id = str(run["run_id"]) if run is not None else uuid4().hex
            if run is None:
                files = {
                    str(file_row["file_role"]): int(file_row["file_id"])
                    for file_row in connection.execute(
                        "SELECT file_id, file_role FROM uploaded_files WHERE case_id = ?",
                        (row["case_id"],),
                    ).fetchall()
                }
                connection.execute(
                    """
                    INSERT INTO registration_runs (
                        run_id, case_id, reference_id, route, run_signature,
                        attempt_number, mri_file_id, mask_file_id, json_file_id,
                        approved_affine_candidate, status, labels_status,
                        output_directory, failure_reason, started_at_utc,
                        completed_at_utc, updated_at_utc
                    )
                    VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        row["case_id"],
                        reference["reference_id"],
                        "perens_gubra_harmonized",
                        row["run_signature"],
                        files.get(MRI_FILE_ROLE),
                        files.get(BRAIN_MASK_FILE_ROLE),
                        files.get(JSON_METADATA_FILE_ROLE),
                        row["selected_candidate_name"],
                        row["status"],
                        row["output_directory"],
                        row["failure_reason"],
                        row["updated_at_utc"],
                        row["decided_at_utc"] if row["status"] == "rejected" else None,
                        row["updated_at_utc"],
                    ),
                )

            candidates = self._json_loads(row["candidates_json"]) or []
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    continue
                candidate_name = self._required_text(
                    candidate.get("name"), "candidate_name"
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO registration_candidates (
                        run_id, stage, candidate_name, score, qc_status,
                        accepted, rejection_reasons_json, artifact_directory,
                        evidence_json, created_at_utc
                    )
                    VALUES (?, 'affine', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        candidate_name,
                        self._optional_float(candidate.get("score")),
                        self._optional_text(candidate.get("status")),
                        None
                        if candidate.get("accepted") is None
                        else self._bool_to_int(candidate.get("accepted")),
                        self._json_dumps(
                            candidate.get("rejection_reasons") or [],
                            "candidate_rejection_reasons",
                        ),
                        str(Path(str(candidate["affine_path"])).parent)
                        if candidate.get("affine_path")
                        else None,
                        self._json_dumps(candidate, "registration_candidate_evidence"),
                        row["updated_at_utc"],
                    ),
                )
            selected = None
            if row["selected_candidate_name"]:
                selected = connection.execute(
                    """
                    SELECT candidate_id FROM registration_candidates
                    WHERE run_id = ? AND stage = 'affine' AND candidate_name = ?
                    """,
                    (run_id, row["selected_candidate_name"]),
                ).fetchone()
            connection.execute(
                """
                INSERT INTO initial_alignment_reviews (
                    review_id, run_id, run_signature, reference_fingerprint,
                    status, harmonization_json, plan_json, output_directory,
                    report_path, selected_candidate_id, accepted, failure_reason,
                    prepared_at_utc, decided_at_utc, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid4().hex,
                    run_id,
                    row["run_signature"],
                    row["reference_fingerprint"],
                    row["status"],
                    row["harmonization_json"],
                    row["plan_json"],
                    row["output_directory"],
                    row["report_path"],
                    int(selected["candidate_id"]) if selected is not None else None,
                    row["accepted"],
                    row["failure_reason"],
                    row["prepared_at_utc"],
                    row["decided_at_utc"],
                    row["updated_at_utc"],
                ),
            )
        connection.execute("DROP TABLE initial_alignment_reviews_legacy")

    def _existing_case_id(self, case_id: str) -> str:
        clean_case_id = self._required_case_id(case_id)
        row = self._connect().execute(
            "SELECT case_id FROM cases WHERE case_id = ?",
            (clean_case_id,),
        ).fetchone()
        if row is None:
            raise CaseNotFoundError(f"Case does not exist: {clean_case_id}")
        return clean_case_id

    def _existing_reference_id(self, reference_id: str) -> str:
        clean_reference_id = self._required_text(reference_id, "reference_id")
        row = self._connect().execute(
            "SELECT reference_id FROM atlas_references WHERE reference_id = ?",
            (clean_reference_id,),
        ).fetchone()
        if row is None:
            raise DatabaseLoggingError(
                f"Atlas reference does not exist: {clean_reference_id}"
            )
        return clean_reference_id

    def _existing_run_id(self, run_id: str) -> str:
        clean_run_id = self._required_text(run_id, "run_id")
        row = self._connect().execute(
            "SELECT run_id FROM registration_runs WHERE run_id = ?",
            (clean_run_id,),
        ).fetchone()
        if row is None:
            raise DatabaseLoggingError(f"Registration run does not exist: {clean_run_id}")
        return clean_run_id

    def _registration_input_file_id(
        self,
        *,
        case_id: str,
        file_role: str,
        file_id: int | None,
        required: bool,
    ) -> int | None:
        if file_id is None:
            row = self._uploaded_file(case_id=case_id, file_role=file_role)
        else:
            row = self._connect().execute(
                """
                SELECT file_id, case_id, file_role
                FROM uploaded_files
                WHERE file_id = ?
                """,
                (int(file_id),),
            ).fetchone()
            if row is not None and (
                row["case_id"] != case_id or row["file_role"] != file_role
            ):
                raise DatabaseLoggingError(
                    f"Uploaded file {file_id} is not this case's {file_role} input"
                )
        if row is None:
            if required:
                raise DatabaseLoggingError(
                    f"Registration requires an uploaded {file_role} file"
                )
            return None
        return int(row["file_id"])

    def _required_case_id(self, case_id: str) -> str:
        clean_case_id = self._required_text(case_id, "case_id")
        if any(separator in clean_case_id for separator in ("\\", "/", "..")):
            raise DatabaseLoggingError("case_id must not contain path separators")
        return clean_case_id

    def _required_text(self, value: str | None, field_name: str) -> str:
        if value is None:
            raise DatabaseLoggingError(f"{field_name} is required")
        clean_value = str(value).strip()
        if not clean_value:
            raise DatabaseLoggingError(f"{field_name} is required")
        return clean_value

    def _normalized_email(self, value: str | None) -> str | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        return text or None

    def _required_email(self, value: str | None) -> str:
        clean_email = self._normalized_email(value)
        if clean_email is None:
            raise DatabaseLoggingError("email is required")
        if "@" not in clean_email or clean_email.startswith("@") or clean_email.endswith("@"):
            raise DatabaseLoggingError("email must be valid")
        return clean_email

    def _required_password(self, value: str | None) -> str:
        clean_password = self._required_text(value, "password")
        if len(clean_password) < 8:
            raise DatabaseLoggingError("password must be at least 8 characters")
        return clean_password

    def _hash_password(self, password: str) -> str:
        iterations = 200_000
        salt = secrets.token_bytes(16)
        password_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        )
        return (
            f"pbkdf2_sha256${iterations}$"
            f"{salt.hex()}$"
            f"{password_hash.hex()}"
        )

    def _verify_password(self, password: str, stored_hash: str) -> bool:
        try:
            algorithm, iterations_text, salt_hex, hash_hex = stored_hash.split("$", 3)
            if algorithm != "pbkdf2_sha256":
                return False
            iterations = int(iterations_text)
            salt = bytes.fromhex(salt_hex)
            expected_hash = bytes.fromhex(hash_hex)
        except (ValueError, TypeError):
            return False

        actual_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        )
        return hmac.compare_digest(actual_hash, expected_hash)

    def _ensure_case_results_row(self, case_id: str) -> None:
        self._connect().execute(
            """
            INSERT INTO case_results (case_id, updated_at_utc)
            VALUES (?, ?)
            ON CONFLICT(case_id) DO NOTHING
            """,
            (case_id, self._now()),
        )

    def _record_uploaded_file(
        self,
        *,
        case_id: str,
        file_role: str,
        filename: str,
        file_path: str,
        is_required: bool,
        upload_status: str,
        uploaded_at_utc: datetime,
    ) -> None:
        self._connect().execute(
            """
            INSERT INTO uploaded_files (
                case_id, file_role, filename, file_type, file_path,
                is_required, upload_status, uploaded_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(case_id, file_role) DO UPDATE SET
                filename = excluded.filename,
                file_type = excluded.file_type,
                file_path = excluded.file_path,
                is_required = excluded.is_required,
                upload_status = excluded.upload_status,
                uploaded_at_utc = excluded.uploaded_at_utc
            """,
            (
                case_id,
                self._required_text(file_role, "file_role"),
                self._required_text(filename, "filename"),
                self._file_type_from_filename(filename),
                self._required_text(file_path, "file_path"),
                self._bool_to_int(is_required),
                self._required_text(upload_status, "upload_status"),
                self._datetime_to_text(uploaded_at_utc),
            ),
        )

    def _list_uploaded_files(self, case_id: str) -> list[dict[str, Any]]:
        rows = self._connect().execute(
            """
            SELECT file_id, case_id, file_role, filename, file_type, is_required,
                   upload_status, uploaded_at_utc
            FROM uploaded_files
            WHERE case_id = ?
            ORDER BY file_id ASC
            """,
            (case_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _uploaded_file(
        self,
        *,
        case_id: str,
        file_role: str,
    ) -> sqlite3.Row | None:
        return self._connect().execute(
            """
            SELECT file_id, case_id, file_role, filename, file_type, file_path,
                   is_required, upload_status, uploaded_at_utc
            FROM uploaded_files
            WHERE case_id = ? AND file_role = ?
            """,
            (case_id, file_role),
        ).fetchone()

    def _required_uploaded_file_id(self, *, case_id: str, file_role: str) -> int:
        row = self._uploaded_file(case_id=case_id, file_role=file_role)
        if row is None:
            raise DatabaseLoggingError(
                f"Case {case_id} has no uploaded file for role {file_role}"
            )
        return int(row["file_id"])

    def _get_mouse_metadata(self, case_id: str) -> dict[str, Any] | None:
        row = self._connect().execute(
            """
            SELECT strain, acquisition_context, age_value, age_unit, sex,
                   condition, imaging_type, contrast_agent, skull_stripped,
                   updated_at_utc
            FROM mouse_metadata
            WHERE case_id = ?
            """,
            (case_id,),
        ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        payload["contrast_agent"] = bool(payload["contrast_agent"])
        payload["skull_stripped"] = bool(payload["skull_stripped"])
        return payload

    def _get_nifti_metadata(self, case_id: str) -> dict[str, Any] | None:
        file_row = self._uploaded_file(case_id=case_id, file_role=MRI_FILE_ROLE)
        if file_row is None:
            return None
        row = self._connect().execute(
            "SELECT metadata_json FROM nifti_metadata WHERE file_id = ?",
            (file_row["file_id"],),
        ).fetchone()
        return self._json_loads(row["metadata_json"]) if row is not None else None

    def _get_mask_metadata(self, case_id: str) -> dict[str, Any] | None:
        file_row = self._uploaded_file(case_id=case_id, file_role=BRAIN_MASK_FILE_ROLE)
        if file_row is None:
            return None
        row = self._connect().execute(
            "SELECT metadata_json FROM mask_metadata WHERE file_id = ?",
            (file_row["file_id"],),
        ).fetchone()
        return self._json_loads(row["metadata_json"]) if row is not None else None

    def _get_json_metadata(self, case_id: str) -> dict[str, Any] | None:
        file_row = self._uploaded_file(case_id=case_id, file_role=JSON_METADATA_FILE_ROLE)
        if file_row is None:
            return None
        row = self._connect().execute(
            """
            SELECT is_valid_json, extracted_fields_json, updated_at_utc
            FROM json_metadata
            WHERE file_id = ?
            """,
            (file_row["file_id"],),
        ).fetchone()
        if row is None:
            return None
        return {
            "is_valid_json": bool(row["is_valid_json"]),
            "extracted_fields": self._json_loads(row["extracted_fields_json"]),
            "updated_at_utc": row["updated_at_utc"],
        }

    def _update_case_status(self, case_id: str, status: str, updated_at_utc: str) -> None:
        self._connect().execute(
            "UPDATE cases SET status = ?, updated_at_utc = ? WHERE case_id = ?",
            (self._required_text(status, "status"), updated_at_utc, case_id),
        )

    def _log_job(
        self,
        case_id: str,
        job_type: str,
        status: str,
        message: str | None = None,
        *,
        run_id: str | None = None,
    ) -> None:
        self._connect().execute(
            """
            INSERT INTO processing_jobs (
                case_id, run_id, job_type, status, message, created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                case_id,
                self._optional_text(run_id),
                self._required_text(job_type, "job_type"),
                self._required_text(status, "status"),
                message,
                self._now(),
            ),
        )

    def _json_dumps(self, value: Any, field_name: str) -> str:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        if len(text) > self.max_json_chars:
            raise DatabasePayloadTooLargeError(
                f"{field_name} JSON is too large for metadata-only database storage"
            )
        return text

    def _json_loads(self, value: str | None) -> Any:
        if value is None:
            return None
        return json.loads(value)

    def _bool_to_int(self, value: Any) -> int:
        return 1 if bool(value) else 0

    def _optional_int(self, value: Any) -> int | None:
        if value is None or value == "":
            return None
        return int(value)

    def _optional_float(self, value: Any) -> float | None:
        if value is None or value == "":
            return None
        return float(value)

    def _file_type_from_filename(self, filename: str) -> str:
        lower_name = self._required_text(filename, "filename").lower()
        if lower_name.endswith(".nii.gz"):
            return "nii.gz"
        if "." in lower_name:
            return lower_name.rsplit(".", 1)[-1]
        return "unknown"

    def _datetime_to_text(self, value: datetime) -> str:
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.astimezone(UTC).isoformat()

    def _now(self) -> str:
        return datetime.now(UTC).isoformat()

    def _region_from_record(self, record: AtlasRegionRecord | Mapping[str, Any]) -> AtlasRegionRecord:
        if isinstance(record, AtlasRegionRecord):
            region = record
        else:
            normalized = {str(key).strip().lower(): value for key, value in record.items()}
            region_id = normalized.get("region_id", normalized.get("id", normalized.get("label_id")))
            name = normalized.get("name", normalized.get("region_name", normalized.get("label_name")))
            if region_id is None or str(region_id).strip() == "":
                raise DatabaseLoggingError("Region record is missing region_id")
            if name is None or str(name).strip() == "":
                raise DatabaseLoggingError("Region record is missing name")
            region = AtlasRegionRecord(
                region_id=int(str(region_id).strip()),
                name=str(name).strip(),
                acronym=self._optional_text(normalized.get("acronym", normalized.get("abbr"))),
                parent=self._optional_text(normalized.get("parent", normalized.get("parent_region"))),
                color=self._optional_text(normalized.get("color", normalized.get("hex_color"))),
            )

        if region.region_id < 0:
            raise DatabaseLoggingError("Region ID must be zero or a positive integer")
        if not region.name.strip():
            raise DatabaseLoggingError("Region name must not be empty")
        return region

    def _region_from_row(self, row: sqlite3.Row) -> AtlasRegionRecord:
        return AtlasRegionRecord(
            region_id=int(row["region_id"]),
            name=row["name"],
            acronym=row["acronym"],
            parent=row["parent"],
            color=row["color"],
        )

    def _atlas_reference_from_row(self, row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["source_resolution_um"] = self._json_loads(
            result.pop("source_resolution_um_json")
        )
        result["working_resolution_um"] = self._json_loads(
            result.pop("working_resolution_um_json")
        )
        result["shape"] = self._json_loads(result.pop("shape_json"))
        result["is_locked"] = bool(result["is_locked"])
        result["is_active"] = bool(result["is_active"])
        return result

    def _optional_text(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None
