from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4


UPLOAD_STATUS = "Uploaded"
ALLOWED_NIFTI_EXTENSIONS = (".nii", ".nii.gz")
ALLOWED_JSON_EXTENSIONS = (".json",)


class FileUploadError(Exception):
    """Base error raised by the file upload engine."""


class InvalidNiftiUploadError(FileUploadError):
    """Raised when the uploaded file is missing or is not a NIfTI file."""


class InvalidJsonUploadError(FileUploadError):
    """Raised when the optional metadata upload is not a JSON file."""


class UploadedFileProtocol(Protocol):
    """Small interface shared by FastAPI UploadFile and test doubles."""

    filename: str | None

    async def read(self, size: int = -1) -> bytes:
        ...


class CaseUploadRepository(Protocol):
    """Database boundary used by Engine 1 to create the initial case record."""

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
        mouse_metadata: dict[str, object] | None = None,
    ) -> None:
        ...


@dataclass(frozen=True)
class FileUploadResult:
    """Engine 1 output returned to the API layer."""

    case_id: str
    original_filename: str
    uploaded_file_path: str
    uploaded_at_utc: datetime
    status: str


@dataclass(frozen=True)
class CasePackageUploadResult:
    """Upload result for the frontend case package: MRI, mask, optional JSON."""

    case_id: str
    user_id: str | None
    case_name: str
    original_filename: str
    uploaded_file_path: str
    brain_mask_filename: str
    brain_mask_file_path: str
    json_metadata_filename: str | None
    json_metadata_file_path: str | None
    uploaded_at_utc: datetime
    status: str
    mouse_metadata: dict[str, object]


class FileUploadEngine:
    """
    Receives a NIfTI upload, saves it under storage/uploads/case_<id>/,
    and asks the database layer to create the initial case record.
    """

    def __init__(
        self,
        *,
        uploads_root: str | Path,
        case_repository: CaseUploadRepository | None = None,
        max_upload_bytes: int | None = None,
        chunk_size: int = 1024 * 1024,
    ) -> None:
        self.uploads_root = Path(uploads_root)
        self.case_repository = case_repository
        self.max_upload_bytes = max_upload_bytes
        self.chunk_size = chunk_size

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if self.max_upload_bytes is not None and self.max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be greater than zero")

    async def receive_upload(self, uploaded_file: UploadedFileProtocol) -> FileUploadResult:
        """
        Save the uploaded MRI file and create a database case record.

        Receives:
            uploaded_file: FastAPI UploadFile-compatible object.

        Returns:
            FileUploadResult with case_id, saved path, upload time, and Uploaded status.
        """
        original_filename = self._safe_filename(uploaded_file.filename)
        extension = self._nifti_extension(original_filename)
        case_id = self._new_case_id()
        case_dir = self.uploads_root / f"case_{case_id}"
        destination_path = case_dir / f"original{extension}"
        temporary_path = case_dir / f".original{extension}.uploading"
        uploaded_at_utc = datetime.now(UTC)
        case_dir_created = False

        try:
            case_dir.mkdir(parents=True, exist_ok=False)
            case_dir_created = True
            await self._write_upload_in_chunks(uploaded_file, temporary_path)
            temporary_path.replace(destination_path)

            result = FileUploadResult(
                case_id=case_id,
                original_filename=original_filename,
                uploaded_file_path=str(destination_path),
                uploaded_at_utc=uploaded_at_utc,
                status=UPLOAD_STATUS,
            )

            if self.case_repository is not None:
                self.case_repository.create_uploaded_case(
                    case_id=result.case_id,
                    original_filename=result.original_filename,
                    stored_file_path=result.uploaded_file_path,
                    uploaded_at_utc=result.uploaded_at_utc,
                    status=result.status,
                )

            return result
        except Exception:
            if case_dir_created and case_dir.exists():
                shutil.rmtree(case_dir)
            raise

    async def receive_case_package(
        self,
        *,
        case_name: str,
        user_id: str | None = None,
        mri_file: UploadedFileProtocol,
        brain_mask_file: UploadedFileProtocol,
        json_metadata_file: UploadedFileProtocol | None = None,
        mouse_metadata: dict[str, object] | None = None,
    ) -> CasePackageUploadResult:
        """
        Save the complete case upload package expected by the frontend.

        The MRI and brain mask are required NIfTI files. The JSON sidecar is
        optional and only accepted as .json. The database stores paths and
        metadata only; voxel data remains in the case upload folder.
        """
        clean_case_name = self._required_text(case_name, "case_name")
        original_filename = self._safe_filename(mri_file.filename)
        mask_filename = self._safe_filename(brain_mask_file.filename)
        json_filename = (
            self._safe_json_filename(json_metadata_file.filename)
            if json_metadata_file is not None
            else None
        )
        mri_extension = self._nifti_extension(original_filename)
        mask_extension = self._nifti_extension(mask_filename)
        case_id = self._new_case_id()
        case_dir = self.uploads_root / f"case_{case_id}"
        mri_destination_path = case_dir / f"original{mri_extension}"
        mask_destination_path = case_dir / f"brain_mask{mask_extension}"
        json_destination_path = case_dir / "metadata.json" if json_filename is not None else None
        uploaded_at_utc = datetime.now(UTC)
        case_dir_created = False

        try:
            case_dir.mkdir(parents=True, exist_ok=False)
            case_dir_created = True
            await self._save_upload(mri_file, mri_destination_path)
            await self._save_upload(brain_mask_file, mask_destination_path)
            if json_metadata_file is not None and json_destination_path is not None:
                await self._save_upload(json_metadata_file, json_destination_path)

            result = CasePackageUploadResult(
                case_id=case_id,
                user_id=self._optional_text(user_id),
                case_name=clean_case_name,
                original_filename=original_filename,
                uploaded_file_path=str(mri_destination_path),
                brain_mask_filename=mask_filename,
                brain_mask_file_path=str(mask_destination_path),
                json_metadata_filename=json_filename,
                json_metadata_file_path=str(json_destination_path)
                if json_destination_path is not None
                else None,
                uploaded_at_utc=uploaded_at_utc,
                status=UPLOAD_STATUS,
                mouse_metadata=dict(mouse_metadata or {}),
            )

            if self.case_repository is not None:
                self.case_repository.create_uploaded_case(
                    case_id=result.case_id,
                    user_id=result.user_id,
                    case_name=result.case_name,
                    original_filename=result.original_filename,
                    stored_file_path=result.uploaded_file_path,
                    uploaded_at_utc=result.uploaded_at_utc,
                    status=result.status,
                    brain_mask_filename=result.brain_mask_filename,
                    brain_mask_file_path=result.brain_mask_file_path,
                    json_metadata_filename=result.json_metadata_filename,
                    json_metadata_file_path=result.json_metadata_file_path,
                    mouse_metadata=result.mouse_metadata,
                )

            return result
        except Exception:
            if case_dir_created and case_dir.exists():
                shutil.rmtree(case_dir)
            raise

    async def _save_upload(self, uploaded_file: UploadedFileProtocol, destination_path: Path) -> None:
        temporary_path = destination_path.with_name(f".{destination_path.name}.uploading")
        await self._write_upload_in_chunks(uploaded_file, temporary_path)
        temporary_path.replace(destination_path)

    async def _write_upload_in_chunks(
        self,
        uploaded_file: UploadedFileProtocol,
        temporary_path: Path,
    ) -> None:
        bytes_written = 0

        with temporary_path.open("xb") as output_file:
            while True:
                chunk = await uploaded_file.read(self.chunk_size)
                if not chunk:
                    break

                bytes_written += len(chunk)
                if self.max_upload_bytes is not None and bytes_written > self.max_upload_bytes:
                    raise InvalidNiftiUploadError("Uploaded NIfTI file is larger than allowed")

                output_file.write(chunk)

        if bytes_written == 0:
            raise InvalidNiftiUploadError("Uploaded NIfTI file is empty")

    def _new_case_id(self) -> str:
        return uuid4().hex

    def _required_text(self, value: str | None, field_name: str) -> str:
        if value is None:
            raise FileUploadError(f"{field_name} is required")
        text = str(value).strip()
        if not text:
            raise FileUploadError(f"{field_name} is required")
        return text

    def _optional_text(self, value: str | None) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _safe_filename(self, filename: str | None) -> str:
        if not filename:
            raise InvalidNiftiUploadError("Uploaded file must have a filename")

        safe_filename = filename.replace("\\", "/").split("/")[-1].strip()
        if not safe_filename:
            raise InvalidNiftiUploadError("Uploaded file must have a valid filename")

        self._nifti_extension(safe_filename)
        return safe_filename

    def _safe_json_filename(self, filename: str | None) -> str:
        if not filename:
            raise InvalidJsonUploadError("Optional JSON upload must have a filename")

        safe_filename = filename.replace("\\", "/").split("/")[-1].strip()
        if not safe_filename:
            raise InvalidJsonUploadError("Optional JSON upload must have a valid filename")

        lower_filename = safe_filename.lower()
        if not any(lower_filename.endswith(extension) for extension in ALLOWED_JSON_EXTENSIONS):
            raise InvalidJsonUploadError("Optional metadata must be a .json file")

        return safe_filename

    def _nifti_extension(self, filename: str) -> str:
        lower_filename = filename.lower()

        for extension in ALLOWED_NIFTI_EXTENSIONS:
            if lower_filename.endswith(extension):
                return extension

        raise InvalidNiftiUploadError("Only .nii and .nii.gz files are accepted")
