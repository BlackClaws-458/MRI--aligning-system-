from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from app.engines.file_upload_engine import (
    FileUploadEngine,
    InvalidNiftiUploadError,
    UPLOAD_STATUS,
)


@dataclass
class FakeUploadFile:
    filename: str | None
    content: bytes

    async def read(self, size: int = -1) -> bytes:
        if not self.content:
            return b""

        if size == -1:
            chunk = self.content
            self.content = b""
            return chunk

        chunk = self.content[:size]
        self.content = self.content[size:]
        return chunk


class FakeCaseRepository:
    def __init__(self) -> None:
        self.created_cases: list[dict[str, object]] = []

    def create_uploaded_case(self, **case_record: object) -> None:
        self.created_cases.append(case_record)


@pytest.mark.asyncio
async def test_receive_upload_saves_nifti_and_creates_case_record(tmp_path: Path) -> None:
    repository = FakeCaseRepository()
    engine = FileUploadEngine(uploads_root=tmp_path, case_repository=repository, chunk_size=4)
    upload = FakeUploadFile(filename="mouse_brain.nii.gz", content=b"nifti-bytes")

    result = await engine.receive_upload(upload)

    saved_path = Path(result.uploaded_file_path)
    assert result.status == UPLOAD_STATUS
    assert result.original_filename == "mouse_brain.nii.gz"
    assert saved_path.name == "original.nii.gz"
    assert saved_path.parent.name == f"case_{result.case_id}"
    assert saved_path.read_bytes() == b"nifti-bytes"
    assert repository.created_cases[0]["case_id"] == result.case_id
    assert repository.created_cases[0]["stored_file_path"] == result.uploaded_file_path


@pytest.mark.asyncio
async def test_receive_upload_accepts_nii_extension(tmp_path: Path) -> None:
    engine = FileUploadEngine(uploads_root=tmp_path)
    upload = FakeUploadFile(filename="mouse_brain.nii", content=b"nifti")

    result = await engine.receive_upload(upload)

    assert Path(result.uploaded_file_path).name == "original.nii"


@pytest.mark.asyncio
async def test_receive_upload_rejects_non_nifti_extension(tmp_path: Path) -> None:
    engine = FileUploadEngine(uploads_root=tmp_path)
    upload = FakeUploadFile(filename="mouse_brain.zip", content=b"not-nifti")

    with pytest.raises(InvalidNiftiUploadError):
        await engine.receive_upload(upload)


@pytest.mark.asyncio
async def test_receive_upload_rejects_empty_file_and_cleans_case_folder(tmp_path: Path) -> None:
    engine = FileUploadEngine(uploads_root=tmp_path)
    upload = FakeUploadFile(filename="empty.nii.gz", content=b"")

    with pytest.raises(InvalidNiftiUploadError):
        await engine.receive_upload(upload)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_receive_upload_rejects_oversized_file_and_cleans_case_folder(tmp_path: Path) -> None:
    engine = FileUploadEngine(uploads_root=tmp_path, max_upload_bytes=4, chunk_size=2)
    upload = FakeUploadFile(filename="large.nii.gz", content=b"12345")

    with pytest.raises(InvalidNiftiUploadError):
        await engine.receive_upload(upload)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_receive_upload_removes_path_parts_from_original_filename(tmp_path: Path) -> None:
    repository = FakeCaseRepository()
    engine = FileUploadEngine(uploads_root=tmp_path, case_repository=repository)
    upload = FakeUploadFile(filename="../unsafe/mouse.nii.gz", content=b"nifti")

    result = await engine.receive_upload(upload)

    assert result.original_filename == "mouse.nii.gz"
    assert repository.created_cases[0]["original_filename"] == "mouse.nii.gz"


@pytest.mark.asyncio
async def test_receive_upload_does_not_delete_preexisting_case_folder_on_collision(tmp_path: Path) -> None:
    existing_case_dir = tmp_path / "case_existing"
    existing_case_dir.mkdir()
    sentinel_file = existing_case_dir / "sentinel.txt"
    sentinel_file.write_text("keep me", encoding="utf-8")

    engine = FileUploadEngine(uploads_root=tmp_path)
    engine._new_case_id = lambda: "existing"  # type: ignore[method-assign]
    upload = FakeUploadFile(filename="mouse.nii.gz", content=b"nifti")

    with pytest.raises(FileExistsError):
        await engine.receive_upload(upload)

    assert sentinel_file.read_text(encoding="utf-8") == "keep me"
