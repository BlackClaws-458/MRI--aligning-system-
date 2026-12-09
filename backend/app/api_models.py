from __future__ import annotations

from pydantic import BaseModel, Field


class RegisterUserRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginUserRequest(BaseModel):
    email: str
    password: str


class OrientationConfirmationRequest(BaseModel):
    proposal_signature: str
    confirmed: bool


class InitialAlignmentDecisionRequest(BaseModel):
    run_signature: str
    accepted: bool
    candidate_name: str | None = None


class PreprocessingRequest(BaseModel):
    reorient_to: str | None = "RAS"
    normalize_intensity: bool = True
    resample_to_spacing: tuple[float, float, float] | None = None
    crop_background: bool = False
    brain_extraction: str = "auto"


class RegistrationRequest(BaseModel):
    registration_recipe: str | None = "auto"
    rigid_transform: str = "Rigid"
    affine_transform: str = "Affine"
    include_deformable: bool = True
    deformable_transform: str = "SyN"
    similarity_metric: str | None = "MattesMutualInformation"
    use_masks: bool = True
    mask_all_stages: bool = True


class ProcessCaseRequest(BaseModel):
    atlas_mode: str = "single"
    preprocessing: PreprocessingRequest = Field(default_factory=PreprocessingRequest)
    registration: RegistrationRequest = Field(default_factory=RegistrationRequest)
