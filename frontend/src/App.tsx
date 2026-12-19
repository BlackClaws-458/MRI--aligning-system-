import {
  AlertTriangle,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Download,
  Eye,
  EyeOff,
  FileJson,
  HelpCircle,
  Layers,
  Loader2,
  Lock,
  LogOut,
  Mail,
  Menu,
  MapPin,
  Play,
  Search,
  Settings,
  ShieldCheck,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
  Table2,
  Upload,
  User,
  UserCircle,
  XCircle,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { DRAG_MODE, Niivue, SLICE_TYPE } from "@niivue/niivue";
import { FormEvent, KeyboardEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
const ACTIVE_CASE_STORAGE_KEY = "mouse_atlas_active_case_id";

type AuthMode = "signin" | "register";
type Plane = "axial" | "coronal" | "sagittal";
type LabelScope = "trusted" | "all";
type CoordinateMode = "voxel" | "physical";
type HeaderPanel = "navigation" | "status" | "settings" | "account" | null;
type DisplayOrientation = {
  top: string;
  bottom: string;
  left: string;
  right: string;
};

type UserRecord = {
  user_id: string;
  name: string;
  email: string;
  created_at_utc?: string;
  last_login_at_utc?: string;
};

type ValidationPayload = {
  valid: boolean;
  errors: string[];
  warnings: string[];
};

type OrientationProposal = {
  signature: string;
  detected_axis_codes: string[];
  canonical_axis_codes: string[];
  source_dimensions: number[];
  canonical_dimensions: number[];
  source_spacing_mm: number[];
  canonical_spacing_mm: number[];
  reorientation_required: boolean;
  preview_display_labels: Record<Plane, DisplayOrientation>;
};

type OrientationConfirmation = {
  proposal: OrientationProposal;
  proposal_signature: string;
  confirmed: boolean | null;
  status: "pending" | "confirmed" | "rejected";
  confirmed_at_utc: string | null;
  updated_at_utc: string;
};

type InitialAlignmentCandidate = {
  name: string;
  rank: number;
  accepted: boolean;
  score: number;
  overlap: {
    dice: number;
    jaccard: number;
    precision: number;
    recall: number;
    atlas_to_subject_volume_ratio: number;
  };
  geometry: {
    determinant: number;
    singular_values: number[];
    condition_number: number;
    contains_reflection: boolean;
  };
  rejection_reasons: string[];
};

type InitialAlignmentReview = {
  run_signature: string;
  reference_fingerprint: string;
  status: "preparing" | "ready" | "accepted" | "rejected" | "failed";
  candidates: InitialAlignmentCandidate[];
  harmonization: Record<string, unknown>;
  plan: Record<string, unknown>;
  selected_candidate_name: string | null;
  accepted: boolean | null;
  artifact_integrity_signed: boolean;
  failure_reason: string | null;
  prepared_at_utc: string | null;
  decided_at_utc: string | null;
  updated_at_utc: string;
};

type UploadedFilesPayload = {
  mri: { filename: string; required: boolean; uploaded: boolean };
  brain_mask: { filename: string; required: boolean; uploaded: boolean };
  json_metadata: { filename: string | null; required: boolean; uploaded: boolean };
};

type MaskPayload = {
  is_valid_mask: boolean;
  errors: string[];
  warnings: string[];
  file_name: string;
  dimensions: number[];
  spacing: number[];
  orientation: string[];
  is_binary: boolean;
  shape_matches_mri: boolean;
  spacing_matches_mri: boolean;
  orientation_matches_mri: boolean;
  affine_matches_mri: boolean;
  foreground_fraction: number;
};

type UploadResponse = {
  case_id: string;
  case_name: string;
  original_filename: string;
  files: UploadedFilesPayload;
  mouse_metadata: MouseMetadata;
  uploaded_at_utc: string;
  status: string;
  validation: ValidationPayload;
  mask: MaskPayload;
  json_metadata: { provided: boolean; valid: boolean; errors: string[] };
  orientation_confirmation: OrientationConfirmation | null;
  initial_alignment_review: InitialAlignmentReview | null;
};

type MouseMetadata = {
  strain: string;
  age_value: number | null;
  age_unit: string | null;
  sex: string | null;
  condition: string | null;
  imaging_type: string;
  contrast_agent: boolean;
  skull_stripped: boolean;
};

type CaseDetails = {
  case_id: string;
  case_name: string;
  original_filename: string;
  uploaded_files: Array<{
    file_role: string;
    filename: string;
    file_type: string;
    is_required: number;
    upload_status: string;
    uploaded_at_utc: string;
  }>;
  uploaded_at_utc: string;
  status: string;
  created_at_utc: string;
  updated_at_utc: string;
  mouse_metadata: MouseMetadata | null;
  metadata: {
    dimensions?: number[];
    spacing?: number[];
    orientation?: string[];
    data_dtype?: string;
    voxel_units?: string | null;
  } | null;
  mask_metadata: MaskPayload | null;
  validation_report: ValidationPayload | null;
  orientation_confirmation: OrientationConfirmation | null;
  initial_alignment_review: InitialAlignmentReview | null;
  artifacts: {
    preprocessed_mri: boolean;
    registered_mri: boolean;
    transformed_labels: boolean;
    exports: string[];
  };
};

type CaseSummary = {
  case_id: string;
  case_name: string;
  original_filename: string;
  uploaded_at_utc: string;
  status: string;
  created_at_utc: string;
  updated_at_utc: string;
  mouse_metadata: MouseMetadata | null;
  metadata: {
    dimensions?: number[];
    spacing?: number[];
    orientation?: string[];
    data_dtype?: string;
    voxel_units?: string | null;
  } | null;
  artifacts: {
    preprocessed_mri: boolean;
    registered_mri: boolean;
    transformed_labels: boolean;
    exports: string[];
  };
};

type JobRecord = {
  job_id: number;
  case_id: string;
  job_type: string;
  status: string;
  message: string | null;
  created_at_utc: string;
};

type RegionRecord = {
  region_id: number;
  name: string;
  acronym: string | null;
  parent: string | null;
  color: string | null;
};

type ViewerSlice = {
  case_id: string;
  plane: Plane;
  slice_index: number;
  current_slice: {
    plane: Plane;
    axis: number;
    slice_index: number;
    max_slice_index: number;
  };
  mri_slice: {
    values: number[][];
    width: number;
    height: number;
    source_min: number;
    source_max: number;
  };
  label_overlay_slice: {
    label_ids: number[][];
    width: number;
    height: number;
    color_table: Record<string, string | null>;
    region_names: Record<string, string | null>;
  } | null;
  overlay_available: boolean;
  display_orientation?: DisplayOrientation;
};

type PositiveControlValidation = {
  comparison: string | null;
  ground_truth_alignment: string | null;
  prediction_shape: number[] | null;
  ground_truth_shape: number[] | null;
  max_abs_affine_difference_original: number | null;
  foreground_dice: number | null;
  mean_region_dice: number | null;
  weighted_mean_region_dice: number | null;
  voxel_accuracy_all_voxels: number | null;
  voxel_accuracy_inside_ground_truth_foreground: number | null;
  region_count: number;
  per_region: Array<{
    region_id: number;
    dice: number | null;
    predicted_voxels: number | null;
    ground_truth_voxels: number | null;
  }>;
  weakest_regions: Array<{
    region_id: number;
    dice: number | null;
    predicted_voxels: number | null;
    ground_truth_voxels: number | null;
  }>;
  qc_image_available: boolean;
};

type RegionLookup = {
  case_id: string;
  voxel_coordinate: VoxelCoordinatePayload;
  region_id: number;
  found: boolean;
  name: string | null;
  acronym: string | null;
  parent: string | null;
  color: string | null;
};

type VoxelCoordinatePayload = { x: number; y: number; z: number };

type CoordinateMappingPayload = {
  voxel_coordinate: VoxelCoordinatePayload;
  current_slice: {
    plane: Plane;
    axis: number;
    slice_index: number;
    max_slice_index: number;
  };
  warnings: string[];
};

type CreateCaseForm = {
  caseName: string;
  strain: string;
  ageValue: string;
  ageUnit: string;
  sex: string;
  condition: string;
  imagingType: string;
  contrastAgent: "true" | "false";
  skullStripped: "true" | "false";
};

const emptyCreateCaseForm: CreateCaseForm = {
  caseName: "",
  strain: "C57BL/6J",
  ageValue: "3",
  ageUnit: "months",
  sex: "unknown",
  condition: "",
  imagingType: "T2-weighted MRI",
  contrastAgent: "false",
  skullStripped: "true",
};

async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers:
      init?.body instanceof FormData
        ? init.headers
        : {
            "Content-Type": "application/json",
            ...(init?.headers ?? {}),
          },
  });

  const text = await response.text();
  const payload = text ? JSON.parse(text) : null;
  if (!response.ok) {
    const detail = payload?.detail;
    if (Array.isArray(detail)) {
      throw new Error(detail.map((item) => item.msg ?? String(item)).join("; "));
    }
    throw new Error(detail ?? `Request failed with status ${response.status}`);
  }
  return payload as T;
}

function savedUser(): UserRecord | null {
  const raw = window.localStorage.getItem("mouse_atlas_user");
  if (!raw) {
    return null;
  }
  try {
    return JSON.parse(raw) as UserRecord;
  } catch {
    window.localStorage.removeItem("mouse_atlas_user");
    return null;
  }
}

function App() {
  const [user, setUser] = useState<UserRecord | null>(() => savedUser());

  const handleAuthenticated = (nextUser: UserRecord) => {
    setUser(nextUser);
    window.localStorage.setItem("mouse_atlas_user", JSON.stringify(nextUser));
  };

  const handleSignOut = () => {
    window.localStorage.removeItem("mouse_atlas_user");
    window.localStorage.removeItem(ACTIVE_CASE_STORAGE_KEY);
    setUser(null);
  };

  if (!user) {
    return <AuthScreen onAuthenticated={handleAuthenticated} />;
  }

  return <Workspace user={user} onSignOut={handleSignOut} />;
}

function AuthScreen({ onAuthenticated }: { onAuthenticated: (user: UserRecord) => void }) {
  const [mode, setMode] = useState<AuthMode>("signin");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const path = mode === "register" ? "/api/v1/auth/register" : "/api/v1/auth/login";
      const body =
        mode === "register"
          ? { name, email, password }
          : { email, password };
      const payload = await apiJson<{ user: UserRecord }>(path, {
        method: "POST",
        body: JSON.stringify(body),
      });
      onAuthenticated(payload.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not authenticate");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main className="auth-page">
      <div className="auth-top">
        <div className="brand-mark">
          <Brain size={24} aria-hidden="true" />
          <span>Mouse MRI Atlas Explorer</span>
        </div>
        <nav aria-label="Primary">
          <a href="#atlas">Atlas</a>
          <a href="#about">About</a>
        </nav>
      </div>

      <section className="auth-copy">
        <p className="eyebrow">Perens/Gubra MRI Mouse Atlas</p>
        <h1>Mouse MRI Atlas Explorer</h1>
        <p>Scientific mouse MRI registration</p>
        <p>T2-weighted atlas labeling with confidence-aware review</p>
      </section>

      <section className="auth-panel" aria-label="Account access">
        <div className="auth-tabs" role="tablist">
          <button
            className={mode === "signin" ? "active" : ""}
            type="button"
            onClick={() => setMode("signin")}
          >
            Sign in
          </button>
          <button
            className={mode === "register" ? "active" : ""}
            type="button"
            onClick={() => setMode("register")}
          >
            Register
          </button>
        </div>

        <form className="auth-form" onSubmit={submit}>
          {mode === "register" && (
            <label>
              <span>Name</span>
              <div className="field-with-icon">
                <User size={18} aria-hidden="true" />
                <input
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  required
                  autoComplete="name"
                />
              </div>
            </label>
          )}

          <label>
            <span>Email</span>
            <div className="field-with-icon">
              <Mail size={18} aria-hidden="true" />
              <input
                type="email"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                required
                autoComplete="email"
              />
            </div>
          </label>

          <label>
            <span>Password</span>
            <div className="field-with-icon">
              <Lock size={18} aria-hidden="true" />
              <input
                type={showPassword ? "text" : "password"}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                required
                minLength={8}
                autoComplete={mode === "register" ? "new-password" : "current-password"}
              />
              <button
                aria-label={showPassword ? "Hide password" : "Show password"}
                className="icon-button"
                type="button"
                onClick={() => setShowPassword((value) => !value)}
                title={showPassword ? "Hide password" : "Show password"}
              >
                {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
              </button>
            </div>
          </label>

          {error && <div className="inline-alert error">{error}</div>}

          <button className="primary-button" type="submit" disabled={submitting}>
            {submitting ? <Loader2 className="spin" size={18} /> : <ShieldCheck size={18} />}
            {mode === "register" ? "Create account" : "Continue"}
          </button>
        </form>
      </section>
    </main>
  );
}

function Workspace({ user, onSignOut }: { user: UserRecord; onSignOut: () => void }) {
  const [form, setForm] = useState<CreateCaseForm>(emptyCreateCaseForm);
  const [mriFile, setMriFile] = useState<File | null>(null);
  const [maskFile, setMaskFile] = useState<File | null>(null);
  const [jsonFile, setJsonFile] = useState<File | null>(null);
  const [caseDetails, setCaseDetails] = useState<CaseDetails | null>(null);
  const [uploadResult, setUploadResult] = useState<UploadResponse | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [caseSummaries, setCaseSummaries] = useState<CaseSummary[]>([]);
  const [regions, setRegions] = useState<RegionRecord[]>([]);
  const [regionQuery, setRegionQuery] = useState("");
  const [createOpen, setCreateOpen] = useState(false);
  const [submittingUpload, setSubmittingUpload] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [orientationReviewOpen, setOrientationReviewOpen] = useState(false);
  const [orientationSubmitting, setOrientationSubmitting] = useState(false);
  const [alignmentReviewOpen, setAlignmentReviewOpen] = useState(false);
  const [alignmentSubmitting, setAlignmentSubmitting] = useState(false);
  const [selectedAlignmentCandidate, setSelectedAlignmentCandidate] = useState<string | null>(null);
  const [plane, setPlane] = useState<Plane>("axial");
  const [sliceIndex, setSliceIndex] = useState(0);
  const [viewerSlice, setViewerSlice] = useState<ViewerSlice | null>(null);
  const [positiveControlValidation, setPositiveControlValidation] = useState<PositiveControlValidation | null>(null);
  const [labelsVisible, setLabelsVisible] = useState(true);
  const [labelScope, setLabelScope] = useState<LabelScope>("trusted");
  const [labelOpacity, setLabelOpacity] = useState(0.62);
  const [viewerZoom, setViewerZoom] = useState(1);
  const [viewerRotation, setViewerRotation] = useState(0);
  const [coordinateMode, setCoordinateMode] = useState<CoordinateMode>("voxel");
  const [coord, setCoord] = useState({ x: "0", y: "0", z: "0" });
  const [selectedRegion, setSelectedRegion] = useState<RegionRecord | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [headerPanel, setHeaderPanel] = useState<HeaderPanel>(null);
  const [activeCaseId, setActiveCaseId] = useState<string | null>(() =>
    window.localStorage.getItem(ACTIVE_CASE_STORAGE_KEY),
  );
  const [clientProcessingStatus, setClientProcessingStatus] = useState<string | null>(null);
  const sliceRequestRef = useRef(0);
  const centeredSliceKeyRef = useRef<string | null>(null);

  const activeValidation = uploadResult?.validation ?? caseDetails?.validation_report ?? null;
  const activeWarnings = activeValidation?.warnings ?? [];
  const activeErrors = activeValidation?.errors ?? [];
  const confidence = confidenceLabel(activeValidation, caseDetails?.metadata?.spacing, positiveControlValidation);
  const dimensions = caseDetails?.metadata?.dimensions ?? [];
  const maxSliceIndex =
    viewerSlice?.plane === plane ? viewerSlice.current_slice.max_slice_index : planeMaxIndex(plane, dimensions);
  const clampedSliceIndex = clampSlice(sliceIndex, maxSliceIndex);
  const currentCaseId = caseDetails?.case_id ?? uploadResult?.case_id ?? activeCaseId;
  const rawStatus = caseDetails?.status ?? uploadResult?.status ?? "Not processed";
  const currentStatus = clientProcessingStatus ?? rawStatus;
  const orientationConfirmation =
    caseDetails?.orientation_confirmation ?? uploadResult?.orientation_confirmation ?? null;
  const orientationConfirmed = orientationConfirmation?.confirmed === true;
  const initialAlignment = caseDetails?.initial_alignment_review ?? null;
  const alignmentPreparing = initialAlignment?.status === "preparing";
  const alignmentReady = initialAlignment?.status === "ready" || initialAlignment?.status === "rejected";
  const alignmentApproved = initialAlignment?.accepted === true;
  const alignmentArtifactsSigned = initialAlignment?.artifact_integrity_signed === true;
  const alignmentFailed = initialAlignment?.status === "failed";
  const latestJob = jobs.length ? jobs[jobs.length - 1] : null;
  const isComplete = isPipelineCompleteStatus(currentStatus);
  const isFailed = isPipelineFailedStatus(currentStatus);
  const isBusy = processing || isPipelineActiveStatus(currentStatus);
  const isGuidedGubraCase = orientationConfirmation !== null;
  const activeLabelScope: LabelScope = isGuidedGubraCase ? "all" : labelScope;
  const blockingFailure = isFailed && !(isGuidedGubraCase && alignmentFailed);
  const canRun = Boolean(
    currentCaseId &&
      activeValidation?.valid &&
      !isBusy &&
      !isComplete &&
      !blockingFailure &&
      (isGuidedGubraCase
        ? orientationConfirmed && !alignmentPreparing
        : true),
  );
  const runButtonLabel = !isGuidedGubraCase
    ? processingButtonLabel({
        currentStatus,
        isBusy,
        isComplete,
        isFailed,
        latestJobStatus: latestJob?.status ?? null,
      })
    : !orientationConfirmed
      ? "Confirm orientation first"
      : alignmentPreparing
        ? "Preparing initial alignment"
        : isBusy
          ? activeProcessingStatus(currentStatus)
        : alignmentApproved
          ? alignmentArtifactsSigned
            ? "Run BrainReg registration"
            : "Rebuild signed alignment"
          : alignmentReady
            ? "Review initial alignment"
            : alignmentFailed
              ? "Retry initial alignment"
              : "Prepare initial alignment";

  const displayedRegions = useMemo(() => {
    if (activeLabelScope === "trusted") {
      return regions.filter((region) => region.region_id < 1000);
    }
    return regions;
  }, [activeLabelScope, regions]);

  const derivedParentMap = useMemo(() => buildDerivedParentMap(regions), [regions]);

  const filteredRegions = useMemo(() => {
    const query = regionQuery.trim().toLowerCase();
    if (!query) {
      return displayedRegions;
    }
    return displayedRegions.filter((region) => {
      return (
        region.name.toLowerCase().includes(query) ||
        String(region.region_id).includes(query) ||
        (region.acronym ?? "").toLowerCase().includes(query)
      );
    });
  }, [displayedRegions, regionQuery]);

  const refreshCase = useCallback(async (caseId: string) => {
    const payload = await apiJson<CaseDetails>(`/api/v1/cases/${caseId}`);
    setCaseDetails(payload);
    setActiveCaseId(payload.case_id);
    window.localStorage.setItem(ACTIVE_CASE_STORAGE_KEY, payload.case_id);
    return payload;
  }, []);

  const refreshJobs = useCallback(async (caseId: string) => {
    const payload = await apiJson<JobRecord[]>(`/api/v1/cases/${caseId}/jobs`);
    setJobs(payload);
  }, []);

  const refreshCaseSummaries = useCallback(async () => {
    const payload = await apiJson<{ items: CaseSummary[] }>(
      `/api/v1/cases?user_id=${encodeURIComponent(user.user_id)}&limit=100`,
    );
    setCaseSummaries(payload.items);
    return payload.items;
  }, [user.user_id]);

  const loadViewerSlice = useCallback(
    async (caseId: string, nextPlane: Plane, nextSlice: number) => {
      const requestId = sliceRequestRef.current + 1;
      sliceRequestRef.current = requestId;
      const payload = await apiJson<ViewerSlice>(
        `/api/v1/cases/${caseId}/viewer/slices/${nextPlane}/${nextSlice}`,
      );
      if (requestId !== sliceRequestRef.current) {
        return;
      }
      setViewerSlice(payload);
      setSliceIndex(payload.slice_index);
    },
    [],
  );

  const loadPositiveControlValidation = useCallback(async (caseId: string) => {
    try {
      const payload = await apiJson<PositiveControlValidation>(
        `/api/v1/cases/${caseId}/validation/positive-control`,
      );
      setPositiveControlValidation(payload);
    } catch {
      setPositiveControlValidation(null);
    }
  }, []);

  const showDefaultViewerSlice = useCallback(
    async (details: CaseDetails, nextPlane: Plane = plane) => {
      const nextSlice = defaultSliceIndex(nextPlane, details.metadata?.dimensions ?? []);
      setSliceIndex(nextSlice);
      if (!details.artifacts.preprocessed_mri) {
        setViewerSlice(null);
        return;
      }
      await loadViewerSlice(details.case_id, nextPlane, nextSlice);
    },
    [loadViewerSlice, plane],
  );

  useEffect(() => {
    const query = currentCaseId
      ? `/api/v1/regions?limit=1000&case_id=${encodeURIComponent(currentCaseId)}`
      : "/api/v1/regions?limit=1000";
    apiJson<{ items: RegionRecord[] }>(query)
      .then((payload) => setRegions(payload.items))
      .catch(() => setRegions([]));
  }, [currentCaseId, caseDetails?.updated_at_utc]);

  useEffect(() => {
    refreshCaseSummaries().catch(() => setCaseSummaries([]));
  }, [refreshCaseSummaries]);

  useEffect(() => {
    if (!activeCaseId || uploadResult || caseDetails?.case_id === activeCaseId) {
      return;
    }

    let cancelled = false;
    refreshCase(activeCaseId)
      .then((details) => {
        if (cancelled) {
          return;
        }
        setCreateOpen(false);
        void showDefaultViewerSlice(details).catch(() => setViewerSlice(null));
        if (isPipelineCompleteStatus(details.status)) {
          void loadPositiveControlValidation(details.case_id);
        } else {
          setPositiveControlValidation(null);
        }
        return refreshJobs(activeCaseId);
      })
      .catch(() => {
        if (!cancelled) {
          window.localStorage.removeItem(ACTIVE_CASE_STORAGE_KEY);
          setActiveCaseId(null);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [
    activeCaseId,
    caseDetails?.case_id,
    loadPositiveControlValidation,
    refreshCase,
    refreshJobs,
    showDefaultViewerSlice,
    uploadResult,
  ]);

  useEffect(() => {
    if (!currentCaseId || !caseDetails?.artifacts.preprocessed_mri) {
      return;
    }
    loadViewerSlice(currentCaseId, plane, clampedSliceIndex).catch(() => {
      setViewerSlice(null);
    });
  }, [
    currentCaseId,
    caseDetails?.artifacts.preprocessed_mri,
    clampedSliceIndex,
    loadViewerSlice,
    plane,
  ]);

  useEffect(() => {
    if (!caseDetails?.case_id || !dimensions.length) {
      return;
    }

    const centeredSliceKey = `${caseDetails.case_id}:${plane}`;
    if (centeredSliceKeyRef.current === centeredSliceKey) {
      return;
    }

    centeredSliceKeyRef.current = centeredSliceKey;
    setSliceIndex(defaultSliceIndex(plane, dimensions));
  }, [caseDetails?.case_id, dimensions, plane]);

  useEffect(() => {
    if (clampedSliceIndex !== sliceIndex) {
      setSliceIndex(clampedSliceIndex);
    }
  }, [clampedSliceIndex, sliceIndex]);

  useEffect(() => {
    if (!currentCaseId || !isComplete) {
      setPositiveControlValidation(null);
      return;
    }

    void loadPositiveControlValidation(currentCaseId);
  }, [caseDetails?.updated_at_utc, currentCaseId, isComplete, loadPositiveControlValidation]);

  useEffect(() => {
    if (activeLabelScope === "trusted" && selectedRegion?.region_id && selectedRegion.region_id >= 1000) {
      setSelectedRegion(null);
    }
  }, [activeLabelScope, selectedRegion?.region_id]);

  useEffect(() => {
    if (orientationConfirmation?.status === "pending") {
      setOrientationReviewOpen(true);
    }
  }, [orientationConfirmation?.proposal_signature, orientationConfirmation?.status]);

  useEffect(() => {
    if (initialAlignment?.status === "ready") {
      setSelectedAlignmentCandidate(
        initialAlignment.selected_candidate_name ?? initialAlignment.candidates[0]?.name ?? null,
      );
      setAlignmentReviewOpen(true);
    }
  }, [initialAlignment?.run_signature, initialAlignment?.status]);

  useEffect(() => {
    if (!currentCaseId || (!processing && !isPipelineActiveStatus(currentStatus))) {
      return;
    }

    let cancelled = false;
    const poll = async () => {
      try {
        const payload = await refreshCase(currentCaseId);
        await refreshJobs(currentCaseId);
        if (cancelled) {
          return;
        }
        const alignment = payload.initial_alignment_review;
        if (alignment?.status === "ready") {
          setClientProcessingStatus(null);
          setProcessing(false);
          setSelectedAlignmentCandidate(alignment.candidates[0]?.name ?? null);
          setAlignmentReviewOpen(true);
          setStatusMessage("Initial alignment candidates are ready for review");
          await refreshCaseSummaries();
        } else if (alignment?.status === "failed") {
          setClientProcessingStatus(null);
          setProcessing(false);
          setStatusMessage(alignment.failure_reason ?? "Initial alignment failed scientific QC");
          await refreshCaseSummaries();
        } else if (isPipelineCompleteStatus(payload.status) || isPipelineFailedStatus(payload.status)) {
          setClientProcessingStatus(null);
          setProcessing(false);
          if (isPipelineCompleteStatus(payload.status)) {
            void loadPositiveControlValidation(payload.case_id);
          } else {
            setPositiveControlValidation(null);
          }
          setStatusMessage(
            isPipelineFailedStatus(payload.status) ? "Registration failed" : "Registration completed",
          );
        } else if (processing) {
          setClientProcessingStatus(activeProcessingStatus(payload.status));
        }
      } catch {
        if (!cancelled) {
          if (processing || isPipelineActiveStatus(currentStatus)) {
            setClientProcessingStatus("Registration running");
            setStatusMessage("Registration is still running; waiting for the backend to respond");
          } else {
            setProcessing(false);
            setStatusMessage("Lost connection while checking registration status");
          }
        }
      }
    };

    void poll();
    const timer = window.setInterval(poll, 2500);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [
    currentCaseId,
    currentStatus,
    loadPositiveControlValidation,
    processing,
    refreshCase,
    refreshCaseSummaries,
    refreshJobs,
  ]);

  const selectCase = async (caseId: string) => {
    if (!caseId) {
      return;
    }

    setStatusMessage(null);
    setUploadResult(null);
    setViewerSlice(null);
    setSelectedRegion(null);
    setPositiveControlValidation(null);
    setClientProcessingStatus(null);
    const details = await refreshCase(caseId);
    await refreshJobs(caseId);
    if (isPipelineCompleteStatus(details.status)) {
      await loadPositiveControlValidation(details.case_id);
    }
    setCreateOpen(false);
    await showDefaultViewerSlice(details).catch(() => setViewerSlice(null));
  };

  const submitCase = async (event: FormEvent) => {
    event.preventDefault();
    if (!mriFile || !maskFile) {
      setStatusMessage("MRI and brain mask are required");
      return;
    }

    const payload = new FormData();
    payload.append("case_name", form.caseName);
    payload.append("user_id", user.user_id);
    payload.append("strain", form.strain);
    payload.append("imaging_type", form.imagingType);
    payload.append("contrast_agent", form.contrastAgent);
    payload.append("skull_stripped", form.skullStripped);
    if (form.ageValue.trim()) {
      payload.append("age_value", form.ageValue.trim());
    }
    if (form.ageUnit.trim()) {
      payload.append("age_unit", form.ageUnit.trim());
    }
    if (form.sex.trim()) {
      payload.append("sex", form.sex.trim());
    }
    if (form.condition.trim()) {
      payload.append("condition", form.condition.trim());
    }
    payload.append("mri_file", mriFile);
    payload.append("brain_mask_file", maskFile);
    if (jsonFile) {
      payload.append("json_metadata_file", jsonFile);
    }

    setSubmittingUpload(true);
    setStatusMessage(null);
    setPositiveControlValidation(null);
    try {
      const uploaded = await apiJson<UploadResponse>("/api/v1/cases", {
        method: "POST",
        body: payload,
      });
      setUploadResult(uploaded);
      setActiveCaseId(uploaded.case_id);
      window.localStorage.setItem(ACTIVE_CASE_STORAGE_KEY, uploaded.case_id);
      const details = await refreshCase(uploaded.case_id);
      await refreshJobs(uploaded.case_id);
      await refreshCaseSummaries();
      setCreateOpen(false);
      await showDefaultViewerSlice(details).catch(() => setViewerSlice(null));
      setStatusMessage(
        uploaded.validation.valid ? "Review MRI orientation to continue" : "Validation failed",
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setSubmittingUpload(false);
    }
  };

  const decideOrientation = async (confirmed: boolean) => {
    if (!currentCaseId || !orientationConfirmation) {
      return;
    }
    setOrientationSubmitting(true);
    setStatusMessage(null);
    try {
      await apiJson<OrientationConfirmation>(
        `/api/v1/cases/${currentCaseId}/orientation/confirm`,
        {
          method: "POST",
          body: JSON.stringify({
            proposal_signature: orientationConfirmation.proposal_signature,
            confirmed,
          }),
        },
      );
      await refreshCase(currentCaseId);
      await refreshJobs(currentCaseId);
      await refreshCaseSummaries();
      setOrientationReviewOpen(false);
      setStatusMessage(
        confirmed
          ? "Orientation confirmed; initial alignment can now be prepared"
          : "Orientation rejected; registration remains blocked",
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Could not save orientation decision");
    } finally {
      setOrientationSubmitting(false);
    }
  };

  const startInitialAlignment = async () => {
    if (!currentCaseId) {
      return;
    }
    setProcessing(true);
    setClientProcessingStatus("Preparing Initial Alignment");
    setStatusMessage(null);
    try {
      await apiJson(`/api/v1/cases/${currentCaseId}/initial-alignment`, {
        method: "POST",
      });
      await refreshCase(currentCaseId);
      await refreshJobs(currentCaseId);
      await refreshCaseSummaries();
      setStatusMessage("Masked rigid and affine candidates are being evaluated");
    } catch (err) {
      setClientProcessingStatus(null);
      setProcessing(false);
      setStatusMessage(err instanceof Error ? err.message : "Could not prepare initial alignment");
    }
  };

  const decideInitialAlignment = async (accepted: boolean) => {
    if (!currentCaseId || !initialAlignment) {
      return;
    }
    if (accepted && !selectedAlignmentCandidate) {
      setStatusMessage("Select one alignment candidate before accepting");
      return;
    }
    setAlignmentSubmitting(true);
    setStatusMessage(null);
    try {
      await apiJson<InitialAlignmentReview>(
        `/api/v1/cases/${currentCaseId}/initial-alignment/decision`,
        {
          method: "POST",
          body: JSON.stringify({
            run_signature: initialAlignment.run_signature,
            accepted,
            candidate_name: accepted ? selectedAlignmentCandidate : null,
          }),
        },
      );
      await refreshCase(currentCaseId);
      await refreshJobs(currentCaseId);
      await refreshCaseSummaries();
      setAlignmentReviewOpen(false);
      setStatusMessage(
        accepted
          ? "Initial alignment approved; BrainReg nonlinear registration is ready"
          : "All initial-alignment candidates were rejected; registration remains blocked",
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Could not save alignment decision");
    } finally {
      setAlignmentSubmitting(false);
    }
  };

  const handlePrimaryWorkflowAction = () => {
    if (!isGuidedGubraCase) {
      void runRegistration();
      return;
    }
    if (!orientationConfirmed) {
      setOrientationReviewOpen(true);
      return;
    }
    if (alignmentReady) {
      setSelectedAlignmentCandidate(
        initialAlignment?.selected_candidate_name ?? initialAlignment?.candidates[0]?.name ?? null,
      );
      setAlignmentReviewOpen(true);
      return;
    }
    if (alignmentApproved) {
      if (alignmentArtifactsSigned) {
        void runRegistration();
      } else {
        void startInitialAlignment();
      }
      return;
    }
    if (!initialAlignment || alignmentFailed) {
      void startInitialAlignment();
    }
  };

  const runRegistration = async () => {
    if (!currentCaseId) {
      return;
    }
    setProcessing(true);
    setClientProcessingStatus(
      isGuidedGubraCase ? "Gubra Registration Queued" : "Processing Queued",
    );
    setStatusMessage(null);
    setPositiveControlValidation(null);
    try {
      await apiJson(`/api/v1/cases/${currentCaseId}/process`, {
        method: "POST",
        body: JSON.stringify({ atlas_mode: "single" }),
      });
      const details = await refreshCase(currentCaseId);
      await refreshJobs(currentCaseId);
      await refreshCaseSummaries();
      await showDefaultViewerSlice(details).catch(() => setViewerSlice(null));
      if (isPipelineCompleteStatus(details.status) || isPipelineFailedStatus(details.status)) {
        setClientProcessingStatus(null);
        setProcessing(false);
        setStatusMessage(
          isPipelineFailedStatus(details.status) ? "Registration failed" : "Registration completed",
        );
      } else {
        setClientProcessingStatus(activeProcessingStatus(details.status));
        setStatusMessage(
          isGuidedGubraCase
            ? "BrainReg registration queued; nonlinear QC can take several minutes"
            : "Processing queued; ANTs registration can take several minutes",
        );
      }
    } catch (err) {
      setClientProcessingStatus(null);
      setProcessing(false);
      setStatusMessage(err instanceof Error ? err.message : "Could not start registration");
    }
  };

  const lookupCoordinate = async () => {
    if (!currentCaseId) {
      return;
    }
    try {
      let voxelCoordinate: VoxelCoordinatePayload;
      if (coordinateMode === "physical") {
        const payload = await apiJson<CoordinateMappingPayload>(
          `/api/v1/cases/${currentCaseId}/coordinates/physical?x=${Number(coord.x)}&y=${Number(coord.y)}&z=${Number(coord.z)}&plane=${plane}`,
        );
        voxelCoordinate = payload.voxel_coordinate;
        setCoord({
          x: String(voxelCoordinate.x),
          y: String(voxelCoordinate.y),
          z: String(voxelCoordinate.z),
        });
      } else {
        voxelCoordinate = {
          x: Number(coord.x),
          y: Number(coord.y),
          z: Number(coord.z),
        };
      }

      const payload = await apiJson<RegionLookup>(
        `/api/v1/cases/${currentCaseId}/region?x=${voxelCoordinate.x}&y=${voxelCoordinate.y}&z=${voxelCoordinate.z}`,
      );
      const region = regionFromLookup(payload);
      setSelectedRegion(region);
      setSliceIndex(clampSlice(sliceIndexFromVoxel(plane, payload.voxel_coordinate), maxSliceIndex));
      setStatusMessage(region ? `Selected ${region.name}` : "No labeled region found at this coordinate");
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Coordinate lookup failed");
    }
  };

  const changePlane = (nextPlane: Plane) => {
    const nextIndex = defaultSliceIndex(nextPlane, dimensions);
    setPlane(nextPlane);
    setSliceIndex(nextIndex);
    setViewerRotation(0);
  };

  const changeViewerZoom = (delta: number) => {
    setViewerZoom((value) => clampNumber(Math.round((value + delta) * 100) / 100, 0.65, 2.5));
  };

  const rotateViewer = (degrees: number) => {
    setViewerRotation((value) => normalizeRotation(value + degrees));
  };

  const resetViewerView = () => {
    setViewerZoom(1);
    setViewerRotation(0);
  };

  const updateLabelOpacity = (value: number) => {
    setLabelOpacity(clampSlice(Math.round(value), 100) / 100);
  };

  const handleOpacityKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    const currentValue = Math.round(labelOpacity * 100);
    const nextValue = keyboardRangeValue(event, currentValue, 0, 100, 5);
    if (nextValue === null) {
      return;
    }
    event.preventDefault();
    updateLabelOpacity(nextValue);
  };

  const handleSliceKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    const nextValue = keyboardRangeValue(event, clampedSliceIndex, 0, maxSliceIndex, 10);
    if (nextValue === null) {
      return;
    }
    event.preventDefault();
    setSliceIndex(nextValue);
  };

  const selectedCaseLabel = caseDetails?.case_name ?? uploadResult?.case_name ?? "";
  const hasVoxelWarning = hasVoxelThicknessWarning(activeWarnings, caseDetails?.metadata?.spacing);
  const atlasName = isGuidedGubraCase
    ? "Perens/Gubra Stereotaxic MRI Mouse Atlas"
    : "Ma/NITRC Xe2 Extended Atlas";
  const selectedRegionType = isGuidedGubraCase
    ? "Official atlas region"
    : selectedRegion?.region_id && selectedRegion.region_id >= 1000
      ? "Derived"
      : "Trusted";
  const exportNames = caseDetails?.artifacts.exports ?? [];
  const availableDownloads = [
    {
      key: "transformed_labels",
      label: "Download Labels (NIfTI)",
      available: Boolean(caseDetails?.artifacts.transformed_labels),
    },
    {
      key: "registered_mri",
      label: "Download Registered MRI",
      available: Boolean(caseDetails?.artifacts.registered_mri),
    },
    {
      key: "preprocessed_mri",
      label: "Download Preprocessed MRI",
      available: Boolean(caseDetails?.artifacts.preprocessed_mri),
    },
  ].filter((item) => item.available);
  const qcImageUrl =
    currentCaseId && viewerSlice
      ? qcSliceUrl(
          currentCaseId,
          viewerSlice.plane,
          viewerSlice.slice_index,
          labelsVisible,
          labelOpacity,
          caseDetails?.updated_at_utc,
        )
      : null;
  const niivueVolumeUrls =
    currentCaseId && caseDetails?.artifacts.registered_mri
      ? {
          mri: downloadArtifactUrl(currentCaseId, "registered_mri", caseDetails.updated_at_utc),
          labels: caseDetails.artifacts.transformed_labels
            ? downloadArtifactUrl(currentCaseId, "transformed_labels", caseDetails.updated_at_utc)
            : null,
        }
      : null;
  const spacingText = caseDetails?.metadata?.spacing?.length
    ? `${caseDetails.metadata.spacing.slice(0, 3).map((value) => value.toFixed(3)).join(" x ")} mm`
    : "Not available";
  const dimensionText = dimensions.length ? dimensions.slice(0, 3).join(" x ") : "Not available";

  const toggleHeaderPanel = (panel: Exclude<HeaderPanel, null>) => {
    setHeaderPanel((currentPanel) => (currentPanel === panel ? null : panel));
  };

  return (
    <main className="workspace">
      <header className="workspace-header">
        <button
          className={`header-icon ${headerPanel === "navigation" ? "active" : ""}`}
          type="button"
          onClick={() => toggleHeaderPanel("navigation")}
          title="Case navigator"
        >
          <Menu size={21} />
        </button>
        <div className="brand-mark compact">
          <Brain size={24} aria-hidden="true" />
          <span>Mouse MRI Atlas Explorer</span>
        </div>

        <div className="case-switcher">
          <span>Case:</span>
          <select
            aria-label="Previous cases"
            value={currentCaseId ?? ""}
            onChange={(event) => {
              void selectCase(event.target.value);
            }}
          >
            <option value="">{caseSummaries.length ? "Select previous case" : "No saved cases"}</option>
            {currentCaseId && !caseSummaries.some((item) => item.case_id === currentCaseId) && (
              <option value={currentCaseId}>{selectedCaseLabel || currentCaseId}</option>
            )}
            {caseSummaries.map((item) => (
              <option value={item.case_id} key={item.case_id}>
                {item.case_name}
              </option>
            ))}
          </select>
          <button className="header-action" type="button" onClick={() => setCreateOpen(true)}>
            <Upload size={16} />
            New case
          </button>
        </div>

        <div className="header-badges">
          <StatusBadge label={currentStatus} />
          <ConfidenceBadge confidence={confidence} />
          {hasVoxelWarning && (
            <span className="warning-badge">
              <AlertTriangle size={16} />
              Voxel thickness warning
            </span>
          )}
        </div>

        <div className="header-tools">
          <button
            className={`header-icon ${headerPanel === "status" ? "active" : ""}`}
            type="button"
            onClick={() => toggleHeaderPanel("status")}
            title="System status"
          >
            <HelpCircle size={18} />
          </button>
          <button
            className={`header-icon ${headerPanel === "settings" ? "active" : ""}`}
            type="button"
            onClick={() => toggleHeaderPanel("settings")}
            title="Display settings"
          >
            <Settings size={18} />
          </button>
          <button
            className={`header-icon ${headerPanel === "account" ? "active" : ""}`}
            type="button"
            onClick={() => toggleHeaderPanel("account")}
            title={user.name}
          >
            <UserCircle size={19} />
          </button>
          <button className="header-icon" type="button" onClick={onSignOut} title="Sign out">
            <LogOut size={18} />
          </button>
        </div>
      </header>

      {headerPanel && (
        <section className="header-popover" aria-label="Header panel">
          {headerPanel === "navigation" && (
            <>
              <div className="popover-heading">
                <strong>Cases</strong>
              </div>
              <div className="case-list">
                {caseSummaries.length ? (
                  caseSummaries.slice(0, 12).map((item) => (
                    <button
                      className={item.case_id === currentCaseId ? "case-list-item active" : "case-list-item"}
                      type="button"
                      key={item.case_id}
                      onClick={() => {
                        void selectCase(item.case_id);
                        setHeaderPanel(null);
                      }}
                    >
                      <strong>{item.case_name}</strong>
                      <span>{item.status}</span>
                    </button>
                  ))
                ) : (
                  <p className="muted">No saved cases</p>
                )}
              </div>
            </>
          )}

          {headerPanel === "status" && (
            <div className="popover-grid">
              <InfoRow label="Atlas" value={atlasName} />
              <InfoRow label="Case" value={selectedCaseLabel || "Not selected"} />
              <InfoRow label="Status" value={currentStatus} />
              <InfoRow label="Regions" value={String(regions.length)} />
              <InfoRow label="Spacing" value={spacingText} />
            </div>
          )}

          {headerPanel === "settings" && (
            <div className="popover-grid">
              <label className="switch-line">
                <span>Labels</span>
                <input
                  type="checkbox"
                  checked={labelsVisible}
                  onChange={(event) => setLabelsVisible(event.target.checked)}
                />
              </label>
              <label className="range-field">
                <span>Label opacity</span>
                <output>{Math.round(labelOpacity * 100)}%</output>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={Math.round(labelOpacity * 100)}
                  onChange={(event) => updateLabelOpacity(Number(event.currentTarget.value))}
                  onInput={(event) => updateLabelOpacity(Number(event.currentTarget.value))}
                  onKeyDown={handleOpacityKeyDown}
                />
              </label>
              <SegmentedControl<Plane>
                value={plane}
                options={[
                  ["axial", "Axial"],
                  ["coronal", "Coronal"],
                  ["sagittal", "Sagittal"],
                ]}
                onChange={changePlane}
              />
            </div>
          )}

          {headerPanel === "account" && (
            <div className="popover-grid">
              <InfoRow label="Name" value={user.name} />
              <InfoRow label="Email" value={user.email} />
              <InfoRow label="Cases" value={String(caseSummaries.length)} />
              <button className="ghost-button" type="button" onClick={onSignOut}>
                <LogOut size={15} />
                Sign out
              </button>
            </div>
          )}
        </section>
      )}

      {createOpen && (
        <aside className="case-drawer" aria-label="Create case">
          <div className="drawer-heading">
            <h2>
              <Upload size={18} />
              Create Case
            </h2>
            <button className="header-icon" type="button" onClick={() => setCreateOpen(false)} title="Close">
              <XCircle size={18} />
            </button>
          </div>
          <form className="case-form" onSubmit={submitCase}>
            <LabeledInput
              label="Case name"
              value={form.caseName}
              onChange={(value) => setForm({ ...form, caseName: value })}
              required
            />
            <LabeledInput
              label="Strain"
              value={form.strain}
              onChange={(value) => setForm({ ...form, strain: value })}
              required
            />
            <div className="field-grid two">
              <LabeledInput
                label="Age"
                type="number"
                value={form.ageValue}
                onChange={(value) => setForm({ ...form, ageValue: value })}
              />
              <label className="stacked-field">
                <span>Age unit</span>
                <select
                  value={form.ageUnit}
                  onChange={(event) => setForm({ ...form, ageUnit: event.target.value })}
                >
                  <option value="">Unknown</option>
                  <option value="weeks">weeks</option>
                  <option value="months">months</option>
                </select>
              </label>
            </div>
            <div className="field-grid two">
              <label className="stacked-field">
                <span>Sex</span>
                <select
                  value={form.sex}
                  onChange={(event) => setForm({ ...form, sex: event.target.value })}
                >
                  <option value="unknown">Unknown</option>
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                </select>
              </label>
              <LabeledInput
                label="Condition"
                value={form.condition}
                onChange={(value) => setForm({ ...form, condition: value })}
              />
            </div>
            <LabeledInput
              label="Imaging type"
              value={form.imagingType}
              onChange={(value) => setForm({ ...form, imagingType: value })}
              required
            />
            <div className="field-grid two">
              <ToggleSelect
                label="Contrast agent"
                value={form.contrastAgent}
                onChange={(value) => setForm({ ...form, contrastAgent: value })}
              />
              <ToggleSelect
                label="Skull stripped"
                value={form.skullStripped}
                onChange={(value) => setForm({ ...form, skullStripped: value })}
              />
            </div>
            <FilePicker label="MRI NIfTI" required file={mriFile} onChange={setMriFile} />
            <FilePicker label="Brain mask" required file={maskFile} onChange={setMaskFile} />
            <FilePicker label="JSON metadata" file={jsonFile} onChange={setJsonFile} />
            <button className="primary-button" type="submit" disabled={submittingUpload}>
              {submittingUpload ? <Loader2 className="spin" size={18} /> : <ShieldCheck size={18} />}
              Validate files
            </button>
          </form>
        </aside>
      )}

      {orientationReviewOpen && currentCaseId && orientationConfirmation && (
        <div className="orientation-review-backdrop" role="presentation">
          <section
            className="orientation-review-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="orientation-review-title"
          >
            <div className="orientation-review-heading">
              <div>
                <span className="orientation-kicker">Required before registration</span>
                <h2 id="orientation-review-title">Confirm MRI orientation</h2>
              </div>
              <button
                className="header-icon"
                type="button"
                onClick={() => setOrientationReviewOpen(false)}
                title="Close orientation review"
                aria-label="Close orientation review"
              >
                <XCircle size={18} />
              </button>
            </div>

            <div className="orientation-summary">
              <span>
                Detected <strong>{orientationConfirmation.proposal.detected_axis_codes.join("")}</strong>
              </span>
              <span>
                Displayed as <strong>{orientationConfirmation.proposal.canonical_axis_codes.join("")}</strong>
              </span>
              <span>
                Mask outline <strong>cyan</strong>
              </span>
            </div>

            <div className="orientation-preview-grid">
              {(["axial", "coronal", "sagittal"] as Plane[]).map((previewPlane) => (
                <figure className="orientation-preview" key={previewPlane}>
                  <img
                    src={orientationPreviewUrl(
                      currentCaseId,
                      previewPlane,
                      orientationConfirmation.proposal_signature,
                    )}
                    alt={`${planeLabel(previewPlane)} MRI with brain-mask outline and direction markers`}
                  />
                  <figcaption>{planeLabel(previewPlane)}</figcaption>
                </figure>
              ))}
            </div>

            <div className="orientation-review-note">
              <ShieldCheck size={17} />
              <span>Confirm only if the anatomy and A/P, L/R, D/V markers are correct in all three views.</span>
            </div>

            <div className="orientation-review-actions">
              <button
                className="ghost-button danger"
                type="button"
                disabled={orientationSubmitting}
                onClick={() => void decideOrientation(false)}
              >
                <XCircle size={16} />
                Reject orientation
              </button>
              <button
                className="primary-button"
                type="button"
                disabled={orientationSubmitting}
                onClick={() => void decideOrientation(true)}
              >
                {orientationSubmitting ? <Loader2 className="spin" size={17} /> : <CheckCircle2 size={17} />}
                Orientation is correct
              </button>
            </div>
          </section>
        </div>
      )}

      {alignmentReviewOpen && currentCaseId && initialAlignment && initialAlignment.candidates.length > 0 && (
        <div className="orientation-review-backdrop" role="presentation">
          <section
            className="orientation-review-dialog alignment-review-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="alignment-review-title"
          >
            <div className="orientation-review-heading">
              <div>
                <span className="orientation-kicker">Affine checkpoint</span>
                <h2 id="alignment-review-title">Choose the correct initial alignment</h2>
              </div>
              <button
                className="header-icon"
                type="button"
                onClick={() => setAlignmentReviewOpen(false)}
                title="Close initial-alignment review"
                aria-label="Close initial-alignment review"
              >
                <XCircle size={18} />
              </button>
            </div>

            <div className="alignment-legend" aria-label="Alignment overlay legend">
              <span><b className="alignment-key subject" />Subject mask</span>
              <span><b className="alignment-key atlas" />Atlas mask</span>
              <span><b className="alignment-key intensity" />Atlas MRI overlay</span>
              <strong>No labels or nonlinear warp applied</strong>
            </div>

            <div className="alignment-candidate-tabs" role="tablist" aria-label="QC-approved alignments">
              {initialAlignment.candidates.map((candidate) => (
                <button
                  className={
                    candidate.name === selectedAlignmentCandidate
                      ? "alignment-candidate-tab active"
                      : "alignment-candidate-tab"
                  }
                  type="button"
                  role="tab"
                  aria-selected={candidate.name === selectedAlignmentCandidate}
                  key={candidate.name}
                  onClick={() => setSelectedAlignmentCandidate(candidate.name)}
                >
                  <span>Candidate {candidate.rank}</span>
                  <strong>{alignmentCandidateLabel(candidate.name)}</strong>
                  <em>Mask Dice {formatScore(candidate.overlap.dice)}</em>
                </button>
              ))}
            </div>

            {initialAlignment.candidates
              .filter((candidate) => candidate.name === selectedAlignmentCandidate)
              .map((candidate) => (
                <div className="alignment-candidate-detail" key={candidate.name}>
                  <div className="alignment-metrics">
                    <InfoRow label="Mask Dice" value={formatScore(candidate.overlap.dice)} />
                    <InfoRow label="Precision" value={formatScore(candidate.overlap.precision)} />
                    <InfoRow label="Recall" value={formatScore(candidate.overlap.recall)} />
                    <InfoRow label="Scale determinant" value={candidate.geometry.determinant.toFixed(3)} />
                    <InfoRow label="Directional distortion" value={candidate.geometry.condition_number.toFixed(3)} />
                    <InfoRow label="Reflection" value={candidate.geometry.contains_reflection ? "Rejected" : "None"} />
                  </div>
                  <div className="orientation-preview-grid alignment-preview-grid">
                    {(["axial", "coronal", "sagittal"] as Plane[]).map((previewPlane) => (
                      <figure className="orientation-preview" key={previewPlane}>
                        <img
                          src={initialAlignmentPreviewUrl(
                            currentCaseId,
                            candidate.name,
                            previewPlane,
                            initialAlignment.run_signature,
                          )}
                          alt={`${planeLabel(previewPlane)} subject and atlas initial-alignment overlay`}
                        />
                        <figcaption>{planeLabel(previewPlane)}</figcaption>
                      </figure>
                    ))}
                  </div>
                </div>
              ))}

            <div className="orientation-review-note">
              <ShieldCheck size={17} />
              <span>
                Accept only when the atlas contour follows the whole brain in all three planes. Internal regions are not judged at this stage.
              </span>
            </div>

            <div className="orientation-review-actions">
              <button
                className="ghost-button danger"
                type="button"
                disabled={alignmentSubmitting}
                onClick={() => void decideInitialAlignment(false)}
              >
                <XCircle size={16} />
                Reject all candidates
              </button>
              <button
                className="primary-button"
                type="button"
                disabled={alignmentSubmitting || !selectedAlignmentCandidate}
                onClick={() => void decideInitialAlignment(true)}
              >
                {alignmentSubmitting ? <Loader2 className="spin" size={17} /> : <CheckCircle2 size={17} />}
                Accept selected alignment
              </button>
            </div>
          </section>
        </div>
      )}

      <div className="workspace-grid">
        <aside className="left-rail atlas-rail" aria-label="Atlas regions">
          <section className="atlas-panel app-panel">
            <div className="panel-heading">
              <h2>
                <Layers size={18} />
                Atlas Regions
              </h2>
              <button
                className={`header-icon ${labelsVisible ? "active" : ""}`}
                type="button"
                onClick={() => setLabelsVisible((value) => !value)}
                aria-label={labelsVisible ? "Hide labels" : "Show labels"}
                title={labelsVisible ? "Hide labels" : "Show labels"}
              >
                {labelsVisible ? <Eye size={17} /> : <EyeOff size={17} />}
              </button>
            </div>
            <div className="search-field">
              <Search size={17} aria-hidden="true" />
              <input
                value={regionQuery}
                onChange={(event) => setRegionQuery(event.target.value)}
                placeholder="Search region"
              />
            </div>
            <div className="region-table" role="table" aria-label="Atlas regions">
              <div className="region-row header" role="row">
                <span>ID</span>
                <span>Name</span>
                <span>Type</span>
              </div>
              {filteredRegions.map((region) => (
                <button
                  className="region-row"
                  type="button"
                  key={region.region_id}
                  onClick={() => setSelectedRegion(region)}
                >
                  <span className="swatch" style={{ backgroundColor: region.color ?? colorForId(region.region_id) }} />
                  <span>{region.region_id}</span>
                  <span>{region.name}</span>
                  <span className={region.region_id >= 1000 ? "badge derived" : "badge trusted"}>
                    {region.region_id >= 1000 ? "D" : "T"}
                  </span>
                </button>
              ))}
            </div>
            <div className="atlas-legend">
              <span>
                <b className="badge trusted">T</b>
                Trusted
              </span>
              <span>
                <b className="badge derived">D</b>
                Derived
              </span>
              <strong>{displayedRegions.length} shown</strong>
            </div>
          </section>
        </aside>

        <section className="viewer-shell" aria-label="MRI viewer">
          <div className="viewer-toolbar">
            <SegmentedControl<Plane>
              value={plane}
              options={[
                ["axial", "Axial"],
                ["coronal", "Coronal"],
                ["sagittal", "Sagittal"],
              ]}
              onChange={changePlane}
            />
            <div className="viewer-toolbar-actions">
              <span className="mode-pill">Aligned</span>
              <SegmentedControl<LabelScope>
                value={activeLabelScope}
                options={
                  isGuidedGubraCase
                    ? [["all", "Official labels"]]
                    : [
                        ["trusted", "Trusted"],
                        ["all", "All labels"],
                      ]
                }
                onChange={setLabelScope}
              />
              <button
                className={`icon-toggle ${labelsVisible ? "active" : ""}`}
                type="button"
                onClick={() => setLabelsVisible((value) => !value)}
                aria-label={labelsVisible ? "Hide labels" : "Show labels"}
                title={labelsVisible ? "Hide labels" : "Show labels"}
              >
                {labelsVisible ? <Eye size={17} /> : <EyeOff size={17} />}
                Labels
              </button>
              <div className="viewer-tools" aria-label="Viewer tools">
                <button
                  className="viewer-tool-button"
                  type="button"
                  onClick={() => changeViewerZoom(-0.1)}
                  title="Zoom out"
                  aria-label="Zoom out"
                >
                  <ZoomOut size={15} />
                </button>
                <span className="zoom-readout">{Math.round(viewerZoom * 100)}%</span>
                <button
                  className="viewer-tool-button"
                  type="button"
                  onClick={() => changeViewerZoom(0.1)}
                  title="Zoom in"
                  aria-label="Zoom in"
                >
                  <ZoomIn size={15} />
                </button>
                <button
                  className="viewer-tool-button text-reset"
                  type="button"
                  onClick={resetViewerView}
                  title="Reset view"
                  aria-label="Reset view"
                >
                  1:1
                </button>
              </div>
            </div>
          </div>

          <div className="viewer-stage">
            {niivueVolumeUrls ? (
              <NiiVueVolumeViewer
                caseId={currentCaseId ?? ""}
                mriUrl={niivueVolumeUrls.mri}
                labelsUrl={niivueVolumeUrls.labels}
                regions={regions}
                labelScope={activeLabelScope}
                derivedParentMap={derivedParentMap}
                plane={plane}
                sliceIndex={clampedSliceIndex}
                maxSliceIndex={maxSliceIndex}
                labelsVisible={labelsVisible}
                labelOpacity={labelOpacity}
                viewerZoom={viewerZoom}
                overlaySlice={
                  viewerSlice?.plane === plane && viewerSlice.slice_index === clampedSliceIndex ? viewerSlice : null
                }
                onPickLabel={(labelId) => {
                  const region = regions.find((item) => item.region_id === labelId) ?? null;
                  setSelectedRegion(region);
                }}
              />
            ) : viewerSlice && qcImageUrl ? (
              <QCSliceImage
                slice={viewerSlice}
                imageUrl={qcImageUrl}
                zoom={viewerZoom}
                rotation={viewerRotation}
                onPickLabel={(labelId) => {
                  const region = regions.find((item) => item.region_id === labelId) ?? null;
                  setSelectedRegion(region);
                }}
              />
            ) : (
              <div className="empty-viewer">
                <Brain size={56} aria-hidden="true" />
                <strong>2D viewer</strong>
                <span>{caseDetails ? "Run registration to review labels" : "Create or select a case"}</span>
              </div>
            )}
          </div>

          <div className="slice-strip" aria-label="Slice picker">
            <button
              aria-label="First slice"
              className="slice-nav"
              disabled={clampedSliceIndex === 0}
              type="button"
              onClick={() => setSliceIndex(0)}
              title="First slice"
            >
              <SkipBack size={16} />
            </button>
            <button
              aria-label="Previous slice"
              className="slice-nav"
              disabled={clampedSliceIndex === 0}
              type="button"
              onClick={() => setSliceIndex((value) => clampSlice(value - 1, maxSliceIndex))}
              title="Previous slice"
            >
              <ChevronLeft size={17} />
            </button>
            <div className="slice-scroll">
              {sliceOptions(maxSliceIndex, clampedSliceIndex).map((index) => (
                <button
                  key={index}
                  className={index === clampedSliceIndex ? "slice-chip active" : "slice-chip"}
                  type="button"
                  onClick={() => setSliceIndex(index)}
                  title={`${planeLabel(plane)} slice ${index}`}
                >
                  <span className="slice-thumb" />
                  <strong>
                    {planeLabel(plane)}: {index}
                  </strong>
                </button>
              ))}
            </div>
            <button
              aria-label="Next slice"
              className="slice-nav"
              disabled={clampedSliceIndex === maxSliceIndex}
              type="button"
              onClick={() => setSliceIndex((value) => clampSlice(value + 1, maxSliceIndex))}
              title="Next slice"
            >
              <ChevronRight size={17} />
            </button>
            <button
              aria-label="Last slice"
              className="slice-nav"
              disabled={clampedSliceIndex === maxSliceIndex}
              type="button"
              onClick={() => setSliceIndex(maxSliceIndex)}
              title="Last slice"
            >
              <SkipForward size={16} />
            </button>
            <div className="slice-summary">Slice {clampedSliceIndex + 1} of {maxSliceIndex + 1}</div>
          </div>
        </section>

        <aside className="right-rail" aria-label="Case details">
          <section className="info-panel selected-region-panel">
            <h2>Selected Region</h2>
            {selectedRegion ? (
              <div className="selected-region">
                <span
                  className="large-swatch"
                  style={{ backgroundColor: selectedRegion.color ?? colorForId(selectedRegion.region_id) }}
                />
                <strong>{selectedRegion.name}</strong>
                <InfoRow label="ID" value={String(selectedRegion.region_id)} />
                <InfoRow label="Type" value={selectedRegionType} />
                <InfoRow label="Group" value={selectedRegion.parent ?? "Not recorded"} />
              </div>
            ) : (
              <p className="muted">Click a colored region or atlas row</p>
            )}
          </section>

          <section className="info-panel">
            <h2>
              <Layers size={16} />
              Atlas / Reference
            </h2>
            <strong>{atlasName}</strong>
            <InfoRow
              label="Route"
              value={
                isGuidedGubraCase
                  ? "Approved affine + BrainReg nonlinear"
                  : "Single atlas registration"
              }
            />
            <InfoRow label="MRI" value="T2-weighted, C57BL/6J adult" />
            <InfoRow label="Dimensions" value={dimensionText} />
            <InfoRow label="Spacing" value={spacingText} />
          </section>

          <section className="info-panel">
            <h2>
              <MapPin size={16} />
              Coordinate Search
            </h2>
            <SegmentedControl<CoordinateMode>
              value={coordinateMode}
              options={[
                ["voxel", "Voxel"],
                ["physical", "Physical"],
              ]}
              onChange={setCoordinateMode}
            />
            <div className="coordinate-grid">
              {(["x", "y", "z"] as const).map((axis) => (
                <label key={axis}>
                  <span>{axis.toUpperCase()}</span>
                  <input
                    value={coord[axis]}
                    onChange={(event) => setCoord({ ...coord, [axis]: event.target.value })}
                  />
                </label>
              ))}
              <button className="small-button" type="button" onClick={lookupCoordinate}>
                Go
              </button>
            </div>
          </section>

          <section className="info-panel">
            <h2>
              <SlidersHorizontal size={16} />
              Slice Controls
            </h2>
            <label className="range-field">
              <span>Slice ({planeLabel(plane)})</span>
              <output>
                {clampedSliceIndex} / {maxSliceIndex}
              </output>
              <input
                type="range"
                min={0}
                max={maxSliceIndex}
                step={1}
                value={clampedSliceIndex}
                onChange={(event) => setSliceIndex(clampSlice(Number(event.currentTarget.value), maxSliceIndex))}
                onInput={(event) => setSliceIndex(clampSlice(Number(event.currentTarget.value), maxSliceIndex))}
                onKeyDown={handleSliceKeyDown}
              />
            </label>
            <label className="range-field">
              <span>Label opacity</span>
              <output>{Math.round(labelOpacity * 100)}%</output>
              <input
                type="range"
                min={0}
                max={100}
                value={Math.round(labelOpacity * 100)}
                onChange={(event) => updateLabelOpacity(Number(event.currentTarget.value))}
                onInput={(event) => updateLabelOpacity(Number(event.currentTarget.value))}
                onKeyDown={handleOpacityKeyDown}
              />
            </label>
            <label className="switch-line">
              <span>Labels</span>
              <input
                type="checkbox"
                checked={labelsVisible}
                onChange={(event) => setLabelsVisible(event.target.checked)}
              />
            </label>
          </section>

          <section className="info-panel">
            <h2>Readiness Check</h2>
            <ConfidenceMeter confidence={confidence} />
            <ValidationList errors={activeErrors} warnings={activeWarnings} />
            <div className="compat-grid">
              <CheckLine label="Same shape" ok={caseDetails?.mask_metadata?.shape_matches_mri} />
              <CheckLine label="Same spacing" ok={caseDetails?.mask_metadata?.spacing_matches_mri} />
              <CheckLine label="Usable mask" ok={caseDetails?.mask_metadata?.is_valid_mask} />
            </div>
            {statusMessage && <div className="inline-alert neutral">{statusMessage}</div>}
            {orientationConfirmation && !orientationConfirmed && (
              <button
                className="ghost-button"
                type="button"
                onClick={() => setOrientationReviewOpen(true)}
              >
                <Eye size={16} />
                Review orientation
              </button>
            )}
            <button
              className="primary-button"
              type="button"
              disabled={!canRun || isBusy || isComplete || blockingFailure}
              onClick={handlePrimaryWorkflowAction}
            >
              {isBusy ? (
                <Loader2 className="spin" size={18} />
              ) : isComplete ? (
                <CheckCircle2 size={18} />
              ) : blockingFailure ? (
                <XCircle size={18} />
              ) : (
                <Play size={18} />
              )}
              {runButtonLabel}
            </button>
          </section>

          {positiveControlValidation && (
            <section className="info-panel positive-control-panel">
              <h2>
                <ShieldCheck size={16} />
                Scientific Validation
              </h2>
              {positiveControlConfidence(positiveControlValidation) === "low" && (
                <div className="inline-alert error">
                  Ground-truth validation is low; review this case as QC evidence, not a final anatomical result.
                </div>
              )}
              <div className="score-grid">
                <div className="score-pill">
                  <span>Foreground Dice</span>
                  <strong>{formatScore(positiveControlValidation.foreground_dice)}</strong>
                </div>
                <div className="score-pill">
                  <span>Weighted Region Dice</span>
                  <strong>{formatScore(positiveControlValidation.weighted_mean_region_dice)}</strong>
                </div>
                <div className="score-pill">
                  <span>Internal Accuracy</span>
                  <strong>{formatScore(positiveControlValidation.voxel_accuracy_inside_ground_truth_foreground)}</strong>
                </div>
              </div>
              <InfoRow label="Compared regions" value={String(positiveControlValidation.region_count)} />
              <InfoRow label="Grid match" value={positiveControlValidation.ground_truth_alignment ?? "Not recorded"} />
              {positiveControlValidation.weakest_regions.length > 0 && (
                <div className="weak-region-list">
                  <span>Weakest regions</span>
                  {positiveControlValidation.weakest_regions.map((region) => (
                    <div key={region.region_id}>
                      <strong>{regionName(region.region_id, regions)}</strong>
                      <em>{formatScore(region.dice)}</em>
                    </div>
                  ))}
                </div>
              )}
              {currentCaseId && positiveControlValidation.qc_image_available && (
                <a
                  className="download-button"
                  href={`${API_BASE_URL}/api/v1/cases/${currentCaseId}/validation/positive-control/qc-image`}
                  target="_blank"
                  rel="noreferrer"
                >
                  <Eye size={14} />
                  Open comparison image
                </a>
              )}
            </section>
          )}

          <section className="info-panel">
            <h2>
              <Download size={16} />
              Download Results
            </h2>
            {currentCaseId && availableDownloads.length ? (
              <div className="download-list">
                {availableDownloads.map((item) => (
                  <a
                    className="download-button"
                    href={`${API_BASE_URL}/api/v1/cases/${currentCaseId}/downloads/${item.key}`}
                    key={item.key}
                  >
                    <Download size={14} />
                    {item.label}
                  </a>
                ))}
              </div>
            ) : exportNames.length ? (
              <div className="export-list">
                {exportNames.map((name) => (
                  <span key={name}>{name}</span>
                ))}
              </div>
            ) : (
              <p className="muted">No exported files recorded yet</p>
            )}
          </section>

          <section className="info-panel">
            <h2>Processing</h2>
            <div className="job-list">
              {jobs.length ? (
                jobs.slice(-4).map((job) => (
                  <div className="job-row" key={job.job_id}>
                    <span>{job.job_type}</span>
                    <strong>{job.status}</strong>
                  </div>
                ))
              ) : (
                <p className="muted">No jobs yet</p>
              )}
            </div>
          </section>
        </aside>
      </div>
    </main>
  );
}

function PanelSection({
  title,
  icon,
  open,
  onToggle,
  children,
}: {
  title: string;
  icon: React.ReactNode;
  open: boolean;
  onToggle: () => void;
  children: React.ReactNode;
}) {
  return (
    <section className={`panel-section ${open ? "open" : ""}`}>
      <button className="panel-title" type="button" onClick={onToggle}>
        <span>
          {icon}
          {title}
        </span>
        {open ? <ChevronUp size={17} /> : <ChevronDown size={17} />}
      </button>
      {open && <div className="panel-body">{children}</div>}
    </section>
  );
}

function LabeledInput({
  label,
  value,
  onChange,
  required,
  type = "text",
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  required?: boolean;
  type?: string;
}) {
  return (
    <label className="stacked-field">
      <span>{label}</span>
      <input
        type={type}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        required={required}
      />
    </label>
  );
}

function ToggleSelect({
  label,
  value,
  onChange,
}: {
  label: string;
  value: "true" | "false";
  onChange: (value: "true" | "false") => void;
}) {
  return (
    <label className="stacked-field">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value as "true" | "false")}>
        <option value="false">No</option>
        <option value="true">Yes</option>
      </select>
    </label>
  );
}

function FilePicker({
  label,
  file,
  required,
  onChange,
}: {
  label: string;
  file: File | null;
  required?: boolean;
  onChange: (file: File | null) => void;
}) {
  return (
    <label className="file-picker">
      <span>
        {label}
        {required && <em>Required</em>}
      </span>
      <input
        type="file"
        accept={label.includes("JSON") ? ".json,application/json" : ".nii,.nii.gz"}
        onChange={(event) => onChange(event.target.files?.[0] ?? null)}
        required={required}
      />
      <strong>{file?.name ?? "Choose file"}</strong>
    </label>
  );
}

function SegmentedControl<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T;
  options: Array<[T, string]>;
  onChange: (value: T) => void;
}) {
  return (
    <div className="segmented-control">
      {options.map(([optionValue, label]) => (
        <button
          className={value === optionValue ? "active" : ""}
          key={optionValue}
          type="button"
          onClick={() => onChange(optionValue)}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

function StatusBadge({ label }: { label: string }) {
  return <span className="status-badge">{label}</span>;
}

function ConfidenceBadge({ confidence }: { confidence: "high" | "medium" | "low" | "unknown" }) {
  return <span className={`confidence-badge ${confidence}`}>{confidenceLabelText(confidence)}</span>;
}

function ConfidenceMeter({ confidence }: { confidence: "high" | "medium" | "low" | "unknown" }) {
  return (
    <div className={`confidence-meter ${confidence}`}>
      <div>
        <ShieldCheck size={20} />
        <strong>{confidenceLabelText(confidence)}</strong>
      </div>
      <span>Scientific confidence</span>
    </div>
  );
}

function ValidationList({ errors, warnings }: { errors: string[]; warnings: string[] }) {
  if (!errors.length && !warnings.length) {
    return (
      <div className="validation-list clean">
        <CheckCircle2 size={18} />
        <span>No warnings yet</span>
      </div>
    );
  }
  return (
    <div className="validation-list">
      {errors.map((error) => (
        <div className="validation-item error" key={error}>
          <XCircle size={16} />
          <span>{error}</span>
        </div>
      ))}
      {warnings.map((warning) => (
        <div className="validation-item warning" key={warning}>
          <AlertTriangle size={16} />
          <span>{warning}</span>
        </div>
      ))}
    </div>
  );
}

function CheckLine({ label, ok }: { label: string; ok?: boolean }) {
  return (
    <div className={`check-line ${ok ? "ok" : "missing"}`}>
      {ok ? <CheckCircle2 size={16} /> : <XCircle size={16} />}
      <span>{label}</span>
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="info-row">
      <span>{label}:</span>
      <strong>{value}</strong>
    </div>
  );
}

function formatScore(value: number | null | undefined) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "n/a";
  }
  return `${Math.round(value * 100)}%`;
}

function buildDerivedParentMap(regions: RegionRecord[]) {
  const trustedRegionByName = new Map<string, number>();
  regions.forEach((region) => {
    if (region.region_id < 1000) {
      trustedRegionByName.set(normalizeRegionName(region.name), region.region_id);
    }
  });

  const mapping = new Map<number, number>();
  regions.forEach((region) => {
    if (region.region_id < 1000 || !region.parent) {
      return;
    }
    const parentId = trustedRegionByName.get(normalizeRegionName(region.parent));
    if (parentId !== undefined) {
      mapping.set(region.region_id, parentId);
    }
  });
  return mapping;
}

function normalizeRegionName(name: string) {
  return name.trim().toLowerCase();
}

function displayLabelForScope(labelId: number, scope: LabelScope, derivedParentMap: Map<number, number>) {
  if (labelId <= 0) {
    return 0;
  }
  if (scope === "trusted" && labelId >= 1000) {
    return derivedParentMap.get(labelId) ?? 0;
  }
  return labelId;
}

function regionName(regionId: number, regions: RegionRecord[]) {
  return regions.find((region) => region.region_id === regionId)?.name ?? `Region ${regionId}`;
}

function regionFromLookup(payload: RegionLookup): RegionRecord | null {
  if (!payload.found || !payload.name) {
    return null;
  }
  return {
    region_id: payload.region_id,
    name: payload.name,
    acronym: payload.acronym,
    parent: payload.parent,
    color: payload.color,
  };
}

function sliceIndexFromVoxel(plane: Plane, voxel: VoxelCoordinatePayload) {
  if (plane === "sagittal") {
    return voxel.x;
  }
  if (plane === "coronal") {
    return voxel.y;
  }
  return voxel.z;
}

function orientationForPlane(plane: Plane): DisplayOrientation {
  if (plane === "axial") {
    return { top: "A", bottom: "P", left: "L", right: "R" };
  }
  if (plane === "sagittal") {
    return { top: "D", bottom: "V", left: "A", right: "P" };
  }
  return { top: "D", bottom: "V", left: "L", right: "R" };
}

function NiiVueVolumeViewer({
  caseId,
  mriUrl,
  labelsUrl,
  regions,
  labelScope,
  derivedParentMap,
  plane,
  sliceIndex,
  maxSliceIndex,
  labelsVisible,
  labelOpacity,
  viewerZoom,
  overlaySlice,
  onPickLabel,
}: {
  caseId: string;
  mriUrl: string;
  labelsUrl: string | null;
  regions: RegionRecord[];
  labelScope: LabelScope;
  derivedParentMap: Map<number, number>;
  plane: Plane;
  sliceIndex: number;
  maxSliceIndex: number;
  labelsVisible: boolean;
  labelOpacity: number;
  viewerZoom: number;
  overlaySlice: ViewerSlice | null;
  onPickLabel: (labelId: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const niivueRef = useRef<Niivue | null>(null);
  const onPickLabelRef = useRef(onPickLabel);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [message, setMessage] = useState("Loading NIfTI volumes");

  useEffect(() => {
    onPickLabelRef.current = onPickLabel;
  }, [onPickLabel]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }

    let cancelled = false;
    setStatus("loading");
    setMessage("Loading registered MRI and atlas labels");

    const niivue = new Niivue({
      atlasOutline: 1,
      backColor: [0, 0, 0, 1],
      crosshairColor: [0.35, 0.82, 1, 0.78],
      crosshairWidth: 1,
      dragAndDropEnabled: false,
      dragMode: DRAG_MODE.pan,
      dragModePrimary: DRAG_MODE.crosshair,
      fontMinPx: 10,
      isColorbar: false,
      isCornerOrientationText: true,
      isNearestInterpolation: true,
      isOrientationTextVisible: true,
      logLevel: "error",
      mouseEventConfig: {
        leftButton: {
          primary: DRAG_MODE.crosshair,
          withShift: DRAG_MODE.pan,
          withCtrl: DRAG_MODE.measurement,
        },
        rightButton: DRAG_MODE.pan,
        centerButton: DRAG_MODE.pan,
      },
      multiplanarPadPixels: 4,
      showAllOrientationMarkers: true,
      textHeight: 0.028,
    });

    niivue.onError = () => {
      if (!cancelled) {
        setStatus("error");
        setMessage("NiiVue could not render this case");
      }
    };
    niivue.onLocationChange = (location) => {
      const labelId = labelIdFromNiiVueLocation(location);
      if (labelId > 0) {
        onPickLabelRef.current(labelId);
      }
    };

    const loadVolumes = async () => {
      try {
        await niivue.attachToCanvas(canvas, true);
        niivue.setSliceType(niivueSliceTypeForPlane(plane));
        await niivue.loadVolumes([
          {
            url: mriUrl,
            name: "registered_mri.nii.gz",
            colormap: "gray",
            opacity: 1,
            percentileFrac: 0.02,
            ignoreZeroVoxels: true,
            colorbarVisible: false,
          },
        ]);
        if (cancelled) {
          niivue.cleanup();
          return;
        }
        niivueRef.current = niivue;
        applyNiiVuePlaneAndSlice(niivue, plane, sliceIndex, maxSliceIndex);
        applyNiiVueZoom(niivue, viewerZoom);
        setStatus("ready");
        setMessage(labelsUrl ? "NiiVue volume viewer ready" : "NiiVue MRI viewer ready");
      } catch (error) {
        niivue.cleanup();
        if (!cancelled) {
          setStatus("error");
          setMessage(error instanceof Error ? error.message : "NiiVue could not load the NIfTI volumes");
        }
      }
    };

    void loadVolumes();

    return () => {
      cancelled = true;
      if (niivueRef.current === niivue) {
        niivueRef.current = null;
      }
      niivue.cleanup();
    };
  }, [caseId, labelsUrl, mriUrl]);

  useEffect(() => {
    const niivue = niivueRef.current;
    if (!niivue || status !== "ready") {
      return;
    }
    applyNiiVuePlaneAndSlice(niivue, plane, sliceIndex, maxSliceIndex);
  }, [maxSliceIndex, plane, sliceIndex, status]);

  useEffect(() => {
    const niivue = niivueRef.current;
    if (!niivue || status !== "ready") {
      return;
    }
    applyNiiVueZoom(niivue, viewerZoom);
  }, [status, viewerZoom]);

  return (
    <div className="niivue-viewer-frame">
      <canvas ref={canvasRef} className="niivue-canvas" aria-label="Interactive NiiVue NIfTI viewer" />
      <NiiVueLabelOverlay
        slice={overlaySlice}
        regions={regions}
        labelScope={labelScope}
        derivedParentMap={derivedParentMap}
        labelsVisible={labelsVisible}
        labelOpacity={labelOpacity}
        onPickLabel={onPickLabel}
      />
      {status !== "ready" && (
        <div className={`niivue-state ${status}`}>
          {status === "loading" ? <Loader2 className="spin" size={18} /> : <XCircle size={18} />}
          <span>{message}</span>
        </div>
      )}
      {status === "ready" && (
        <div className="niivue-help-strip">
          <span>Scroll changes slices</span>
          <span>Click moves crosshair</span>
          <span>Shift-drag pans</span>
        </div>
      )}
    </div>
  );
}

function NiiVueLabelOverlay({
  slice,
  regions,
  labelScope,
  derivedParentMap,
  labelsVisible,
  labelOpacity,
  onPickLabel,
}: {
  slice: ViewerSlice | null;
  regions: RegionRecord[];
  labelScope: LabelScope;
  derivedParentMap: Map<number, number>;
  labelsVisible: boolean;
  labelOpacity: number;
  onPickLabel: (labelId: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const regionColorMap = useMemo(() => {
    const colorMap = new Map<number, string>();
    regions.forEach((region) => {
      colorMap.set(region.region_id, region.color ?? colorForId(region.region_id));
    });
    return colorMap;
  }, [regions]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const labels = slice?.label_overlay_slice;
    if (!canvas || !labels || !labelsVisible) {
      if (canvas) {
        const context = canvas.getContext("2d");
        context?.clearRect(0, 0, canvas.width, canvas.height);
      }
      return;
    }

    const { width, height, label_ids } = labels;
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) {
      return;
    }

    context.clearRect(0, 0, width, height);
    context.imageSmoothingEnabled = false;
    const image = context.createImageData(width, height);
    const alpha = Math.round(clampNumber(labelOpacity, 0, 1) * 255);

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const labelId = label_ids[y]?.[x] ?? 0;
        const displayLabelId = displayLabelForScope(labelId, labelScope, derivedParentMap);
        if (displayLabelId <= 0) {
          continue;
        }
        const color = parseColor(regionColorMap.get(displayLabelId) ?? colorForId(displayLabelId));
        const index = (y * width + x) * 4;
        image.data[index] = color.red;
        image.data[index + 1] = color.green;
        image.data[index + 2] = color.blue;
        image.data[index + 3] = alpha;
      }
    }

    context.putImageData(image, 0, 0);
  }, [derivedParentMap, labelOpacity, labelScope, labelsVisible, regionColorMap, slice]);

  const pickLabel = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const labels = slice?.label_overlay_slice;
    if (!labels || !labelsVisible) {
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    const sourceX = Math.floor(((event.clientX - rect.left) / rect.width) * labels.width);
    const sourceY = Math.floor(((event.clientY - rect.top) / rect.height) * labels.height);
    const labelId = labels.label_ids[sourceY]?.[sourceX] ?? 0;
    const displayLabelId = displayLabelForScope(labelId, labelScope, derivedParentMap);
    if (displayLabelId > 0) {
      onPickLabel(displayLabelId);
    }
  };

  if (!slice?.label_overlay_slice || !labelsVisible) {
    return null;
  }

  return (
    <canvas
      ref={canvasRef}
      className="niivue-label-overlay"
      style={{
        aspectRatio: `${slice.label_overlay_slice.width} / ${slice.label_overlay_slice.height}`,
      }}
      onClick={pickLabel}
      aria-label={`${slice.plane} colored atlas label overlay`}
    />
  );
}

function QCSliceImage({
  slice,
  imageUrl,
  zoom,
  rotation,
  onPickLabel,
}: {
  slice: ViewerSlice;
  imageUrl: string;
  zoom: number;
  rotation: number;
  onPickLabel: (labelId: number) => void;
}) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [naturalSize, setNaturalSize] = useState({ width: 0, height: 0 });
  const [displaySize, setDisplaySize] = useState({ width: 0, height: 0 });
  const renderRegion = useMemo(() => qcRenderRegionForSlice(slice), [slice]);
  const normalizedRotation = normalizeRotation(rotation);
  const orientation = rotateOrientationLabels(
    slice.display_orientation ?? orientationForPlane(slice.plane),
    normalizedRotation,
  );

  useEffect(() => {
    setLoading(true);
    setFailed(false);
    setNaturalSize({ width: 0, height: 0 });
    setDisplaySize({ width: 0, height: 0 });
  }, [imageUrl]);

  useEffect(() => {
    const frame = frameRef.current;
    if (!frame || naturalSize.width <= 0 || naturalSize.height <= 0) {
      return;
    }

    const fitImageToFrame = () => {
      const frameRect = frame.getBoundingClientRect();
      const frameStyle = window.getComputedStyle(frame);
      const horizontalPadding = parseFloat(frameStyle.paddingLeft) + parseFloat(frameStyle.paddingRight);
      const verticalPadding = parseFloat(frameStyle.paddingTop) + parseFloat(frameStyle.paddingBottom);
      const availableWidth = Math.max(1, frameRect.width - horizontalPadding - 16);
      const availableHeight = Math.max(1, frameRect.height - verticalPadding - 16);
      const rotatedBaseWidth = isQuarterTurn(normalizedRotation) ? naturalSize.height : naturalSize.width;
      const rotatedBaseHeight = isQuarterTurn(normalizedRotation) ? naturalSize.width : naturalSize.height;
      const scale = Math.min(availableWidth / rotatedBaseWidth, availableHeight / rotatedBaseHeight) * zoom;
      setDisplaySize({
        width: Math.max(1, Math.floor(naturalSize.width * scale)),
        height: Math.max(1, Math.floor(naturalSize.height * scale)),
      });
    };

    fitImageToFrame();
    const resizeObserver = new ResizeObserver(fitImageToFrame);
    resizeObserver.observe(frame);
    window.addEventListener("resize", fitImageToFrame);

    return () => {
      resizeObserver.disconnect();
      window.removeEventListener("resize", fitImageToFrame);
    };
  }, [naturalSize, normalizedRotation, zoom]);

  const pickLabel = (event: React.MouseEvent<HTMLImageElement>) => {
    const labels = slice.label_overlay_slice?.label_ids;
    if (!labels || failed || loading) {
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return;
    }
    const normalizedX = clampNumber((event.clientX - rect.left) / rect.width, 0, 0.999999);
    const normalizedY = clampNumber((event.clientY - rect.top) / rect.height, 0, 0.999999);
    const unrotatedPoint = rotatedImagePointToUnrotated(normalizedX, normalizedY, normalizedRotation);
    const sourceX = renderRegion.x + clampSlice(Math.floor(unrotatedPoint.x * renderRegion.width), renderRegion.width - 1);
    const sourceY =
      renderRegion.y +
      clampSlice(renderRegion.height - 1 - Math.floor(unrotatedPoint.y * renderRegion.height), renderRegion.height - 1);
    const labelId = labels[sourceY]?.[sourceX] ?? 0;
    if (labelId > 0) {
      onPickLabel(labelId);
    }
  };

  return (
    <div
      ref={frameRef}
      className="oriented-canvas-frame qc-image-frame"
      aria-label={`${slice.plane} MRI QC slice orientation`}
    >
      <span className="orientation-label orientation-top">{orientation.top}</span>
      <span className="orientation-label orientation-bottom">{orientation.bottom}</span>
      <span className="orientation-label orientation-left">{orientation.left}</span>
      <span className="orientation-label orientation-right">{orientation.right}</span>
      {loading && !failed && (
        <div className="qc-image-state">
          <Loader2 className="spin" size={18} />
          <span>Rendering QC slice</span>
        </div>
      )}
      {failed && (
        <div className="qc-image-state error">
          <XCircle size={18} />
          <span>QC slice could not be rendered</span>
        </div>
      )}
      <img
        className="qc-slice-image"
        src={imageUrl}
        alt={`${slice.plane} scientific QC slice ${slice.slice_index}`}
        draggable={false}
        onClick={pickLabel}
        onLoad={(event) => {
          setNaturalSize({
            width: event.currentTarget.naturalWidth,
            height: event.currentTarget.naturalHeight,
          });
          setLoading(false);
        }}
        onError={() => {
          setLoading(false);
          setFailed(true);
        }}
        style={{
          width: displaySize.width ? `${displaySize.width}px` : undefined,
          height: displaySize.height ? `${displaySize.height}px` : undefined,
          opacity: loading || failed ? 0 : 1,
          transform: `rotate(${normalizedRotation}deg)`,
        }}
      />
    </div>
  );
}

function SliceCanvas({
  slice,
  showLabels,
  labelOpacity,
  zoom,
  rotation,
  onPickLabel,
}: {
  slice: ViewerSlice;
  showLabels: boolean;
  labelOpacity: number;
  zoom: number;
  rotation: number;
  onPickLabel: (labelId: number) => void;
}) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const renderRegion = useMemo(() => contentRegionForSlice(slice), [slice]);
  const normalizedRotation = normalizeRotation(rotation);
  const rotatedWidth = isQuarterTurn(normalizedRotation) ? renderRegion.height : renderRegion.width;
  const rotatedHeight = isQuarterTurn(normalizedRotation) ? renderRegion.width : renderRegion.height;
  const [displaySize, setDisplaySize] = useState({
    width: rotatedWidth,
    height: rotatedHeight,
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const sourceCanvas = document.createElement("canvas");
    sourceCanvas.width = renderRegion.width;
    sourceCanvas.height = renderRegion.height;
    const sourceContext = sourceCanvas.getContext("2d");
    if (!sourceContext) {
      return;
    }

    const imageData = sourceContext.createImageData(renderRegion.width, renderRegion.height);
    const labels = slice.label_overlay_slice?.label_ids;
    for (let y = 0; y < renderRegion.height; y += 1) {
      for (let x = 0; x < renderRegion.width; x += 1) {
        const sourceX = renderRegion.x + x;
        const sourceY = renderRegion.y + y;
        const index = (y * renderRegion.width + x) * 4;
        const gray = slice.mri_slice.values[sourceY]?.[sourceX] ?? 0;
        let red = gray;
        let green = gray;
        let blue = gray;
        const labelId = labels?.[sourceY]?.[sourceX] ?? 0;
        if (showLabels && labelId > 0) {
          const color = parseColor(slice.label_overlay_slice?.color_table[String(labelId)] ?? colorForId(labelId));
          red = Math.round(gray * (1 - labelOpacity) + color.red * labelOpacity);
          green = Math.round(gray * (1 - labelOpacity) + color.green * labelOpacity);
          blue = Math.round(gray * (1 - labelOpacity) + color.blue * labelOpacity);
          if (isLabelBoundary(labels, sourceX, sourceY, labelId)) {
            const boundaryOpacity = 0.72;
            red = Math.round(red * (1 - boundaryOpacity) + 255 * boundaryOpacity);
            green = Math.round(green * (1 - boundaryOpacity) + 255 * boundaryOpacity);
            blue = Math.round(blue * (1 - boundaryOpacity) + 255 * boundaryOpacity);
          }
        }
        imageData.data[index] = red;
        imageData.data[index + 1] = green;
        imageData.data[index + 2] = blue;
        imageData.data[index + 3] = 255;
      }
    }
    sourceContext.putImageData(imageData, 0, 0);

    canvas.width = rotatedWidth;
    canvas.height = rotatedHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      return;
    }
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.save();
    if (normalizedRotation === 90) {
      context.translate(canvas.width, 0);
      context.rotate(Math.PI / 2);
    } else if (normalizedRotation === 180) {
      context.translate(canvas.width, canvas.height);
      context.rotate(Math.PI);
    } else if (normalizedRotation === 270) {
      context.translate(0, canvas.height);
      context.rotate(-Math.PI / 2);
    }
    context.drawImage(sourceCanvas, 0, 0);
    context.restore();
  }, [labelOpacity, normalizedRotation, renderRegion, rotatedHeight, rotatedWidth, showLabels, slice]);

  useEffect(() => {
    const frame = frameRef.current;
    if (!frame) {
      return;
    }

    const fitCanvasToFrame = () => {
      const frameRect = frame.getBoundingClientRect();
      const frameStyle = window.getComputedStyle(frame);
      const horizontalPadding = parseFloat(frameStyle.paddingLeft) + parseFloat(frameStyle.paddingRight);
      const verticalPadding = parseFloat(frameStyle.paddingTop) + parseFloat(frameStyle.paddingBottom);
      const availableWidth = Math.max(1, frameRect.width - horizontalPadding);
      const availableHeight = Math.max(1, frameRect.height - verticalPadding);
      const scale = Math.min(
        availableWidth / rotatedWidth,
        availableHeight / rotatedHeight,
      ) * zoom;
      setDisplaySize({
        width: Math.max(1, Math.floor(rotatedWidth * scale)),
        height: Math.max(1, Math.floor(rotatedHeight * scale)),
      });
    };

    fitCanvasToFrame();
    const resizeObserver = new ResizeObserver(fitCanvasToFrame);
    resizeObserver.observe(frame);
    window.addEventListener("resize", fitCanvasToFrame);

    return () => {
      resizeObserver.disconnect();
      window.removeEventListener("resize", fitCanvasToFrame);
    };
  }, [rotatedHeight, rotatedWidth, zoom]);

  const pickLabel = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const labels = slice.label_overlay_slice?.label_ids;
    if (!labels) {
      return;
    }
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const canvasX = Math.floor(((event.clientX - rect.left) / rect.width) * canvas.width);
    const canvasY = Math.floor(((event.clientY - rect.top) / rect.height) * canvas.height);
    const sourcePoint = rotatedCanvasPointToSource(canvasX, canvasY, renderRegion, normalizedRotation);
    const labelId = labels[sourcePoint.y]?.[sourcePoint.x] ?? 0;
    if (labelId > 0) {
      onPickLabel(labelId);
    }
  };

  const orientation = rotateOrientationLabels(
    slice.display_orientation ?? orientationForPlane(slice.plane),
    normalizedRotation,
  );

  return (
    <div
      ref={frameRef}
      className="oriented-canvas-frame"
      aria-label={`${slice.plane} MRI slice orientation`}
    >
      <span className="orientation-label orientation-top">{orientation.top}</span>
      <span className="orientation-label orientation-bottom">{orientation.bottom}</span>
      <span className="orientation-label orientation-left">{orientation.left}</span>
      <span className="orientation-label orientation-right">{orientation.right}</span>
      <canvas
        ref={canvasRef}
        className="slice-canvas"
        style={{ width: `${displaySize.width}px`, height: `${displaySize.height}px` }}
        onClick={pickLabel}
        aria-label={`${slice.plane} MRI slice ${slice.slice_index}`}
      />
    </div>
  );
}

type RenderRegion = {
  x: number;
  y: number;
  width: number;
  height: number;
};

function contentRegionForSlice(slice: ViewerSlice): RenderRegion {
  const width = slice.mri_slice.width;
  const height = slice.mri_slice.height;
  const labels = slice.label_overlay_slice?.label_ids;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const gray = slice.mri_slice.values[y]?.[x] ?? 0;
      const labelId = labels?.[y]?.[x] ?? 0;
      if (gray > 4 || labelId > 0) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return { x: 0, y: 0, width, height };
  }

  const padding = Math.max(6, Math.round(Math.max(maxX - minX + 1, maxY - minY + 1) * 0.08));
  const x = Math.max(0, minX - padding);
  const y = Math.max(0, minY - padding);
  const right = Math.min(width - 1, maxX + padding);
  const bottom = Math.min(height - 1, maxY + padding);
  return {
    x,
    y,
    width: right - x + 1,
    height: bottom - y + 1,
  };
}

function qcSliceUrl(
  caseId: string,
  plane: Plane,
  sliceIndex: number,
  labelsVisible: boolean,
  labelOpacity: number,
  version?: string,
) {
  const params = new URLSearchParams({
    labels: labelsVisible ? "true" : "false",
    label_opacity: labelOpacity.toFixed(2),
  });
  if (version) {
    params.set("version", version);
  }
  return `${API_BASE_URL}/api/v1/cases/${caseId}/viewer/qc-slices/${plane}/${sliceIndex}?${params.toString()}`;
}

function qcRenderRegionForSlice(slice: ViewerSlice): RenderRegion {
  const width = slice.mri_slice.width;
  const height = slice.mri_slice.height;
  const labels = slice.label_overlay_slice?.label_ids;
  if (!labels) {
    return contentRegionForSlice(slice);
  }

  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if ((labels[y]?.[x] ?? 0) > 0) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return contentRegionForSlice(slice);
  }

  const padding = 12;
  const x = Math.max(0, minX - padding);
  const y = Math.max(0, minY - padding);
  const right = Math.min(width - 1, maxX + padding);
  const bottom = Math.min(height - 1, maxY + padding);
  return {
    x,
    y,
    width: right - x + 1,
    height: bottom - y + 1,
  };
}

function isLabelBoundary(labels: number[][] | undefined, x: number, y: number, labelId: number) {
  if (!labels || labelId <= 0) {
    return false;
  }

  return (
    (labels[y - 1]?.[x] ?? 0) !== labelId ||
    (labels[y + 1]?.[x] ?? 0) !== labelId ||
    (labels[y]?.[x - 1] ?? 0) !== labelId ||
    (labels[y]?.[x + 1] ?? 0) !== labelId
  );
}

function rotatedCanvasPointToSource(
  canvasX: number,
  canvasY: number,
  region: RenderRegion,
  rotation: number,
) {
  if (rotation === 90) {
    return {
      x: region.x + clampSlice(canvasY, region.width - 1),
      y: region.y + clampSlice(region.height - 1 - canvasX, region.height - 1),
    };
  }
  if (rotation === 180) {
    return {
      x: region.x + clampSlice(region.width - 1 - canvasX, region.width - 1),
      y: region.y + clampSlice(region.height - 1 - canvasY, region.height - 1),
    };
  }
  if (rotation === 270) {
    return {
      x: region.x + clampSlice(region.width - 1 - canvasY, region.width - 1),
      y: region.y + clampSlice(canvasX, region.height - 1),
    };
  }
  return {
    x: region.x + clampSlice(canvasX, region.width - 1),
    y: region.y + clampSlice(canvasY, region.height - 1),
  };
}

function rotatedImagePointToUnrotated(x: number, y: number, rotation: number) {
  if (rotation === 90) {
    return { x: y, y: 1 - x };
  }
  if (rotation === 180) {
    return { x: 1 - x, y: 1 - y };
  }
  if (rotation === 270) {
    return { x: 1 - y, y: x };
  }
  return { x, y };
}

function rotateOrientationLabels(orientation: DisplayOrientation, rotation: number): DisplayOrientation {
  if (rotation === 90) {
    return {
      top: orientation.left,
      right: orientation.top,
      bottom: orientation.right,
      left: orientation.bottom,
    };
  }
  if (rotation === 180) {
    return {
      top: orientation.bottom,
      right: orientation.left,
      bottom: orientation.top,
      left: orientation.right,
    };
  }
  if (rotation === 270) {
    return {
      top: orientation.right,
      right: orientation.bottom,
      bottom: orientation.left,
      left: orientation.top,
    };
  }
  return orientation;
}

function isQuarterTurn(rotation: number) {
  return rotation === 90 || rotation === 270;
}

function isPipelineCompleteStatus(status: string) {
  return status === "Label Transformation Completed";
}

function isPipelineFailedStatus(status: string) {
  return status.includes("Failed") || status.includes("Withheld");
}

function isPipelineActiveStatus(status: string) {
  if (isPipelineCompleteStatus(status) || isPipelineFailedStatus(status)) {
    return false;
  }
  return [
    "Processing Queued",
    "Preparing Initial Alignment",
    "Gubra Registration Queued",
    "Gubra Registration Running",
    "Gubra Preprocessed",
    "Gubra Registration Completed",
    "Preprocessing",
    "Preprocessed",
    "Registration running",
    "Registering",
    "Registration Completed",
    "Transforming Labels",
  ].includes(status);
}

function activeProcessingStatus(status: string) {
  if (
    status === "Preparing Initial Alignment" ||
    status === "Gubra Registration Queued" ||
    status === "Gubra Registration Running" ||
    status === "Gubra Preprocessed" ||
    status === "Gubra Registration Completed"
  ) {
    return status;
  }
  if (status === "Processing Queued" || status === "Preprocessing") {
    return status;
  }
  if (status === "Registering" || status === "Registration Completed" || status === "Transforming Labels") {
    return status;
  }
  return "Registration running";
}

function processingButtonLabel({
  currentStatus,
  isBusy,
  isComplete,
  isFailed,
  latestJobStatus,
}: {
  currentStatus: string;
  isBusy: boolean;
  isComplete: boolean;
  isFailed: boolean;
  latestJobStatus: string | null;
}) {
  if (isComplete) {
    return "Registration complete";
  }
  if (isFailed) {
    return "Registration failed";
  }
  if (isBusy) {
    return latestJobStatus ?? currentStatus;
  }
  return "Run registration";
}

function confidenceLabel(
  validation: ValidationPayload | null,
  spacing?: number[],
  positiveControl?: PositiveControlValidation | null,
): "high" | "medium" | "low" | "unknown" {
  if (!validation) {
    return "unknown";
  }
  if (!validation.valid) {
    return "low";
  }
  if (positiveControl) {
    return positiveControlConfidence(positiveControl);
  }
  const warningsText = validation.warnings.join(" ").toLowerCase();
  if (warningsText.includes("low-confidence") || warningsText.includes("thick") || warningsText.includes("limited slices")) {
    return "low";
  }
  if (spacing?.length) {
    const largest = Math.max(...spacing.slice(0, 3));
    const smallest = Math.min(...spacing.slice(0, 3));
    if (largest >= 0.25 && largest / smallest >= 3) {
      return "low";
    }
  }
  return validation.warnings.length ? "medium" : "high";
}

function positiveControlConfidence(validation: PositiveControlValidation): "high" | "medium" | "low" {
  const weightedDice = validation.weighted_mean_region_dice;
  const meanDice = validation.mean_region_dice;
  const weakestDice = validation.weakest_regions
    .map((region) => region.dice)
    .filter((value): value is number => value !== null && value !== undefined && Number.isFinite(value))
    .reduce<number | null>((lowest, value) => (lowest === null ? value : Math.min(lowest, value)), null);

  if (
    weightedDice === null ||
    weightedDice === undefined ||
    weightedDice < 0.8 ||
    (meanDice !== null && meanDice !== undefined && meanDice < 0.7) ||
    (weakestDice !== null && weakestDice < 0.35)
  ) {
    return "low";
  }
  if (weightedDice >= 0.88 && (meanDice === null || meanDice >= 0.78) && (weakestDice === null || weakestDice >= 0.55)) {
    return "high";
  }
  return "medium";
}

function hasVoxelThicknessWarning(warnings: string[], spacing?: number[]) {
  const warningText = warnings.join(" ").toLowerCase();
  if (warningText.includes("thick") || warningText.includes("limited slices") || warningText.includes("anisotropic")) {
    return true;
  }
  if (!spacing?.length) {
    return false;
  }
  const cleanSpacing = spacing.slice(0, 3).filter((value) => Number.isFinite(value) && value > 0);
  if (cleanSpacing.length < 3) {
    return false;
  }
  const largest = Math.max(...cleanSpacing);
  const smallest = Math.min(...cleanSpacing);
  return largest >= 0.25 || largest / smallest >= 3;
}

function confidenceLabelText(confidence: "high" | "medium" | "low" | "unknown") {
  if (confidence === "unknown") {
    return "Not assessed";
  }
  return `${confidence[0].toUpperCase()}${confidence.slice(1)} confidence`;
}

function defaultSliceIndex(plane: Plane, dimensions: number[]) {
  return Math.floor(planeMaxIndex(plane, dimensions) / 2);
}

function planeMaxIndex(plane: Plane, dimensions: number[]) {
  const axis = plane === "sagittal" ? 0 : plane === "coronal" ? 1 : 2;
  return Math.max(0, (dimensions[axis] ?? 1) - 1);
}

function clampSlice(index: number, maxIndex: number) {
  return Math.max(0, Math.min(index, maxIndex));
}

function clampNumber(value: number, minValue: number, maxValue: number) {
  return Math.max(minValue, Math.min(value, maxValue));
}

function normalizeRotation(value: number) {
  return ((value % 360) + 360) % 360;
}

function keyboardRangeValue(
  event: KeyboardEvent<HTMLInputElement>,
  currentValue: number,
  minValue: number,
  maxValue: number,
  pageStep: number,
) {
  if (event.key === "Home") {
    return minValue;
  }
  if (event.key === "End") {
    return maxValue;
  }
  if (event.key === "ArrowRight" || event.key === "ArrowUp") {
    return clampSlice(currentValue + 1, maxValue);
  }
  if (event.key === "ArrowLeft" || event.key === "ArrowDown") {
    return clampSlice(currentValue - 1, maxValue);
  }
  if (event.key === "PageUp") {
    return clampSlice(currentValue + pageStep, maxValue);
  }
  if (event.key === "PageDown") {
    return clampSlice(currentValue - pageStep, maxValue);
  }
  return null;
}

function sliceOptions(maxIndex: number, currentIndex: number) {
  const visibleCount = 7;
  if (maxIndex + 1 <= visibleCount) {
    return Array.from({ length: maxIndex + 1 }, (_, index) => index);
  }

  const halfWindow = Math.floor(visibleCount / 2);
  const start = Math.max(0, Math.min(currentIndex - halfWindow, maxIndex - visibleCount + 1));
  return Array.from({ length: visibleCount }, (_, index) => start + index);
}

function planeLabel(plane: Plane) {
  return plane === "axial" ? "Z" : plane === "coronal" ? "Y" : "X";
}

function downloadArtifactUrl(caseId: string, artifactName: "registered_mri" | "transformed_labels" | "preprocessed_mri", version?: string) {
  const params = new URLSearchParams();
  if (version) {
    params.set("version", version);
  }
  const suffix = params.toString() ? `?${params.toString()}` : "";
  return `${API_BASE_URL}/api/v1/cases/${caseId}/downloads/${artifactName}${suffix}`;
}

function orientationPreviewUrl(caseId: string, plane: Plane, signature: string) {
  return `${API_BASE_URL}/api/v1/cases/${caseId}/orientation/previews/${plane}?signature=${encodeURIComponent(signature)}`;
}

function initialAlignmentPreviewUrl(
  caseId: string,
  candidateName: string,
  plane: Plane,
  signature: string,
) {
  return `${API_BASE_URL}/api/v1/cases/${caseId}/initial-alignment/candidates/${encodeURIComponent(candidateName)}/previews/${plane}?signature=${encodeURIComponent(signature)}`;
}

function alignmentCandidateLabel(candidateName: string) {
  const labels: Record<string, string> = {
    masked_center_rigid: "Centered rigid",
    masked_cog_rigid: "Mask-center rigid",
    masked_center_affine: "Centered affine",
    masked_cog_affine: "Mask-center affine",
    masked_cog_seeded_affine: "Rigid-seeded affine",
  };
  return labels[candidateName] ?? candidateName.replaceAll("_", " ");
}

function niivueSliceTypeForPlane(plane: Plane) {
  if (plane === "coronal") {
    return SLICE_TYPE.CORONAL;
  }
  if (plane === "sagittal") {
    return SLICE_TYPE.SAGITTAL;
  }
  return SLICE_TYPE.AXIAL;
}

function applyNiiVuePlaneAndSlice(niivue: Niivue, plane: Plane, sliceIndex: number, maxSliceIndex: number) {
  niivue.setSliceType(niivueSliceTypeForPlane(plane));
  const axis = plane === "sagittal" ? 0 : plane === "coronal" ? 1 : 2;
  const nextPosition = Array.from(niivue.scene.crosshairPos ?? [0.5, 0.5, 0.5]) as number[];
  nextPosition[axis] = maxSliceIndex > 0 ? clampNumber(sliceIndex / maxSliceIndex, 0, 1) : 0.5;
  niivue.scene.crosshairPos = new Float32Array(nextPosition) as typeof niivue.scene.crosshairPos;
  niivue.drawScene();
}

function applyNiiVueZoom(niivue: Niivue, viewerZoom: number) {
  niivue.setPan2Dxyzmm([0, 0, 0, clampNumber(viewerZoom, 0.65, 2.5)]);
  niivue.drawScene();
}

function labelIdFromNiiVueLocation(location: unknown) {
  if (!location || typeof location !== "object") {
    return 0;
  }
  const values = (location as { values?: unknown }).values;
  if (!Array.isArray(values) || !values.length) {
    return 0;
  }
  const candidate = values[values.length - 1];
  if (typeof candidate === "number") {
    return Math.round(candidate);
  }
  if (candidate && typeof candidate === "object") {
    for (const key of ["value", "intensity", "label", "label_id"]) {
      const value = (candidate as Record<string, unknown>)[key];
      if (typeof value === "number") {
        return Math.round(value);
      }
    }
  }
  return 0;
}

function colorForId(id: number) {
  const palette = [
    "#7dd3fc",
    "#a7f3d0",
    "#fcd34d",
    "#fca5a5",
    "#c4b5fd",
    "#fdba74",
    "#86efac",
    "#f0abfc",
  ];
  return palette[Math.abs(id) % palette.length];
}

function parseColor(color: string) {
  const clean = color.startsWith("#") ? color.slice(1) : color;
  const safe = clean.length === 6 ? clean : "7dd3fc";
  return {
    red: Number.parseInt(safe.slice(0, 2), 16),
    green: Number.parseInt(safe.slice(2, 4), 16),
    blue: Number.parseInt(safe.slice(4, 6), 16),
  };
}

export default App;
