from pydantic import BaseModel, Field, field_validator, model_validator
from .constants import IssueType, Severity, ClaimStatus, ClaimObject, OBJECT_PART_MAP
# pyrefly: ignore [missing-import]
from loguru import logger
from pathlib import Path


def join_flags(flags: list[str]) -> str:
    if not flags:
        return "none"
    return ";".join(flags)


def parse_image_paths(raw: str) -> list[str]:
    """Split semicolon-joined image_paths string into a clean list. Strips whitespace
    around each path. Raises ValueError if raw is empty or whitespace-only."""
    if not raw or not raw.strip():
        raise ValueError("raw image_paths string is empty or whitespace-only")
    paths = [p.strip() for p in raw.split(";") if p.strip()]
    if not paths:
        raise ValueError("raw image_paths string contains no valid paths")
    return paths


def extract_image_id(path: str) -> str:
    """Given 'images/test/case_005/img_2.jpg', return 'img_2' (filename without
    extension). Raises ValueError on a path with no filename component."""
    if path.endswith("/") or path.endswith("\\"):
        raise ValueError(f"Path '{path}' has no filename component")
    filename = Path(path).stem
    if not filename:
        raise ValueError(f"Path '{path}' has no filename component")
    return filename


class RowLoadError(BaseModel):
    row_index: int
    user_id: str | None
    error_message: str


class LoadReport(BaseModel):
    """Returned alongside loaded rows so callers can see what failed without the
    whole load aborting."""
    total_rows: int
    successful_rows: int
    errors: list[RowLoadError] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    field_name: str
    invalid_value: str
    fallback_used: str


class VisionReport(BaseModel):
    """Output from the vision model stage processing a single image."""

    image_id: str
    image_path: str
    objects_detected: list[str] = Field(default_factory=list)
    issue_observations: list[str] = Field(default_factory=list)
    quality_issues: list[str] = Field(default_factory=list)
    text_found_in_image: str | None = None
    annotation_present: bool = False
    looks_like_stock_photo: bool = False
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    raw_model_output: str | None = None  # store raw response for debugging/audit


class HistoryContext(BaseModel):
    """Parsed user history data loaded from user_history.csv."""

    user_id: str
    past_claim_count: int
    accept_claim: int
    manual_review_claim: int
    rejected_claim: int
    last_90_days_claim_count: int
    history_flags: list[str] = Field(default_factory=list)
    history_summary: str


class EvidenceRequirementMatch(BaseModel):
    """A single matched evidence requirement from evidence_requirements.csv."""

    requirement_id: str
    claim_object: str
    applies_to: str
    minimum_image_evidence: str


class StructuredContext(BaseModel):
    """Aggregated context containing user history and matched evidence requirements for a claim."""

    user_id: str
    claim_object: str
    history: HistoryContext
    matched_requirements: list[EvidenceRequirementMatch] = Field(default_factory=list)


class ClaimDecision(BaseModel):
    """The final decision output from the reasoning pipeline before formatting."""

    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: list[str] = Field(default_factory=list)
    issue_type: str
    object_part: str
    claim_status: str
    claim_status_justification: str
    supporting_image_ids: list[str] = Field(default_factory=list)
    valid_image: bool
    severity: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    needs_escalation: bool = False
    escalation_reason: str | None = None

    @field_validator("issue_type")
    @classmethod
    def validate_issue_type(cls, v: str) -> str:
        if v not in [e.value for e in IssueType]:
            raise ValueError(f"Invalid issue_type: {v}")
        return v

    @field_validator("severity")
    @classmethod
    def validate_severity(cls, v: str) -> str:
        if v not in [e.value for e in Severity]:
            raise ValueError(f"Invalid severity: {v}")
        return v

    @field_validator("claim_status")
    @classmethod
    def validate_claim_status(cls, v: str) -> str:
        if v not in [e.value for e in ClaimStatus]:
            raise ValueError(f"Invalid claim_status: {v}")
        return v


class ClaimRow(BaseModel):
    """Input row from claims.csv."""

    user_id: str
    image_paths: list[str]
    user_claim: str
    claim_object: str


class OutputRow(BaseModel):
    """Exact schema matching the 14 required output.csv columns, in order.
    This is the ONLY model that should ever be serialized to output.csv."""

    user_id: str
    image_paths: str  # semicolon-joined, matches input format
    user_claim: str
    claim_object: str
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: str  # semicolon-joined, canonical order, "none" if empty
    issue_type: str
    object_part: str
    claim_status: str
    claim_status_justification: str
    supporting_image_ids: str  # semicolon-joined, "none" if empty
    valid_image: bool
    severity: str

    def to_csv_row(self) -> dict:
        """Return dict with boolean fields lowercased to 'true'/'false' strings,
        matching the exact string format expected in output.csv (verify against
        the schema reference: booleans are lowercase, unquoted true/false)."""
        d = self.model_dump()
        for key, value in d.items():
            if isinstance(value, bool):
                d[key] = "true" if value else "false"
        return d

    @model_validator(mode="after")
    def validate_object_part(self) -> "OutputRow":
        try:
            claim_obj = ClaimObject(self.claim_object)
            allowed_parts = OBJECT_PART_MAP.get(claim_obj, [])
        except ValueError:
            allowed_parts = []
            
        if self.object_part not in allowed_parts:
            logger.warning(f"Coercing invalid object_part '{self.object_part}' to 'unknown'")
            self.object_part = "unknown"
            
        if not self.evidence_standard_met_reason or not self.evidence_standard_met_reason.strip():
            logger.warning(f"Empty evidence_standard_met_reason found for {self.user_id}, using default.")
            self.evidence_standard_met_reason = "Evidence visually evaluated."
            
        if not self.claim_status_justification or not self.claim_status_justification.strip():
            logger.warning(f"Empty claim_status_justification found for {self.user_id}, using default.")
            self.claim_status_justification = "Claim status decided based on visual evidence."
            
        return self


class ReasoningInput(BaseModel):
    claim_object: str
    user_claim: str
    vision_reports: list[VisionReport]
    structured_context: StructuredContext
    draft_decision: ClaimDecision | None = None


class EscalationTrigger(BaseModel):
    reason: str
    triggered: bool


class EscalationDecision(BaseModel):
    should_escalate: bool
    triggers: list[EscalationTrigger] = Field(default_factory=list)

    def summary(self) -> str:
        """Return a comma-joined string of reasons where triggered=True, or
        'no escalation triggers fired' if should_escalate is False. Used for
        escalation_reason on the final ClaimDecision."""
        fired = [t.reason for t in self.triggers if t.triggered]
        if not fired:
            return "no escalation triggers fired"
        return ", ".join(fired)


class RunConfig(BaseModel):
    concurrency: int = 5
    cache_dir: str = ".cache"
    dry_run: bool = False
    images_base_dir: str = "dataset"


class RunSummary(BaseModel):
    """Returned by the orchestrator after a full run, consumed by Chunk 8's
    evaluation harness for the operational analysis report."""
    total_rows: int
    successful_rows: int
    failed_rows: int
    vision_calls_made: int
    vision_calls_cached: int
    reasoning_calls_fast: int
    reasoning_calls_escalated: int
    total_images_processed: int
    load_errors: list[str] = Field(default_factory=list)


class FieldAccuracy(BaseModel):
    field_name: str
    total: int
    correct: int
    accuracy: float


class EvaluationReport(BaseModel):
    total_cases: int
    field_accuracies: list[FieldAccuracy]
    claim_status_confusion: dict[str, dict[str, int]]
    hard_subset_accuracy: float | None
    hard_subset_case_count: int
    run_summary: RunSummary

