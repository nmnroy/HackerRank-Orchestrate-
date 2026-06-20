from pathlib import Path
import pandas as pd
# pyrefly: ignore [missing-import]
from loguru import logger

from code.models import ClaimRow, ClaimDecision, OutputRow, ValidationIssue, extract_image_id, join_flags
from code.pipeline.validators import (
    validate_claim_status,
    validate_issue_type,
    validate_severity,
    validate_object_part,
    validate_risk_flags,
    validate_image_ids_exist
)
from code.constants import OUTPUT_COLUMNS

def build_output_row(
    claim_row: ClaimRow, decision: ClaimDecision
) -> tuple[OutputRow, list[ValidationIssue]]:
    if claim_row is None:
        raise ValueError("claim_row cannot be None")
    
    issues = []

    # 1. claim_status, issue_type, severity
    claim_status, issue_cs = validate_claim_status(decision.claim_status)
    if issue_cs: issues.append(issue_cs)

    issue_type, issue_it = validate_issue_type(decision.issue_type)
    if issue_it: issues.append(issue_it)

    severity, issue_sev = validate_severity(decision.severity)
    if issue_sev: issues.append(issue_sev)

    # 2. object_part
    object_part, issue_op = validate_object_part(decision.object_part, claim_row.claim_object)
    if issue_op: issues.append(issue_op)

    # 3. risk_flags
    risk_flags_val, issues_rf = validate_risk_flags(decision.risk_flags)
    issues.extend(issues_rf)

    # 4. supporting_image_ids
    available_image_ids = []
    for path in claim_row.image_paths:
        try:
            available_image_ids.append(extract_image_id(path))
        except ValueError:
            pass

    supporting_ids_val, issues_img = validate_image_ids_exist(
        decision.supporting_image_ids, available_image_ids
    )
    issues.extend(issues_img)

    for issue in issues:
        logger.warning(
            f"User {claim_row.user_id} - Validation Issue: {issue.field_name}='{issue.invalid_value}' -> fallback: {issue.fallback_used}"
        )

    logger.info(f"Row for user {claim_row.user_id}: {len(issues)} validation issues")

    output_row = OutputRow(
        user_id=claim_row.user_id,
        image_paths=";".join(claim_row.image_paths),
        user_claim=claim_row.user_claim,
        claim_object=claim_row.claim_object,
        evidence_standard_met=decision.evidence_standard_met,
        evidence_standard_met_reason=decision.evidence_standard_met_reason,
        risk_flags=join_flags(risk_flags_val),
        issue_type=issue_type,
        object_part=object_part,
        claim_status=claim_status,
        claim_status_justification=decision.claim_status_justification,
        supporting_image_ids=join_flags(supporting_ids_val),
        valid_image=decision.valid_image,
        severity=severity
    )

    return output_row, issues

def write_output_csv(rows: list[OutputRow], output_path: str | Path = "output.csv") -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    csv_rows = [row.to_csv_row() for row in rows]
    df = pd.DataFrame(csv_rows, columns=OUTPUT_COLUMNS)
    
    df.to_csv(path, index=False, encoding="utf-8")
    
    logger.info(f"Wrote {len(rows)} rows to {path}")
