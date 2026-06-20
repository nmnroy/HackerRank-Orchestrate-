from code.models import ValidationIssue
from code.constants import ClaimStatus, IssueType, Severity, OBJECT_PART_MAP, RiskFlag

def validate_claim_status(value: str) -> tuple[str, ValidationIssue | None]:
    valid_values = [e.value for e in ClaimStatus]
    if value in valid_values:
        return value, None
    return "not_enough_information", ValidationIssue(
        field_name="claim_status", invalid_value=value, fallback_used="not_enough_information"
    )

def validate_issue_type(value: str) -> tuple[str, ValidationIssue | None]:
    valid_values = [e.value for e in IssueType]
    if value in valid_values:
        return value, None
    return "unknown", ValidationIssue(
        field_name="issue_type", invalid_value=value, fallback_used="unknown"
    )

def validate_severity(value: str) -> tuple[str, ValidationIssue | None]:
    valid_values = [e.value for e in Severity]
    if value in valid_values:
        return value, None
    return "unknown", ValidationIssue(
        field_name="severity", invalid_value=value, fallback_used="unknown"
    )

def validate_object_part(value: str, claim_object: str) -> tuple[str, ValidationIssue | None]:
    valid_parts = OBJECT_PART_MAP.get(claim_object, [])
    if value in valid_parts:
        return value, None
    return "unknown", ValidationIssue(
        field_name="object_part", invalid_value=value, fallback_used="unknown"
    )

def validate_risk_flags(values: list[str]) -> tuple[list[str], list[ValidationIssue]]:
    valid_flags = [e.value for e in RiskFlag]
    validated = []
    issues = []
    for val in values:
        if val in valid_flags:
            validated.append(val)
        else:
            issues.append(ValidationIssue(
                field_name="risk_flags", invalid_value=val, fallback_used="dropped"
            ))
    if not validated:
        validated = ["none"]
    return validated, issues

def validate_image_ids_exist(
    ids: list[str], available_image_ids: list[str]
) -> tuple[list[str], list[ValidationIssue]]:
    validated = []
    issues = []
    for img_id in ids:
        if img_id in available_image_ids:
            validated.append(img_id)
        else:
            issues.append(ValidationIssue(
                field_name="supporting_image_ids", invalid_value=img_id, fallback_used="dropped"
            ))
    if not validated:
        validated = ["none"]
    return validated, issues
