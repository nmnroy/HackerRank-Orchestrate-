import pytest
from pydantic import ValidationError
from code.models import ClaimDecision, OutputRow, join_flags
from code.constants import OUTPUT_COLUMNS

def test_claim_decision_validation():
    # Valid instance
    decision = ClaimDecision(
        evidence_standard_met=True,
        evidence_standard_met_reason="looks good",
        issue_type="dent",
        object_part="front_bumper",
        claim_status="supported",
        claim_status_justification="clear dent",
        valid_image=True,
        severity="low"
    )
    
    # Invalid issue_type
    with pytest.raises(ValidationError):
        ClaimDecision.model_validate({**decision.model_dump(), "issue_type": "invalid_issue"})
        
    # Invalid severity
    with pytest.raises(ValidationError):
        ClaimDecision.model_validate({**decision.model_dump(), "severity": "super_high"})
        
    # Invalid claim_status
    with pytest.raises(ValidationError):
        ClaimDecision.model_validate({**decision.model_dump(), "claim_status": "maybe"})

def test_join_flags():
    assert join_flags([]) == "none"
    assert join_flags(["flag1", "flag2"]) == "flag1;flag2"

def test_output_row_serialization():
    row = OutputRow(
        user_id="u1",
        image_paths="img1.jpg",
        user_claim="car dented",
        claim_object="car",
        evidence_standard_met=True,
        evidence_standard_met_reason="clear",
        risk_flags="none",
        issue_type="dent",
        object_part="door",
        claim_status="supported",
        claim_status_justification="yes",
        supporting_image_ids="img1",
        valid_image=False,
        severity="low"
    )
    
    csv_row = row.to_csv_row()
    assert csv_row["evidence_standard_met"] == "true"
    assert csv_row["valid_image"] == "false"
    # other fields should remain untouched strings
    assert csv_row["user_id"] == "u1"

def test_output_columns_order():
    # Test OUTPUT_COLUMNS order matches OutputRow field order exactly
    model_fields = list(OutputRow.model_fields.keys())
    assert model_fields == OUTPUT_COLUMNS

def test_output_row_object_part_coercion():
    from code.models import OutputRow
    row = OutputRow(
        user_id="U1",
        image_paths="img1",
        user_claim="claim",
        claim_object="car",
        evidence_standard_met=True,
        evidence_standard_met_reason="reason",
        risk_flags="none",
        issue_type="unknown",
        object_part="bumper",  # invalid for car!
        claim_status="not_enough_information",
        claim_status_justification="justification",
        supporting_image_ids="none",
        valid_image=True,
        severity="unknown"
    )
    assert row.object_part == "unknown"

    row_valid = OutputRow(
        user_id="U1",
        image_paths="img1",
        user_claim="claim",
        claim_object="car",
        evidence_standard_met=True,
        evidence_standard_met_reason="reason",
        risk_flags="none",
        issue_type="unknown",
        object_part="front_bumper",  # valid for car!
        claim_status="not_enough_information",
        claim_status_justification="justification",
        supporting_image_ids="none",
        valid_image=True,
        severity="unknown"
    )
    assert row_valid.object_part == "front_bumper"
