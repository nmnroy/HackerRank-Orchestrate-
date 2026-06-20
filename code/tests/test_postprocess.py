import pytest
import os
import csv
from pathlib import Path

from code.models import ClaimRow, ClaimDecision
from code.pipeline.postprocess import build_output_row, write_output_csv
from code.constants import OUTPUT_COLUMNS

@pytest.fixture
def happy_claim_row():
    return ClaimRow(
        user_id="U123",
        image_paths=["images/test/case_001/img_1.jpg", "images/test/case_001/img_2.jpg"],
        user_claim="My screen is cracked.",
        claim_object="laptop"
    )

@pytest.fixture
def happy_decision():
    return ClaimDecision(
        evidence_standard_met=True,
        evidence_standard_met_reason="Good",
        risk_flags=[],
        issue_type="crack",
        object_part="screen",
        claim_status="supported",
        claim_status_justification="Looks right",
        supporting_image_ids=["img_1"],
        valid_image=True,
        severity="high",
        confidence=0.9
    )

def test_build_output_row_happy_path_no_issues(happy_claim_row, happy_decision):
    out_row, issues = build_output_row(happy_claim_row, happy_decision)
    assert len(issues) == 0
    assert out_row.user_id == "U123"
    assert out_row.claim_status == "supported"
    assert out_row.image_paths == "images/test/case_001/img_1.jpg;images/test/case_001/img_2.jpg"

def test_build_output_row_invalid_enum_values_all_fall_back_safely(happy_claim_row, happy_decision):
    happy_decision.claim_status = "maybe"
    happy_decision.issue_type = "explosion"
    happy_decision.severity = "catastrophic"
    
    out_row, issues = build_output_row(happy_claim_row, happy_decision)
    
    assert len(issues) == 3
    assert out_row.claim_status == "not_enough_information"
    assert out_row.issue_type == "unknown"
    assert out_row.severity == "unknown"

def test_build_output_row_hallucinated_image_id_filtered(happy_claim_row, happy_decision):
    happy_decision.supporting_image_ids = ["img_1", "img_99"]
    out_row, issues = build_output_row(happy_claim_row, happy_decision)
    
    assert len(issues) == 1
    assert out_row.supporting_image_ids == "img_1"

def test_build_output_row_preserves_image_paths_format(happy_decision):
    cr = ClaimRow(
        user_id="U1",
        image_paths=["images/test/case_001/img_1.jpg"],
        user_claim="Broken",
        claim_object="car"
    )
    out_row, issues = build_output_row(cr, happy_decision)
    assert out_row.image_paths == "images/test/case_001/img_1.jpg"

def test_write_output_csv_creates_parent_dir_if_missing(tmp_path, happy_claim_row, happy_decision):
    out_row, _ = build_output_row(happy_claim_row, happy_decision)
    out_path = tmp_path / "deep" / "nested" / "dir" / "out.csv"
    
    write_output_csv([out_row], out_path)
    
    assert out_path.exists()

def test_write_output_csv_column_order_matches_schema(tmp_path, happy_claim_row, happy_decision):
    out_row, _ = build_output_row(happy_claim_row, happy_decision)
    out_path = tmp_path / "out.csv"
    
    write_output_csv([out_row, out_row], out_path)
    
    with open(out_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == OUTPUT_COLUMNS

def test_write_output_csv_booleans_are_lowercase_strings(tmp_path, happy_claim_row, happy_decision):
    happy_decision.evidence_standard_met = True
    happy_decision.valid_image = False
    
    out_row, _ = build_output_row(happy_claim_row, happy_decision)
    out_path = tmp_path / "out2.csv"
    
    write_output_csv([out_row], out_path)
    
    with open(out_path, "r", encoding="utf-8") as f:
        content = f.read()
        assert "true" in content
        assert "false" in content
        assert "True" not in content
        assert "False" not in content

def test_build_output_row_deliberately_maximally_broken(happy_claim_row):
    bad_decision = ClaimDecision.model_construct(
        evidence_standard_met=True,
        evidence_standard_met_reason="why not",
        risk_flags=["fake_flag", "another_bad"],
        issue_type="unknown_issue",
        object_part="fake_part",
        claim_status="who_knows",
        claim_status_justification="idk",
        supporting_image_ids=["img_fake", "img_also_fake"],
        valid_image=True,
        severity="super_high",
        confidence=0.5
    )
    
    out_row, issues = build_output_row(happy_claim_row, bad_decision)
    
    assert len(issues) == 8
    assert out_row.claim_status == "not_enough_information"
    assert out_row.issue_type == "unknown"
    assert out_row.object_part == "unknown"
    assert out_row.severity == "unknown"
    assert out_row.risk_flags == "none"
    assert out_row.supporting_image_ids == "none"
