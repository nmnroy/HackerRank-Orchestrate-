import pytest
from pathlib import Path
from code.data_loader import (
    load_user_history,
    load_evidence_requirements,
    load_claims,
    load_sample_claims,
    match_requirements_for_object
)
from code.models import EvidenceRequirementMatch

# Paths to the real dataset
DATASET_DIR = Path("dataset")
FIXTURES_DIR = Path("code/tests/fixtures")

def test_load_user_history_real_data():
    history = load_user_history(DATASET_DIR / "user_history.csv")
    assert len(history) == 47
    
    # Check "none" -> []
    # user_001 in user_history.csv has "none"
    if "user_001" in history:
        assert history["user_001"].history_flags == []

def test_load_evidence_requirements_real_data():
    reqs = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")
    assert len(reqs) == 11

def test_load_claims_real_data():
    # Load without base_dir so it doesn't try to validate real images existence
    # if they are not yet present
    claims, report = load_claims(DATASET_DIR / "claims.csv")
    assert report.total_rows == 44
    assert report.successful_rows == 44
    assert len(report.errors) == 0

def test_load_sample_claims_real_data():
    claims, report = load_sample_claims(DATASET_DIR / "sample_claims.csv")
    assert report.total_rows == 20
    assert report.successful_rows == 20
    assert len(report.errors) == 0

def test_bad_rows_skipped_and_logged():
    # Use the fixture
    fixture_csv = FIXTURES_DIR / "bad_claims.csv"
    claims, report = load_claims(fixture_csv, base_dir=FIXTURES_DIR)
    
    # bad_claims has 4 rows:
    # 1. missing image (empty image_paths) -> ValueError
    # 2. invalid claim_object (empty claim_object) -> ValueError
    # 3. valid row -> success
    # 4. image file does not exist -> ValueError
    
    assert report.total_rows == 4
    assert report.successful_rows == 1
    assert len(report.errors) == 3
    
    assert report.errors[0].row_index == 1
    assert "empty" in report.errors[0].error_message.lower() or "whitespace" in report.errors[0].error_message.lower()
    
    assert report.errors[1].row_index == 2
    assert "empty" in report.errors[1].error_message.lower()

    assert report.errors[2].row_index == 4
    assert "not found" in report.errors[2].error_message.lower()

def test_match_requirements_for_object():
    reqs = [
        EvidenceRequirementMatch(requirement_id="1", claim_object="all", applies_to="x", minimum_image_evidence="x"),
        EvidenceRequirementMatch(requirement_id="2", claim_object="car", applies_to="x", minimum_image_evidence="x"),
        EvidenceRequirementMatch(requirement_id="3", claim_object="house", applies_to="x", minimum_image_evidence="x")
    ]
    matched = match_requirements_for_object("car", reqs)
    assert len(matched) == 2
    assert matched[0].requirement_id == "1"
    assert matched[1].requirement_id == "2"
