import pytest
from code.pipeline.validators import (
    validate_claim_status,
    validate_object_part,
    validate_risk_flags,
    validate_image_ids_exist
)

def test_validate_claim_status_valid_passthrough():
    val, issue = validate_claim_status("supported")
    assert val == "supported"
    assert issue is None

def test_validate_claim_status_invalid_falls_back_with_issue():
    val, issue = validate_claim_status("maybe")
    assert val == "not_enough_information"
    assert issue is not None
    assert issue.field_name == "claim_status"
    assert issue.invalid_value == "maybe"
    assert issue.fallback_used == "not_enough_information"

def test_validate_object_part_car_specific():
    val, issue = validate_object_part("windshield", "car")
    assert val == "windshield"
    assert issue is None

def test_validate_object_part_wrong_object_type_falls_back():
    val, issue = validate_object_part("windshield", "laptop")
    assert val == "unknown"
    assert issue is not None
    assert issue.field_name == "object_part"
    assert issue.invalid_value == "windshield"

def test_validate_risk_flags_drops_invalid_keeps_valid():
    val, issues = validate_risk_flags(["blurry_image", "bogus_flag"])
    assert val == ["blurry_image"]
    assert len(issues) == 1
    assert issues[0].invalid_value == "bogus_flag"

def test_validate_risk_flags_all_invalid_returns_none_list():
    val, issues = validate_risk_flags(["bogus"])
    assert val == ["none"]
    assert len(issues) == 1

def test_validate_image_ids_exist_drops_hallucinated_id():
    claimed = ["img_1", "img_99"]
    available = ["img_1", "img_2"]
    val, issues = validate_image_ids_exist(claimed, available)
    assert val == ["img_1"]
    assert len(issues) == 1
    assert issues[0].invalid_value == "img_99"

def test_validate_image_ids_exist_empty_after_filtering_returns_none_list():
    val, issues = validate_image_ids_exist(["img_99"], ["img_1"])
    assert val == ["none"]
    assert len(issues) == 1
