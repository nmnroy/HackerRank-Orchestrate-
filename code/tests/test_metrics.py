import pytest
from evaluation.metrics import (
    compare_risk_flags,
    compare_supporting_image_ids,
    compute_field_accuracy,
    compute_confusion_matrix,
    identify_hard_subset
)

def test_compare_risk_flags_set_equality_ignores_order():
    assert compare_risk_flags("blurry_image;wrong_angle", "wrong_angle;blurry_image") is True
    assert compare_risk_flags("blurry_image", "wrong_angle") is False

def test_compare_risk_flags_none_treated_as_empty_set():
    assert compare_risk_flags("none", "none") is True
    assert compare_risk_flags("none", "blurry_image") is False
    assert compare_risk_flags("blurry_image", "none") is False

def test_compute_field_accuracy_simple_case():
    predicted = ["a", "b", "c"]
    actual = ["a", "x", "c"]
    result = compute_field_accuracy("test_field", predicted, actual)
    assert result.field_name == "test_field"
    assert result.total == 3
    assert result.correct == 2
    assert abs(result.accuracy - 0.6666) < 0.001

def test_compute_field_accuracy_length_mismatch_raises():
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_field_accuracy("test_field", ["a", "b"], ["a"])

def test_compute_confusion_matrix_structure():
    predicted = ["supported", "contradicted", "not_enough_information", "supported"]
    actual = ["supported", "supported", "not_enough_information", "contradicted"]
    
    matrix = compute_confusion_matrix(predicted, actual)
    
    # Check structure
    for s in ["supported", "contradicted", "not_enough_information"]:
        assert s in matrix
        for p in ["supported", "contradicted", "not_enough_information"]:
            assert p in matrix[s]
            
    # Check counts
    assert matrix["supported"]["supported"] == 1
    assert matrix["supported"]["contradicted"] == 1
    assert matrix["supported"]["not_enough_information"] == 0
    
    assert matrix["contradicted"]["supported"] == 1
    assert matrix["contradicted"]["contradicted"] == 0
    assert matrix["contradicted"]["not_enough_information"] == 0
    
    assert matrix["not_enough_information"]["supported"] == 0
    assert matrix["not_enough_information"]["contradicted"] == 0
    assert matrix["not_enough_information"]["not_enough_information"] == 1

def test_identify_hard_subset_filters_correctly():
    rows = [
        {"user_id": "u1", "risk_flags": "none"},
        {"user_id": "u2", "risk_flags": "wrong_object;blurry_image"}, # Hard
        {"user_id": "u3", "risk_flags": "blurry_image;low_light_or_glare"},
        {"user_id": "u4", "risk_flags": "possible_manipulation"}, # Hard
        {"user_id": "u5", "risk_flags": "claim_mismatch"}, # Hard
        {"user_id": "u6", "risk_flags": "wrong_object_part"} # Hard
    ]
    
    hard_users = identify_hard_subset(rows)
    assert hard_users == {"u2", "u4", "u5", "u6"}
