import pytest
from code.rules.risk_flag_rules import derive_manual_review_flag, canonicalize_risk_flags

def test_derive_manual_review_contradicted_always_true():
    assert derive_manual_review_flag("contradicted", []) is True
    assert derive_manual_review_flag("contradicted", ["blurry_image"]) is True

def test_derive_manual_review_not_enough_info_with_wrong_object_true():
    assert derive_manual_review_flag("not_enough_information", ["wrong_object"]) is True

def test_derive_manual_review_not_enough_info_with_claim_mismatch_true():
    assert derive_manual_review_flag("not_enough_information", ["claim_mismatch", "blurry_image"]) is True

def test_derive_manual_review_not_enough_info_pure_quality_false():
    assert derive_manual_review_flag("not_enough_information", ["wrong_angle", "damage_not_visible"]) is False

def test_derive_manual_review_supported_no_other_trigger_false():
    assert derive_manual_review_flag("supported", []) is False
    assert derive_manual_review_flag("supported", ["blurry_image"]) is False

def test_canonicalize_risk_flags_empty_returns_none_list():
    assert canonicalize_risk_flags([]) == ["none"]

def test_canonicalize_risk_flags_none_with_real_flags_drops_none():
    assert canonicalize_risk_flags(["none", "blurry_image"]) == ["blurry_image"]

def test_canonicalize_risk_flags_sorts_to_canonical_order():
    flags = ["manual_review_required", "blurry_image", "user_history_risk"]
    expected = ["blurry_image", "user_history_risk", "manual_review_required"]
    assert canonicalize_risk_flags(flags) == expected

def test_canonicalize_risk_flags_deduplicates():
    assert canonicalize_risk_flags(["blurry_image", "blurry_image"]) == ["blurry_image"]

def test_canonicalize_risk_flags_idempotent():
    flags = ["user_history_risk", "blurry_image", "blurry_image", "none"]
    first_pass = canonicalize_risk_flags(flags)
    second_pass = canonicalize_risk_flags(first_pass)
    assert first_pass == ["blurry_image", "user_history_risk"]
    assert second_pass == first_pass

def test_canonicalize_risk_flags_out_of_vocab():
    flags = ["unknown_flag", "blurry_image"]
    res = canonicalize_risk_flags(flags)
    assert res == ["blurry_image", "unknown_flag"]
