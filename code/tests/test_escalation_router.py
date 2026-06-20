import pytest
from code.models import ClaimDecision, VisionReport
from code.pipeline.escalation_router import evaluate_escalation, apply_escalation_decision

@pytest.fixture
def base_draft():
    return ClaimDecision(
        evidence_standard_met=True,
        evidence_standard_met_reason="Good",
        risk_flags=[],
        issue_type="dent",
        object_part="front_bumper",
        claim_status="supported",
        claim_status_justification="Looks right",
        supporting_image_ids=["img1"],
        valid_image=True,
        severity="low",
        confidence=0.9
    )

def test_low_confidence_draft_triggers_escalation(base_draft):
    base_draft.confidence = 0.3
    decision = evaluate_escalation(base_draft, [])
    assert decision.should_escalate is True
    assert any(t.reason == "low_confidence" and t.triggered for t in decision.triggers)

def test_high_confidence_clean_case_does_not_escalate(base_draft):
    vr = VisionReport(image_id="img1", image_path="img1.jpg", confidence=0.9)
    decision = evaluate_escalation(base_draft, [vr])
    assert decision.should_escalate is False
    assert not any(t.triggered for t in decision.triggers)

def test_contradicted_with_wrong_object_flag_escalates(base_draft):
    base_draft.claim_status = "contradicted"
    base_draft.risk_flags = ["wrong_object"]
    decision = evaluate_escalation(base_draft, [])
    assert decision.should_escalate is True
    assert any(t.reason == "ambiguous_identity_or_trust_flag" and t.triggered for t in decision.triggers)

def test_supported_with_wrong_object_flag_does_not_trigger_identity_check(base_draft):
    base_draft.claim_status = "supported"
    base_draft.risk_flags = ["wrong_object"]
    decision = evaluate_escalation(base_draft, [])
    # should_escalate is False because it's high confidence, no low vision, and ambiguous flag doesn't trigger for "supported"
    assert decision.should_escalate is False
    assert not any(t.reason == "ambiguous_identity_or_trust_flag" and t.triggered for t in decision.triggers)

def test_degraded_vision_report_always_escalates(base_draft):
    # base draft is high confidence
    vr = VisionReport(image_id="img1", image_path="img1.jpg", confidence=0.0)
    decision = evaluate_escalation(base_draft, [vr])
    assert decision.should_escalate is True
    assert any(t.reason == "vision_low_confidence" and t.triggered for t in decision.triggers)

def test_multi_image_disagreement_detected(base_draft):
    vr1 = VisionReport(image_id="img1", image_path="img1.jpg", objects_detected=["car"])
    vr2 = VisionReport(image_id="img2", image_path="img2.jpg", objects_detected=["laptop"])
    decision = evaluate_escalation(base_draft, [vr1, vr2])
    assert decision.should_escalate is True
    assert any(t.reason == "multi_image_disagreement" and t.triggered for t in decision.triggers)

def test_multi_image_agreement_no_disagreement_trigger(base_draft):
    vr1 = VisionReport(image_id="img1", image_path="img1.jpg", objects_detected=["car"])
    vr2 = VisionReport(image_id="img2", image_path="img2.jpg", objects_detected=["Car "])
    decision = evaluate_escalation(base_draft, [vr1, vr2])
    assert decision.should_escalate is False
    assert not any(t.reason == "multi_image_disagreement" and t.triggered for t in decision.triggers)

def test_empty_vision_reports_does_not_crash(base_draft):
    decision = evaluate_escalation(base_draft, [])
    assert decision.should_escalate is False

def test_apply_escalation_decision_does_not_mutate_original_draft(base_draft):
    decision = evaluate_escalation(base_draft, [])
    decision.should_escalate = True  # force it
    
    updated_draft = apply_escalation_decision(base_draft, decision)
    
    assert updated_draft is not base_draft
    assert updated_draft.needs_escalation is True
    assert base_draft.needs_escalation is False
