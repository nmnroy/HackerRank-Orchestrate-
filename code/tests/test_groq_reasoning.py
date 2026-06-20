import json
import pytest
from unittest.mock import patch, MagicMock
from code.config import AppConfig
from code.models import ReasoningInput, VisionReport, StructuredContext, HistoryContext, ClaimDecision
from code.providers.groq_reasoning import GroqReasoningProvider
from code.prompts.escalation_prompt import build_escalation_prompt

@pytest.fixture
def mock_config():
    return AppConfig(
        gemini_api_key="fake",
        groq_api_key="fake"
    )

@pytest.fixture
def sample_input():
    return ReasoningInput(
        claim_object="car",
        user_claim="My front bumper is dented.",
        vision_reports=[
            VisionReport(image_id="img1", image_path="img1.jpg")
        ],
        structured_context=StructuredContext(
            user_id="user_1",
            claim_object="car",
            history=HistoryContext(
                user_id="user_1",
                past_claim_count=0,
                accept_claim=0,
                manual_review_claim=0,
                rejected_claim=0,
                last_90_days_claim_count=0,
                history_flags=[],
                history_summary="Clean"
            ),
            matched_requirements=[]
        )
    )

def _mock_groq_response(content: str) -> MagicMock:
    mock_client = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = content
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
    return mock_client

def test_decide_happy_path_valid_json(mock_config, sample_input):
    valid_json = json.dumps({
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Clear view.",
        "risk_flags": [],
        "issue_type": "dent",
        "object_part": "front_bumper",
        "claim_status": "supported",
        "claim_status_justification": "Looks good.",
        "supporting_image_ids": ["img1"],
        "valid_image": True,
        "severity": "medium",
        "confidence": 0.9
    })
    
    with patch("code.providers.groq_reasoning.Groq") as MockGroq:
        MockGroq.return_value = _mock_groq_response(valid_json)
        provider = GroqReasoningProvider(mock_config)
        decision = provider.decide(sample_input)
        
        assert decision.claim_status == "supported"
        assert decision.issue_type == "dent"
        assert decision.object_part == "front_bumper"
        assert decision.severity == "medium"
        assert decision.confidence == 0.9

def test_decide_invalid_claim_status_coerced(mock_config, sample_input):
    invalid_json = json.dumps({
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Clear view.",
        "risk_flags": [],
        "issue_type": "dent",
        "object_part": "front_bumper",
        "claim_status": "maybe",
        "claim_status_justification": "Not sure.",
        "supporting_image_ids": ["img1"],
        "valid_image": True,
        "severity": "medium",
        "confidence": 0.5
    })
    
    with patch("code.providers.groq_reasoning.Groq") as MockGroq, \
         patch("code.providers.groq_reasoning.logger.warning") as mock_logger_warning:
        MockGroq.return_value = _mock_groq_response(invalid_json)
        provider = GroqReasoningProvider(mock_config)
        decision = provider.decide(sample_input)
        
        assert decision.claim_status == "not_enough_information"
        mock_logger_warning.assert_any_call("Coercing invalid claim_status 'maybe' to 'not_enough_information'")

def test_decide_history_flags_always_included(mock_config, sample_input):
    sample_input.structured_context.history.history_flags = ["user_history_risk"]
    
    json_resp = json.dumps({
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Clear.",
        "risk_flags": ["blurry_image"],
        "issue_type": "dent",
        "object_part": "front_bumper",
        "claim_status": "supported",
        "claim_status_justification": "Ok.",
        "supporting_image_ids": ["img1"],
        "valid_image": True,
        "severity": "low",
        "confidence": 0.8
    })
    
    with patch("code.providers.groq_reasoning.Groq") as MockGroq:
        MockGroq.return_value = _mock_groq_response(json_resp)
        provider = GroqReasoningProvider(mock_config)
        decision = provider.decide(sample_input)
        
        assert "user_history_risk" in decision.risk_flags
        assert "blurry_image" in decision.risk_flags

def test_decide_contradicted_always_gets_manual_review(mock_config, sample_input):
    json_resp = json.dumps({
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Clear.",
        "risk_flags": [],
        "issue_type": "dent",
        "object_part": "front_bumper",
        "claim_status": "contradicted",
        "claim_status_justification": "Mismatch.",
        "supporting_image_ids": ["img1"],
        "valid_image": True,
        "severity": "low",
        "confidence": 0.9
    })
    
    with patch("code.providers.groq_reasoning.Groq") as MockGroq:
        MockGroq.return_value = _mock_groq_response(json_resp)
        provider = GroqReasoningProvider(mock_config)
        decision = provider.decide(sample_input)
        
        assert "manual_review_required" in decision.risk_flags

def test_decide_not_enough_info_pure_quality_no_manual_review(mock_config, sample_input):
    json_resp = json.dumps({
        "evidence_standard_met": False,
        "evidence_standard_met_reason": "Blurry.",
        "risk_flags": ["wrong_angle"],
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "Can't see.",
        "supporting_image_ids": [],
        "valid_image": True,
        "severity": "unknown",
        "confidence": 0.5
    })
    
    with patch("code.providers.groq_reasoning.Groq") as MockGroq:
        MockGroq.return_value = _mock_groq_response(json_resp)
        provider = GroqReasoningProvider(mock_config)
        decision = provider.decide(sample_input)
        
        assert "manual_review_required" not in decision.risk_flags
        assert "wrong_angle" in decision.risk_flags

def test_decide_api_failure_returns_safe_fallback_not_exception(mock_config, sample_input):
    with patch("code.providers.groq_reasoning.Groq") as MockGroq:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("API down")
        MockGroq.return_value = mock_client
        
        with patch("tenacity.nap.time.sleep"):
            provider = GroqReasoningProvider(mock_config)
            decision = provider.decide(sample_input)
            
            assert decision.claim_status == "not_enough_information"
            assert decision.confidence == 0.0
            assert "manual_review_required" in decision.risk_flags

def test_escalation_prompt_includes_draft_decision(sample_input):
    sample_input.draft_decision = ClaimDecision(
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
        confidence=0.8
    )
    
    prompt = build_escalation_prompt(sample_input)
    assert "supported" in prompt
    assert "front_bumper" in prompt
    assert "A prior fast-pass analysis suggested the following" in prompt

def test_object_part_validated_against_correct_object_list(mock_config, sample_input):
    sample_input.claim_object = "laptop"
    
    json_resp = json.dumps({
        "evidence_standard_met": True,
        "evidence_standard_met_reason": "Clear.",
        "risk_flags": [],
        "issue_type": "dent",
        "object_part": "windshield",
        "claim_status": "supported",
        "claim_status_justification": "Ok.",
        "supporting_image_ids": ["img1"],
        "valid_image": True,
        "severity": "low",
        "confidence": 0.8
    })
    
    with patch("code.providers.groq_reasoning.Groq") as MockGroq, \
         patch("code.providers.groq_reasoning.logger.warning") as mock_logger_warning:
        MockGroq.return_value = _mock_groq_response(json_resp)
        provider = GroqReasoningProvider(mock_config)
        decision = provider.decide(sample_input)
        
        assert decision.object_part == "unknown"
        mock_logger_warning.assert_any_call("Coercing invalid object_part 'windshield' to 'unknown'")
